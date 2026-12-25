"""Deterministic query scope locking, decomposition, rewrite planning, and deduplication."""

from __future__ import annotations

import json
import re
from contextlib import suppress
from dataclasses import dataclass, replace
from datetime import date
from typing import Any

from creator_ops.platform_kb.types import PlatformChunkFilter, expand_role_scopes

_PLATFORMS: dict[str, str] = {
    "web": r"网页|浏览器|web",
    "android": r"安卓|android",
    "ios": r"苹果|iphone|ios",
    "desktop_win": r"windows|win端",
    "desktop_mac": r"macOS|mac端",
}


@dataclass(frozen=True, slots=True)
class SearchPlan:
    """Concrete retrieval step executed by the Agentic RAG subgraph."""

    query: str
    extras: tuple[str, ...]
    scope: PlatformChunkFilter
    method: str  # 'fusion' | 'focus' | 'rewrite' | 'original' | 'agent'
    target_part: str | None = None  # identity before enrichment with field hints

    @property
    def key(self) -> str:
        payload = {
            "scope": {
                "category": self.scope.category,
                "categories": list(self.scope.categories),
                "status": self.scope.status,
                "source_types": list(self.scope.source_types),
                "client_platform": self.scope.client_platform,
                "client_version": self.scope.client_version,
                "user_role": self.scope.user_role,
                "effective_on": self.scope.effective_on,
                "include_superseded_for_history": self.scope.include_superseded_for_history,
            },
            "query": self.query.strip().casefold(),
            "extras": sorted(q.strip().casefold() for q in self.extras if q.strip()),
        }
        return json.dumps(payload, ensure_ascii=False, sort_keys=True)

    @property
    def scope_query_prefix(self) -> str:
        payload = {
            "scope": {
                "category": self.scope.category,
                "categories": list(self.scope.categories),
                "status": self.scope.status,
                "source_types": list(self.scope.source_types),
                "client_platform": self.scope.client_platform,
                "client_version": self.scope.client_version,
                "user_role": self.scope.user_role,
                "effective_on": self.scope.effective_on,
                "include_superseded_for_history": self.scope.include_superseded_for_history,
            },
            "query": self.query.strip().casefold(),
        }
        return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def lock_search_scope(
    question: str,
    requested: PlatformChunkFilter,
    *,
    trusted_platform: str,
    trusted_version: str,
    trusted_role: str,
    trusted_date: str,
) -> PlatformChunkFilter:
    """Allow explicit user-specified devices/versions/history, never elevate role or drop client."""
    platform = trusted_platform
    if requested.client_platform in _PLATFORMS and re.search(
        _PLATFORMS[requested.client_platform], question, re.I
    ):
        platform = requested.client_platform

    version = trusted_version
    if (
        requested.client_version
        and re.fullmatch(r"\d{1,3}\.\d{1,3}(?:\.\d{1,3})?", requested.client_version)
        and re.search(r"(?<![\d.])" + re.escape(requested.client_version) + r"(?![\d.])", question)
    ):
        version = requested.client_version

    when = trusted_date
    if requested.effective_on and requested.effective_on in question:
        with suppress(ValueError):
            when = date.fromisoformat(requested.effective_on).isoformat()

    historical = requested.include_superseded_for_history and bool(
        re.search("旧规|历史|旧版规则|上个版本|以前的规则|当时|过期规则", question)
        or when != trusted_date
    )
    # A dated, explicit policy lookup is sufficient even when the model omitted
    # the history flag. Keep the effective-date and role constraints in force.
    if when and when in question and re.search(
        r"历史(?:版本的?)?(?:规则|政策|条款)|旧(?:版)?(?:规则|政策|条款)|当时生效的规则", question
    ):
        with suppress(ValueError):
            historical = date.fromisoformat(when).isoformat() == when

    allowed_roles = expand_role_scopes(trusted_role)
    role = requested.user_role if requested.user_role in allowed_roles else trusted_role

    return replace(
        requested,
        client_platform=platform,
        client_version=version,
        effective_on=when,
        user_role=role,
        include_superseded_for_history=historical,
    )


def split_subquestions(question: str) -> list[str]:
    """Split compound creator questions into ordered unique subquestions."""
    parts = re.split(r"[？?；;\n]+|[，,](?=另外|还有|以及|同时|再问|又想问)", question)
    return list(dict.fromkeys(p.strip() for p in parts if p.strip()))


def extract_terms(text: str) -> set[str]:
    """Character bigram anchors used for lexical overlap and rewrite delta checks."""
    return {
        word[i : i + 2] for word in re.findall(r"\w+", text.lower()) for i in range(len(word) - 1)
    }


def suggest_collaborator_rewrite(question: str) -> str | None:
    """Suggest a role-alias hypothesis only for ambiguous staffing/count questions."""
    if re.search(
        r"AI|智能|自动|插件|工具|软件|应用|安装|机器|任务|素材|设备|模板|窗口|功能|账号|费用|收费|多少钱|链接|时长",
        question,
        re.I,
    ):
        return None
    if not (
        re.search("助手|助理|帮手|小编", question)
        and re.search("添加|加|邀请|授权|分配", question)
        and re.search(
            r"(?:多少|几|[一二两三四五六七八九十百\d]+)\s*(?:个|名|人|位)|人数|名额", question
        )
    ):
        return None
    for term, role in (("剪辑", "剪辑上传"), ("数据", "数据分析"), ("评论", "评论运营")):
        if term in question:
            return f"团队里负责{role}的协作者，最多可以同时添加几名？"
    return None


def make_plan(
    primary: str,
    variants: list[str],
    scope: PlatformChunkFilter,
    method: str,
) -> SearchPlan:
    dedup_extras = list(
        dict.fromkeys(v.strip() for v in variants if v.strip() and v.strip() != primary.strip())
    )
    return SearchPlan(
        query=primary.strip(),
        extras=tuple(dedup_extras[:2]),
        scope=scope,
        method=method,
    )


def needs_focus(item: dict[str, Any], supported_refs: set[str]) -> bool:
    return bool(item.get("missing_field")) or not supported_refs.intersection(
        item.get("refs") or []
    )


def focus_plan(
    part: str, field: str | None, variants: list[str], scope: PlatformChunkFilter
) -> SearchPlan:
    query = f"{part} {field}" if field else part
    return replace(make_plan(query, variants, scope, "focus"), target_part=part)


def plan_search_step(
    *,
    original_question: str,
    requested_query: str,
    requested_extras: list[str],
    locked_scope: PlatformChunkFilter,
    search_rounds: int,
    max_search_rounds: int,
    first_scope: PlatformChunkFilter | None,
    supported_refs: set[str],
    has_any_citations: bool,
    coverage_matrix: list[dict[str, Any]],
    focused_parts: set[str],
    rewrite_attempted: bool = False,
) -> SearchPlan:
    """
    Deterministic LangGraph search planner:
      - Round 0: anchor cross-encoder to original question, fuse decomposed subquestions + agent query via RRF.
      - Round 1 (single-question miss with no supported refs): bounded independent rewrite pass preserving scope.
      - Subsequent rounds: focus ONLY on uncovered subquestions not yet focused.
      - Final round fallback: broad original-question recovery if still within budget.
    """
    raw = original_question.strip() or requested_query.strip()
    broad = replace(locked_scope, category=None, categories=())
    parts = split_subquestions(raw)

    if search_rounds == 0:
        split_extras = parts if len(parts) > 1 else []
        return make_plan(raw, [*split_extras, requested_query, *requested_extras], broad, "fusion")

    if (
        search_rounds == 1
        and not rewrite_attempted
        and not supported_refs
        and len(parts) == 1
        and first_scope == broad
    ):
        alias = suggest_collaborator_rewrite(raw) if not has_any_citations else None
        if alias:
            variant = next(
                (
                    v
                    for v in (requested_query, *requested_extras)
                    if "协作者" in v and extract_terms(v) - extract_terms(raw)
                ),
                alias,
            )
            return make_plan(variant, [raw, requested_query, *requested_extras], broad, "rewrite")
        for variant in (requested_query, *requested_extras):
            if extract_terms(variant) - extract_terms(raw):
                return make_plan(
                    variant, [raw, requested_query, *requested_extras], broad, "rewrite"
                )

    if search_rounds > 0:
        for item in coverage_matrix:
            part = str(item["part"])
            if part in focused_parts:
                continue
            if not item.get("refs") or (len(parts) > 1 and needs_focus(item, supported_refs)):
                return focus_plan(
                    part, item.get("missing_field"), [requested_query, *requested_extras], broad
                )

    if search_rounds > 0 and search_rounds + 1 >= max_search_rounds:
        return SearchPlan(raw, (), broad, "original")

    return make_plan(requested_query, requested_extras, locked_scope, "agent")


def check_redundant_search(
    plan: SearchPlan,
    *,
    prior_searches: dict[str, list[str]],
    search_rounds: int,
    last_new_parents: int | None,
    coverage_matrix: list[dict[str, Any]],
    supported_refs: set[str],
) -> tuple[str, list[str]] | None:
    """Avoid repeating identical searches or spending a zero-gain final round."""
    if plan.key in prior_searches:
        return "reuse_search", list(prior_searches[plan.key])

    if (
        plan.method == "original"
        and search_rounds >= 2
        and last_new_parents == 0
        and coverage_matrix
        and all(set(item.get("refs") or ()) & supported_refs for item in coverage_matrix)
    ):
        for key, ids in prior_searches.items():
            try:
                parsed = json.loads(key)
                prefix = json.dumps(
                    {"scope": parsed["scope"], "query": parsed["query"]},
                    ensure_ascii=False,
                    sort_keys=True,
                )
            except (ValueError, KeyError):
                continue
            if prefix == plan.scope_query_prefix and set(ids) & supported_refs:
                return "no_gain_stop", list(ids)
    return None
