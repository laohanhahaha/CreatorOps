"""Independent Knowledge Agent built as a standalone compiled LangGraph StateGraph."""

from __future__ import annotations

import asyncio
import re
import time
import uuid
from dataclasses import replace
from functools import lru_cache
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from creator_ops.agents.protocol import (
    AgentBudget,
    AgentResult,
    AgentTask,
    HandoffRequest,
    UnifiedEvidence,
)
from creator_ops.models import ChatMessage, LLMRequest
from creator_ops.observability import emit_stream_event
from creator_ops.platform_kb.types import PlatformChunkFilter, PlatformCitation
from creator_ops.retrieval import (
    check_redundant_search,
    compute_subquestion_coverage,
    detect_partial_gaps,
    detect_single_evidence_gap,
    extract_terms,
    is_recheck_ready,
    is_rewrite_only,
    lock_search_scope,
    make_plan,
    split_subquestions,
    suggest_collaborator_rewrite,
    verify_rewrite_support,
)
from creator_ops.retrieval.planning import focus_plan, needs_focus
from creator_ops.state import (
    StudioRuntimeContext,
    deserialize_citation,
    deserialize_filter,
    extract_integers,
    serialize_citation,
    serialize_filter,
)

KNOWLEDGE_AGENT_SYSTEM_PROMPT = """你是 CreatorOps 的独立专业知识智能体（Knowledge Agent）。
职责：
1. 深度理解平台规则、操作指引、多跳复合知识问答、跨文档整合与历史/现行政策版本对比。
2. 严格遵守服务端已鉴权的客户端平台、版本、角色权限上限与生效日期边界，严禁越权查询。
3. 自主执行「理解目标 → 制定检索策略（改写/拆解/历史版本切片）→ 混合检索 → 证据评估 → 缺失补检 → 压缩汇总」闭环。
4. 仅返回结构化、可溯源的知识证据（含文档 ID、引用编号、适用条件、生效版本与局限说明）；遇到超出知识库职责的数据分析需求时，通过 HandoffRequest 告知 Supervisor。"""

_VALID_CATEGORIES: frozenset[str] = frozenset(
    {
        "studio_guide",
        "upload_manage",
        "follower_comment",
        "account_auth",
        "monetization",
        "community_rules",
    }
)

_HISTORY_COMPARE_RE = re.compile(
    r"(?:对比|比较|区别|变化|改动|变更|调整|更新).{0,16}(?:版本|历史|旧版|新版|之前|以前|v1|v2|政策|规则)"
    r"|(?:不同版本|历史政策|旧版.{0,6}新版|v1.{0,6}v2)",
    re.I,
)
_DATE_RE = re.compile(r"\b(20\d{2})[-年/.](\d{1,2})(?:[-月/.](\d{1,2}))?")
_DATA_IMPACT_RE = re.compile(
    r"(?:对我(?:的账号)?有什么影响|我(?:目前|现在)?(?:还差|能不能|能否|是否)(?:开通|达标|满足)|结合我的(?:数据|表现|账号))"
)


class KnowledgeAgentState(TypedDict, total=False):
    """Independent local working state of the Knowledge Agent."""

    task: dict[str, Any]
    objective: str
    sub_questions: list[str]
    compare_versions: bool
    effective_dates: list[str]
    requested_filter: dict[str, Any]
    locked_scope: dict[str, Any]

    # Retrieval loop state
    search_round_cursor: int
    rounds_used: int
    max_rounds: int
    pending_plans: list[dict[str, Any]]
    prior_searches: dict[str, list[str]]
    executed_queries: list[dict[str, Any]]
    focused_parts: list[str]
    rewrite_attempted: bool
    last_round_new_parents: int
    consecutive_no_gain: int

    # Accumulated structured evidence
    retrieved_citations: dict[str, dict[str, Any]]
    supported_refs: list[str]
    rewrite_refs: list[str]
    subquestion_coverage: list[dict[str, Any]]
    missing_info: list[dict[str, Any]]
    retrieval_traces: list[dict[str, Any]]
    verified_numbers: list[int]
    version_snapshots: dict[str, list[str]]  # effective_date -> ref_ids

    # Control & output
    next_action: str  # 'retrieve' | 'replan' | 'synthesize'
    stop_reason: str
    tools_used: list[str]
    tokens_used: int
    handoff_requests: list[dict[str, Any]]
    agent_result: dict[str, Any]


def _extract_dates(text: str) -> list[str]:
    dates: list[str] = []
    for m in _DATE_RE.finditer(text):
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3) or 15)
        if 1 <= mo <= 12 and 1 <= d <= 31:
            iso = f"{y:04d}-{mo:02d}-{d:02d}"
            if iso not in dates:
                dates.append(iso)
    return dates


def _deserialize_citations(raw: dict[str, dict[str, Any]] | None) -> dict[str, PlatformCitation]:
    return {k: deserialize_citation(v) for k, v in (raw or {}).items()}


def _plan_dict(
    query: str,
    extras: list[str] | tuple[str, ...],
    scope: PlatformChunkFilter,
    method: str,
    key: str,
    *,
    target_part: str | None = None,
    snapshot_label: str | None = None,
) -> dict[str, Any]:
    return {
        "query": query,
        "extras": list(extras),
        "scope": serialize_filter(scope),
        "method": method,
        "key": key,
        "target_part": target_part,
        "snapshot_label": snapshot_label,
    }


async def understand_and_strategize_node(
    state: KnowledgeAgentState,
    runtime: Runtime[StudioRuntimeContext],
) -> dict[str, Any]:
    """Step 1: Understand objective, decompose sub-questions, lock scope, and plan initial retrieval."""
    t0 = time.perf_counter()
    start_ms = time.time_ns() // 1_000_000
    ctx = runtime.context
    task_raw = dict(state.get("task") or {})
    task_ctx = dict(task_raw.get("context") or {})
    objective = str(task_raw.get("objective") or state.get("objective") or "").strip()
    budget = AgentBudget.from_dict(task_raw.get("budget"))
    max_rounds = max(1, min(budget.max_tool_calls, ctx.max_search_rounds + 2, 5))

    # For KuaiRec historical authors, ctx.as_of_date is the 2020 data reference date;
    # platform policy KB queries should use the platform's current anchor date unless a historical date was asked.
    kb_anchor_date = (
        ctx.repo.get_anchor_date()
        if ctx.is_historical_dataset
        else ctx.as_of_date
    )

    # Detect multi-version / historical comparison intent
    compare_versions = bool(
        task_ctx.get("compare_versions") or _HISTORY_COMPARE_RE.search(objective)
    )
    explicit_dates = [
        str(d).strip() for d in (task_ctx.get("effective_dates") or []) if str(d).strip()
    ]
    extracted_dates = _extract_dates(objective)
    effective_dates = list(dict.fromkeys([*explicit_dates, *extracted_dates]))
    if compare_versions:
        if not effective_dates:
            # Default historical slice (2026-03-15 covers v1) vs current anchor date (v2 + amendments)
            effective_dates = ["2026-03-15", kb_anchor_date]
        elif kb_anchor_date not in effective_dates:
            effective_dates.append(kb_anchor_date)

    # Decompose sub-questions
    explicit_subs = [
        str(q).strip() for q in (task_ctx.get("sub_questions") or []) if str(q).strip()
    ]
    parts = explicit_subs or split_subquestions(objective)

    # Lock trusted search scope (RBAC / client / version / date)
    raw_cat = str(task_ctx.get("category") or "").strip() or None
    category = raw_cat if raw_cat in _VALID_CATEGORIES else None
    req_filter = PlatformChunkFilter(
        category=category,
        status="current",
        client_platform=str(task_ctx.get("client_platform") or "").strip() or ctx.client_platform,
        client_version=str(task_ctx.get("client_version") or "").strip() or ctx.client_version,
        user_role=ctx.user_role,  # Strictly enforce server-trusted role ceiling
        effective_on=kb_anchor_date,
        include_superseded_for_history=False,
    )
    locked = lock_search_scope(
        objective,
        req_filter,
        trusted_platform=ctx.client_platform,
        trusted_version=ctx.client_version,
        trusted_role=ctx.user_role,
        trusted_date=kb_anchor_date,
    )

    # Build initial retrieval plan queue
    pending_plans: list[dict[str, Any]] = []
    if compare_versions and len(effective_dates) >= 2:
        # Slice 1: Historical / superseded policy snapshot
        hist_date = sorted(effective_dates)[0]
        curr_date = sorted(effective_dates)[-1]
        hist_scope = replace(
            locked,
            effective_on=hist_date,
            include_superseded_for_history=True,
            category=category,
        )
        curr_scope = replace(
            locked,
            effective_on=curr_date,
            include_superseded_for_history=False,
            category=category,
        )
        p_curr = make_plan(objective, parts[:2] if len(parts) > 1 else [], curr_scope, "version_current")
        p_hist = make_plan(
            f"{objective} 历史版本 旧版规则",
            parts[:1],
            hist_scope,
            "version_history",
        )
        pending_plans.append(
            _plan_dict(
                p_curr.query,
                p_curr.extras,
                p_curr.scope,
                "version_current",
                f"curr:{p_curr.key}",
                snapshot_label=f"current:{curr_date}",
            )
        )
        pending_plans.append(
            _plan_dict(
                p_hist.query,
                p_hist.extras,
                p_hist.scope,
                "version_history",
                f"hist:{p_hist.key}",
                snapshot_label=f"history:{hist_date}",
            )
        )
    else:
        extras = [p for p in parts if p != objective][:2]
        p1 = make_plan(objective, extras, locked, "fusion")
        pending_plans.append(
            _plan_dict(p1.query, p1.extras, p1.scope, p1.method, p1.key, snapshot_label=f"current:{locked.effective_on}")
        )

    # Detect out-of-scope account data impact request -> emit controlled HandoffRequest to Supervisor
    handoffs: list[dict[str, Any]] = []
    if _DATA_IMPACT_RE.search(objective):
        handoffs.append(
            HandoffRequest(
                request_id=f"ho_{uuid.uuid4().hex[:8]}",
                from_agent="knowledge_agent",
                kind="need_data",
                recommended_agent="data_agent",
                reason="用户问题不仅涉及平台规则/政策，还涉及对当前创作者账号的具体影响或指标达标核算，需要数据工具或 Data Agent 补充账号指标。",
                objective=f"结合当前账号指标评估以下规则变化或要求对账号的实际影响：{objective}",
                blocking=False,
            ).to_dict()
        )

    ctx.tracer.record(
        kind="node_exec",
        name="knowledge_agent.strategize",
        start_ms=start_ms,
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        attributes={
            "agent_name": "knowledge_agent",
            "task_id": task_raw.get("task_id"),
            "compare_versions": compare_versions,
            "steps": len(pending_plans),
        },
    )
    return {
        "objective": objective,
        "sub_questions": parts,
        "compare_versions": compare_versions,
        "effective_dates": effective_dates,
        "locked_scope": serialize_filter(locked) or {},
        "pending_plans": pending_plans,
        "max_rounds": max_rounds,
        "rounds_used": 0,
        "consecutive_no_gain": 0,
        "last_round_new_parents": 0,
        "handoff_requests": handoffs,
        "tools_used": list(state.get("tools_used") or []),
        "tokens_used": int(state.get("tokens_used") or 0),
        "version_snapshots": dict(state.get("version_snapshots") or {}),
        "next_action": "retrieve" if pending_plans else "synthesize",
    }


async def execute_knowledge_retrieval_node(
    state: KnowledgeAgentState,
    runtime: Runtime[StudioRuntimeContext],
) -> dict[str, Any]:
    """Step 2: Execute planned hybrid retrieval steps (Milvus + BM25 + RRF + Qwen3 rerank + governance)."""
    ctx = runtime.context
    if ctx.cancel_event is not None and ctx.cancel_event.is_set():
        raise asyncio.CancelledError("Knowledge Agent cancelled.")

    pending = list(state.get("pending_plans") or [])
    if not pending:
        return {"pending_plans": [], "last_round_new_parents": 0}

    objective = str(state.get("objective") or "")
    citations_raw = dict(state.get("retrieved_citations") or {})
    supported_refs = set(state.get("supported_refs") or [])
    rewrite_refs = set(state.get("rewrite_refs") or [])
    prior_searches = dict(state.get("prior_searches") or {})
    executed_queries = list(state.get("executed_queries") or [])
    traces = list(state.get("retrieval_traces") or [])
    verified_nums = set(state.get("verified_numbers") or [])
    focused_parts = list(state.get("focused_parts") or [])
    version_snapshots = {k: list(v) for k, v in (state.get("version_snapshots") or {}).items()}
    tools_used = list(state.get("tools_used") or [])

    round_cursor = int(state.get("search_round_cursor") or 0)
    rounds_used = int(state.get("rounds_used") or 0)
    max_rounds = int(state.get("max_rounds") or 4)
    total_new_parents = 0
    rewrite_attempted = bool(state.get("rewrite_attempted", False))
    parts = split_subquestions(objective)
    threshold = ctx.pipeline.default_config.sufficient_score_threshold
    task_id = str((state.get("task") or {}).get("task_id") or "")

    for plan_dict in pending:
        if rounds_used >= max_rounds:
            break
        if ctx.cancel_event is not None and ctx.cancel_event.is_set():
            raise asyncio.CancelledError("Knowledge Agent cancelled.")

        plan_key = str(plan_dict.get("key") or "")
        if plan_key and plan_key in prior_searches:
            continue

        query = str(plan_dict.get("query") or objective).strip()
        extras = [str(x).strip() for x in (plan_dict.get("extras") or []) if str(x).strip()][:2]
        method = str(plan_dict.get("method") or "fusion")
        snap_label = str(plan_dict.get("snapshot_label") or "")
        scope = deserialize_filter(plan_dict.get("scope")) or PlatformChunkFilter(
            status="current",
            client_platform=ctx.client_platform,
            client_version=ctx.client_version,
            user_role=ctx.user_role,
            effective_on=ctx.as_of_date,
        )

        old_parents = {(str(c["doc_id"]), str(c["parent_id"])) for c in citations_raw.values()}
        round_cursor += 1
        rounds_used += 1
        t0 = time.perf_counter()
        start_ms = time.time_ns() // 1_000_000

        result = await asyncio.to_thread(
            ctx.pipeline.retrieve,
            query,
            extra_queries=extras,
            chunk_filter=scope,
            creator_id=ctx.creator_id,
            allow_retry=False,
        )
        dur_ms = (time.perf_counter() - t0) * 1000.0
        tool_label = (
            "kb_policy_history_search"
            if scope.include_superseded_for_history
            else "search_platform_knowledge"
        )
        if tool_label not in tools_used:
            tools_used.append(tool_label)

        round_refs: list[str] = []
        bound: list[tuple[str, PlatformCitation]] = []
        for idx, cit in enumerate(result.citations, start=1):
            ref_id = f"P{round_cursor}-C{idx}"
            citations_raw[ref_id] = serialize_citation(cit)
            round_refs.append(ref_id)
            bound.append((ref_id, cit))

        new_parents = len({(c.doc_id, c.parent_id) for _, c in bound} - old_parents)
        total_new_parents += new_parents

        confident = {
            cid
            for cid, cit in bound
            if (cit.rerank_score is not None and cit.rerank_score >= threshold)
            or (
                cit.rerank_score is None
                and not result.trace.rerank_enabled
                and result.has_sufficient_evidence
            )
            or (scope.include_superseded_for_history and result.citations and cit.final_score > 0.0)
        }
        if method == "rewrite":
            rewrite_attempted = True
            if result.has_sufficient_evidence:
                verified = {
                    cid
                    for cid, cit in bound
                    if cid in confident and verify_rewrite_support(objective, cit)
                }
                rewrite_refs.update(verified)
                supported_refs.update(verified)
        elif method in {"version_history", "version_current"}:
            supported_refs.update(confident or set(round_refs[:2]))
        elif result.has_sufficient_evidence or len(parts) > 1:
            coverage = compute_subquestion_coverage(objective, dict(bound), supported_refs=confident)
            for item in coverage:
                supported_refs.update(item["supported_refs"])
            if result.has_sufficient_evidence and confident:
                supported_refs.update(confident)

        round_supported = supported_refs.intersection(round_refs)
        for cid, cit in bound:
            if cid in round_supported:
                verified_nums.update(extract_integers(cit.quote))
                verified_nums.update(extract_integers(cit.parent_content))

        target = plan_dict.get("target_part")
        if method == "focus" and target and target not in focused_parts:
            focused_parts.append(str(target))
        if plan_key:
            prior_searches[plan_key] = round_refs
        if snap_label:
            version_snapshots.setdefault(snap_label, []).extend(round_refs)

        executed_queries.append(
            {
                "round": round_cursor,
                "method": method,
                "query": query,
                "extras": extras,
                "effective_on": scope.effective_on,
                "include_superseded": scope.include_superseded_for_history,
                "returned": len(bound),
                "new_parents": new_parents,
            }
        )
        traces.append(
            {
                "round": round_cursor,
                "agent": "knowledge_agent",
                "task_id": task_id,
                "strategy": method,
                "target_part": target,
                "supported_refs": sorted(round_supported),
                "new_parents": new_parents,
                "query": query,
                "extra_queries": extras,
                "filter_expr": result.trace.filter_expr,
                "pipeline_sufficient": result.has_sufficient_evidence,
                "has_sufficient_evidence": bool(round_supported),
                "top_score": round(result.top_score, 4),
                "trace": result.trace.to_dict(),
                "evidence": result.evidence,
                "cache": result.cache_metadata,
            }
        )
        ctx.tracer.record(
            kind="rag_round",
            name=f"knowledge_agent.{tool_label}",
            status="ok",
            start_ms=start_ms,
            duration_ms=dur_ms,
            attributes={
                "agent_name": "knowledge_agent",
                "task_id": task_id,
                "round": round_cursor,
                "strategy": method,
            },
        )
        emit_stream_event(
            runtime.stream_writer,
            "rag_stage",
            {
                "stage": "retrieve",
                "agent": "knowledge_agent",
                "round": round_cursor,
                "strategy": method,
                "query": query,
                "returned": len(bound),
                "new_parents": new_parents,
                "sufficient": bool(round_supported),
                "top_score": round(result.top_score, 4),
            },
        )

    return {
        "pending_plans": [],
        "search_round_cursor": round_cursor,
        "rounds_used": rounds_used,
        "retrieved_citations": citations_raw,
        "supported_refs": sorted(supported_refs),
        "rewrite_refs": sorted(rewrite_refs),
        "prior_searches": prior_searches,
        "executed_queries": executed_queries,
        "retrieval_traces": traces,
        "verified_numbers": sorted(verified_nums),
        "focused_parts": focused_parts,
        "version_snapshots": version_snapshots,
        "rewrite_attempted": rewrite_attempted,
        "last_round_new_parents": total_new_parents,
        "tools_used": tools_used,
    }


async def evaluate_knowledge_evidence_node(
    state: KnowledgeAgentState,
    runtime: Runtime[StudioRuntimeContext],
) -> dict[str, Any]:
    """Step 3: Assess retrieved evidence coverage, missing gaps, and decide stop vs re-retrieve."""
    objective = str(state.get("objective") or "")
    citations_map = _deserialize_citations(state.get("retrieved_citations"))
    supported_refs = set(state.get("supported_refs") or [])
    rewrite_refs = set(state.get("rewrite_refs") or [])
    focused_parts = set(state.get("focused_parts") or [])
    traces = list(state.get("retrieval_traces") or [])
    rounds_used = int(state.get("rounds_used") or 0)
    max_rounds = int(state.get("max_rounds") or 4)
    last_new = int(state.get("last_round_new_parents") or 0)
    no_gain = (int(state.get("consecutive_no_gain") or 0) + 1) if last_new == 0 else 0

    cov = compute_subquestion_coverage(
        objective,
        citations_map,
        supported_refs=supported_refs,
        rewrite_refs=rewrite_refs,
    )
    single_gap = detect_single_evidence_gap(
        question=objective,
        retrieved_citations=citations_map,
        supported_refs=supported_refs,
        has_retrieval_traces=bool(traces),
        has_domain_outputs=False,
    )
    p_gaps = detect_partial_gaps(
        objective,
        [c for k, c in citations_map.items() if k in supported_refs],
        has_retrieval_traces=bool(traces),
    )

    missing_info: list[dict[str, Any]] = []
    if single_gap is not None:
        missing_info.append(single_gap.to_dict())
    for pg in p_gaps:
        missing_info.append(pg.to_dict())
    for item in cov:
        if needs_focus(item, supported_refs) and not item.get("missing_field"):
            missing_info.append({"reason": "uncovered_subquestion", "field": str(item["part"])})

    next_action = "synthesize"
    stop_reason = "sufficient"

    if rounds_used >= max_rounds:
        stop_reason = "budget_exhausted"
    elif no_gain >= 1 and rounds_used >= 2:
        stop_reason = "no_gain_stop"
    elif is_rewrite_only(supported_refs, rewrite_refs):
        stop_reason = "rewrite_verified"
    elif state.get("compare_versions"):
        # Ensure we got both historical and current snapshots; if missing one side, retry broader once
        snaps = state.get("version_snapshots") or {}
        has_hist = any(k.startswith("history:") and v for k, v in snaps.items())
        has_curr = any(k.startswith("current:") and v for k, v in snaps.items())
        if has_hist and has_curr:
            stop_reason = "version_comparison_ready"
        elif rounds_used < max_rounds and no_gain == 0:
            next_action = "replan"
            stop_reason = "missing_version_snapshot"
        else:
            stop_reason = "partial_version_evidence"
    else:
        parts = split_subquestions(objective)
        if len(parts) > 1:
            uncovered = [
                str(item["part"])
                for item in cov
                if needs_focus(item, supported_refs) and str(item["part"]) not in focused_parts
            ]
            if uncovered and rounds_used < max_rounds:
                next_action = "replan"
                stop_reason = "missing_subquestion"
            elif missing_info:
                stop_reason = "partial_evidence"
            else:
                stop_reason = "sufficient"
        else:
            if single_gap is None and supported_refs:
                stop_reason = "sufficient"
            elif not supported_refs and not state.get("rewrite_attempted") and rounds_used < max_rounds:
                next_action = "replan"
                stop_reason = "colloquial_rewrite"
            elif single_gap is not None and not is_recheck_ready(rounds_used, max_rounds):
                next_action = "replan"
                stop_reason = "missing_field_recheck"
            else:
                stop_reason = "evidence_insufficient"

    emit_stream_event(
        runtime.stream_writer,
        "rag_stage",
        {
            "stage": "assess",
            "agent": "knowledge_agent",
            "round": rounds_used,
            "action": next_action,
            "stop_reason": stop_reason,
            "missing_count": len(missing_info),
        },
    )
    return {
        "subquestion_coverage": cov,
        "missing_info": missing_info,
        "consecutive_no_gain": no_gain,
        "next_action": next_action,
        "stop_reason": stop_reason,
    }


async def replan_retrieval_node(
    state: KnowledgeAgentState,
    runtime: Runtime[StudioRuntimeContext],
) -> dict[str, Any]:
    """Step 4: Dynamically choose query rewrite, missing sub-question focus, or broader category-free lookup."""
    ctx = runtime.context
    objective = str(state.get("objective") or "")
    stop_reason = str(state.get("stop_reason") or "")
    locked = deserialize_filter(state.get("locked_scope")) or PlatformChunkFilter(
        status="current",
        client_platform=ctx.client_platform,
        client_version=ctx.client_version,
        user_role=ctx.user_role,
        effective_on=ctx.as_of_date,
    )
    broad = replace(locked, category=None, categories=())
    prior_searches = dict(state.get("prior_searches") or {})
    cov = list(state.get("subquestion_coverage") or [])
    supported = set(state.get("supported_refs") or [])
    focused_parts = set(state.get("focused_parts") or [])
    missing = list(state.get("missing_info") or [])
    tokens_used = int(state.get("tokens_used") or 0)

    new_plans: list[dict[str, Any]] = []

    if stop_reason == "missing_version_snapshot":
        snaps = state.get("version_snapshots") or {}
        if not any(k.startswith("history:") and v for k, v in snaps.items()):
            hist_date = sorted(state.get("effective_dates") or ["2026-03-15"])[0]
            h_scope = replace(broad, effective_on=hist_date, include_superseded_for_history=True)
            p = make_plan("创作激励计划 v1.0 历史门槛 规则", [objective], h_scope, "version_history")
            if f"hist2:{p.key}" not in prior_searches:
                new_plans.append(
                    _plan_dict(
                        p.query, p.extras, p.scope, "version_history", f"hist2:{p.key}",
                        snapshot_label=f"history:{hist_date}",
                    )
                )
    elif stop_reason == "colloquial_rewrite":
        variant = suggest_collaborator_rewrite(objective)
        if not variant and ctx.enable_llm_query_planner:
            req = LLMRequest(
                model=ctx.llm.model,
                system_prompt=(
                    "你是 Knowledge Agent 检索改写器。将创作者口语化问题改写为简短精准的平台帮助文档检索词，"
                    "保留原对象、数量单位、版本与限制条件。只输出改写查询。"
                ),
                messages=(ChatMessage(role="user", content=objective),),
                tools=(),
                max_output_tokens=80,
                temperature=0.0,
            )
            try:
                resp = await ctx.tracer.complete(
                    ctx.llm, req, node="knowledge_agent.rewrite", cancel_event=ctx.cancel_event
                )
                tokens_used += resp.usage.total_tokens
                cand = resp.content.strip().splitlines()[0].strip() if resp.content.strip() else ""
                if cand and (extract_terms(cand) - extract_terms(objective)):
                    variant = cand
            except Exception:
                variant = None
        if variant:
            p = make_plan(variant, [objective], broad, "rewrite")
            if p.key not in prior_searches:
                new_plans.append(_plan_dict(p.query, p.extras, p.scope, "rewrite", p.key))
        elif locked.category is not None:
            # Drop category constraint if first pass was too narrow
            p = make_plan(objective, [], broad, "focus")
            if p.key not in prior_searches:
                new_plans.append(_plan_dict(p.query, p.extras, p.scope, "focus", p.key))
    else:
        target = next(
            (
                item
                for item in cov
                if needs_focus(item, supported) and str(item["part"]) not in focused_parts
            ),
            None,
        )
        part = str(target["part"]) if target else objective
        field = target.get("missing_field") if target else None
        if not field and missing:
            field = str(missing[0].get("field") or "")
        p = focus_plan(part, field, [objective], broad)
        redundant = check_redundant_search(
            p,
            prior_searches=prior_searches,
            search_rounds=int(state.get("rounds_used") or 0),
            last_new_parents=int(state.get("last_round_new_parents") or 0),
            coverage_matrix=cov,
            supported_refs=supported,
        )
        if redundant is None and p.key not in prior_searches:
            new_plans.append(
                _plan_dict(p.query, p.extras, p.scope, "focus", p.key, target_part=part)
            )

    if not new_plans:
        return {
            "pending_plans": [],
            "tokens_used": tokens_used,
            "next_action": "synthesize",
            "stop_reason": "no_new_plan",
        }
    return {
        "pending_plans": new_plans,
        "tokens_used": tokens_used,
        "next_action": "retrieve",
    }


def compress_and_package_node(
    state: KnowledgeAgentState,
    runtime: Runtime[StudioRuntimeContext],
) -> dict[str, Any]:
    """Step 5: Context compression & structured grounded packaging into AgentResult + UnifiedEvidence."""
    ctx = runtime.context
    task_raw = dict(state.get("task") or {})
    task_id = str(task_raw.get("task_id") or f"ka_{uuid.uuid4().hex[:8]}")
    citations_raw = dict(state.get("retrieved_citations") or {})
    citations_map = _deserialize_citations(citations_raw)
    supported_refs = list(state.get("supported_refs") or [])
    rewrite_refs = list(state.get("rewrite_refs") or [])
    cov = list(state.get("subquestion_coverage") or [])
    missing = list(state.get("missing_info") or [])
    stop_reason = str(state.get("stop_reason") or "completed")
    version_snapshots = dict(state.get("version_snapshots") or {})

    # Prefer supported refs; keep top fallback candidate refs labeled as candidate if none supported
    ordered_refs = [r for r in supported_refs if r in citations_map]
    if not ordered_refs:
        ordered_refs = list(citations_map.keys())[:4]

    findings: list[dict[str, Any]] = []
    unified_evidences: list[dict[str, Any]] = []
    entry_paths: list[str] = []
    seen_doc_parents: set[tuple[str, str]] = set()

    for ref_id in ordered_refs:
        cit = citations_map[ref_id]
        dp_key = (cit.doc_id, cit.parent_id)
        if dp_key in seen_doc_parents:
            continue
        seen_doc_parents.add(dp_key)
        is_supported = ref_id in supported_refs
        if cit.entry_path and cit.entry_path not in entry_paths:
            entry_paths.append(cit.entry_path)

        # Compressed excerpt preserving exact numbers, conditions, versions & restrictions
        compressed = cit.parent_content.strip()
        if len(compressed) > 650:
            compressed = compressed[:640].rstrip() + "…"

        findings.append(
            {
                "citation_id": ref_id,
                "doc_id": cit.doc_id,
                "doc_title": cit.doc_title,
                "location": cit.location_label,
                "source_type": cit.source_type,
                "status": cit.status,
                "supported": is_supported,
                "rewrite_only": ref_id in rewrite_refs,
                "applicable_conditions": {
                    "client_platform": cit.client_platform,
                    "min_client_version": cit.min_client_version,
                    "max_client_version": cit.max_client_version,
                    "user_role": cit.user_role,
                    "effective_from": cit.effective_from,
                    "effective_to": cit.effective_to,
                },
                "entry_path": cit.entry_path,
                "rule_ref": cit.rule_ref,
                "excerpt": compressed,
            }
        )
        unified_evidences.append(
            UnifiedEvidence(
                evidence_id=ref_id,
                source_type="kb_citation",
                source_agent="knowledge_agent",
                source_tool="search_platform_knowledge",
                source_reference=f"{cit.doc_id}#{cit.parent_id}",
                content=compressed,
                query_parameters={
                    "category": cit.category,
                    "status": cit.status,
                },
                time_range={
                    "effective_from": cit.effective_from,
                    "effective_to": cit.effective_to,
                },
                applicability={
                    "creator_id": ctx.creator_id,
                    "client_platform": cit.client_platform,
                    "min_client_version": cit.min_client_version,
                    "max_client_version": cit.max_client_version,
                    "user_role": cit.user_role,
                    "rule_ref": cit.rule_ref,
                },
            ).to_dict()
        )

    limitations: list[str] = []
    if not supported_refs:
        limitations.append(
            f"未在当前权限（user_role={ctx.user_role}）与生效日期（{ctx.as_of_date}）的平台知识库中检索到充分直接依据（stop_reason={stop_reason}），无法确认未查到的条款细节。"
        )
    if missing:
        gap_fields = [str(m.get("field") or m.get("reason") or "") for m in missing if m]
        if gap_fields:
            limitations.append(
                f"以下信息尚未在知识库中找到直接原文支持：{'、'.join(list(dict.fromkeys(gap_fields))[:4])}。"
            )
    if is_rewrite_only(set(supported_refs), set(rewrite_refs)):
        limitations.append("当前依据来自口语化改写后的检索结果，回答时须明确前提条件并核实用户所指对象。")

    # Build grounded compressed summary
    summary_lines: list[str] = []
    if state.get("compare_versions") and version_snapshots:
        summary_lines.append("【跨版本政策对比调研完成】")
        for snap_key, refs in version_snapshots.items():
            docs = list(dict.fromkeys(citations_map[r].doc_title for r in refs if r in citations_map))
            summary_lines.append(
                f"- 快照 {snap_key}: 命中 {len(refs)} 条引用（{'、'.join(docs[:3]) or '无'}）"
            )
    elif findings:
        doc_titles = list(dict.fromkeys(f"{f['doc_title']} [{f['citation_id']}]" for f in findings[:4]))
        summary_lines.append(
            f"已完成知识库多轮调研（共 {state.get('rounds_used', 0)} 轮检索，stop_reason={stop_reason}），"
            f"命中可核验依据：{'; '.join(doc_titles)}。"
        )
    else:
        summary_lines.append(
            f"已完成 {state.get('rounds_used', 0)} 轮检索（stop_reason={stop_reason}），未找到充分直接依据。"
        )
    if limitations:
        summary_lines.append("限制：" + " ".join(limitations))

    status: Literal["completed", "partial"] = (
        "completed" if supported_refs and not missing else "partial"
    )
    handoffs = tuple(HandoffRequest.from_dict(h) for h in (state.get("handoff_requests") or []))
    agent_res = AgentResult(
        task_id=task_id,
        agent_name="knowledge_agent",
        status=status,
        summary="\n".join(summary_lines),
        findings=tuple(findings),
        evidence_ids=tuple(ordered_refs),
        artifacts={
            "citation_ids": ordered_refs,
            "retrieved_citations": citations_raw,
            "supported_refs": supported_refs,
            "rewrite_refs": rewrite_refs,
            "subquestion_coverage": cov,
            "missing_info": missing,
            "retrieval_traces": list(state.get("retrieval_traces") or []),
            "executed_queries": list(state.get("executed_queries") or []),
            "prior_searches": dict(state.get("prior_searches") or {}),
            "focused_parts": list(state.get("focused_parts") or []),
            "search_rounds": int(state.get("search_round_cursor") or 0),
            "stop_reason": stop_reason,
            "entry_paths": entry_paths,
            "version_snapshots": version_snapshots,
            "verified_numbers": list(state.get("verified_numbers") or []),
            "unified_evidences": unified_evidences,
        },
        limitations=tuple(limitations),
        followup_requests=handoffs,
        steps_executed=int(state.get("rounds_used") or 0),
        tokens_used=int(state.get("tokens_used") or 0),
        tools_used=tuple(state.get("tools_used") or ()),
    )
    return {"agent_result": agent_res.to_dict()}


def _route_after_strategize(
    state: KnowledgeAgentState,
) -> Literal["execute_knowledge_retrieval", "compress_and_package"]:
    if state.get("next_action") == "retrieve" and state.get("pending_plans"):
        return "execute_knowledge_retrieval"
    return "compress_and_package"


def _route_after_evaluate(
    state: KnowledgeAgentState,
) -> Literal["replan_retrieval", "compress_and_package"]:
    if state.get("next_action") == "replan":
        return "replan_retrieval"
    return "compress_and_package"


def _route_after_replan(
    state: KnowledgeAgentState,
) -> Literal["execute_knowledge_retrieval", "compress_and_package"]:
    if state.get("next_action") == "retrieve" and state.get("pending_plans"):
        return "execute_knowledge_retrieval"
    return "compress_and_package"


def build_knowledge_agent_graph() -> Any:
    """Compile the standalone Knowledge Agent LangGraph StateGraph."""
    builder = StateGraph(KnowledgeAgentState, context_schema=StudioRuntimeContext)
    builder.add_node("understand_and_strategize", understand_and_strategize_node)
    builder.add_node("execute_knowledge_retrieval", execute_knowledge_retrieval_node)
    builder.add_node("evaluate_knowledge_evidence", evaluate_knowledge_evidence_node)
    builder.add_node("replan_retrieval", replan_retrieval_node)
    builder.add_node("compress_and_package", compress_and_package_node)

    builder.add_edge(START, "understand_and_strategize")
    builder.add_conditional_edges(
        "understand_and_strategize",
        _route_after_strategize,
        {
            "execute_knowledge_retrieval": "execute_knowledge_retrieval",
            "compress_and_package": "compress_and_package",
        },
    )
    builder.add_edge("execute_knowledge_retrieval", "evaluate_knowledge_evidence")
    builder.add_conditional_edges(
        "evaluate_knowledge_evidence",
        _route_after_evaluate,
        {
            "replan_retrieval": "replan_retrieval",
            "compress_and_package": "compress_and_package",
        },
    )
    builder.add_conditional_edges(
        "replan_retrieval",
        _route_after_replan,
        {
            "execute_knowledge_retrieval": "execute_knowledge_retrieval",
            "compress_and_package": "compress_and_package",
        },
    )
    builder.add_edge("compress_and_package", END)
    return builder.compile(name="creator_ops_knowledge_agent")


@lru_cache(maxsize=1)
def get_knowledge_agent_graph() -> Any:
    return build_knowledge_agent_graph()


async def run_knowledge_agent_task(
    task: AgentTask,
    ctx: StudioRuntimeContext,
    shared_snapshot: dict[str, Any],
) -> AgentResult:
    """Execute a Knowledge Agent task with independent local state, timeout, and structured AgentResult."""
    t0 = time.perf_counter()
    start_ms = time.time_ns() // 1_000_000
    init_state: dict[str, Any] = {
        "task": task.to_dict(),
        "objective": task.objective,
        "search_round_cursor": int(shared_snapshot.get("search_rounds", 0)),
        "retrieved_citations": dict(shared_snapshot.get("retrieved_citations") or {}),
        "supported_refs": list(shared_snapshot.get("supported_refs") or []),
        "rewrite_refs": list(shared_snapshot.get("rewrite_refs") or []),
        "prior_searches": dict(shared_snapshot.get("prior_searches") or {}),
        "executed_queries": list(shared_snapshot.get("executed_queries") or []),
        "retrieval_traces": list(shared_snapshot.get("retrieval_traces") or []),
        "focused_parts": list(shared_snapshot.get("focused_parts") or []),
        "verified_numbers": list(shared_snapshot.get("verified_numbers") or []),
    }
    try:
        out = await asyncio.wait_for(
            get_knowledge_agent_graph().ainvoke(init_state, context=ctx),
            timeout=task.budget.timeout_sec,
        )
        raw = dict(out.get("agent_result") or {})
        dur_ms = (time.perf_counter() - t0) * 1000.0
        res = AgentResult(
            task_id=task.task_id,
            agent_name="knowledge_agent",
            status=raw.get("status", "completed"),
            summary=str(raw.get("summary") or ""),
            findings=tuple(raw.get("findings") or ()),
            evidence_ids=tuple(raw.get("evidence_ids") or ()),
            artifacts=dict(raw.get("artifacts") or {}),
            limitations=tuple(raw.get("limitations") or ()),
            followup_requests=tuple(
                HandoffRequest.from_dict(h) for h in (raw.get("followup_requests") or [])
            ),
            error=raw.get("error"),
            latency_ms=dur_ms,
            steps_executed=int(raw.get("steps_executed") or 0),
            tokens_used=int(raw.get("tokens_used") or 0),
            tools_used=tuple(raw.get("tools_used") or ()),
        )
        ctx.tracer.record(
            kind="agent_exec",
            name="knowledge_agent",
            status="ok" if res.status in {"completed", "partial"} else "error",
            start_ms=start_ms,
            duration_ms=dur_ms,
            attributes={
                "agent_name": "knowledge_agent",
                "task_id": task.task_id,
                "parent_task_id": task.parent_task_id,
                "steps_executed": res.steps_executed,
                "evidence_ids": list(res.evidence_ids),
            },
        )
        return res
    except TimeoutError:
        dur_ms = (time.perf_counter() - t0) * 1000.0
        ctx.tracer.record(
            kind="agent_exec",
            name="knowledge_agent",
            status="timeout",
            start_ms=start_ms,
            duration_ms=dur_ms,
            error="timeout",
            attributes={"agent_name": "knowledge_agent", "task_id": task.task_id},
        )
        return AgentResult(
            task_id=task.task_id,
            agent_name="knowledge_agent",
            status="timeout",
            summary="Knowledge Agent 检索超时，未能完成全部规则调研。",
            limitations=("知识检索子任务超时，请缩小查询范围或拆分提问。",),
            error=f"Knowledge Agent timed out after {task.budget.timeout_sec}s.",
            latency_ms=dur_ms,
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        dur_ms = (time.perf_counter() - t0) * 1000.0
        ctx.tracer.record(
            kind="agent_exec",
            name="knowledge_agent",
            status="error",
            start_ms=start_ms,
            duration_ms=dur_ms,
            error=str(exc),
            attributes={"agent_name": "knowledge_agent", "task_id": task.task_id},
        )
        return AgentResult(
            task_id=task.task_id,
            agent_name="knowledge_agent",
            status="failed",
            summary="Knowledge Agent 执行发生异常。",
            limitations=("知识检索子任务执行失败，无法确认相关平台规则。",),
            error=f"{type(exc).__name__}: {exc}",
            latency_ms=dur_ms,
        )
