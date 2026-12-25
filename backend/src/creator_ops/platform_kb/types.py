"""Domain types and metadata encoding helpers for CreatorOps platform KB (M8)."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from creator_ops.rag.types import DocumentStatus, RetrievalTrace

PlatformCategory = Literal[
    "studio_guide",
    "upload_manage",
    "follower_comment",
    "account_auth",
    "monetization",
    "community_rules",
]
PlatformSourceType = Literal[
    "policy_amendment",
    "platform_policy",
    "platform_guide",
    "platform_faq",
]
PlatformClientFilter = Literal["all", "web", "ios", "android", "desktop_win", "desktop_mac"]
UserRoleScope = Literal["all", "creator", "verified_creator", "incentive_enabled", "partner"]

DEFAULT_PLATFORM_AUTHORITY: dict[PlatformSourceType, float] = {
    "policy_amendment": 1.22,
    "platform_policy": 1.12,
    "platform_guide": 1.05,
    "platform_faq": 1.00,
}

DEFAULT_PLATFORM_LABELS: dict[PlatformSourceType, str] = {
    "policy_amendment": "规则补充公告",
    "platform_policy": "平台规则",
    "platform_guide": "操作指南",
    "platform_faq": "常见问题",
}

MAX_VERSION_CODE = 999_999_999
MAX_DATE_INT = 99_991_231
_SEMVER_RE = re.compile(r"(\d+)(?:\.(\d+))?(?:\.(\d+))?")
_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})")

_ROLE_HIERARCHY: dict[str, tuple[str, ...]] = {
    "all": ("all",),
    "creator": ("all", "creator"),
    "verified_creator": ("all", "creator", "verified_creator"),
    "incentive_enabled": ("all", "creator", "verified_creator", "incentive_enabled"),
    "partner": ("all", "creator", "verified_creator", "incentive_enabled", "partner"),
}


def version_to_code(version: str | None, *, default: int = 0) -> int:
    """Encode semver strings like '4.10.2' into comparable ints (4010002)."""
    raw = (version or "").strip()
    if not raw:
        return default
    m = _SEMVER_RE.search(raw)
    if not m:
        return default
    major = min(999, int(m.group(1)))
    minor = min(999, int(m.group(2) or 0))
    patch = min(999, int(m.group(3) or 0))
    return major * 1_000_000 + minor * 1_000 + patch


def date_to_int(date_str: str | None, *, default: int) -> int:
    """Encode ISO date 'YYYY-MM-DD' into sortable int YYYYMMDD."""
    raw = (date_str or "").strip()
    if not raw:
        return default
    m = _DATE_RE.match(raw)
    if not m:
        return default
    return int(m.group(1)) * 10_000 + int(m.group(2)) * 100 + int(m.group(3))


def expand_role_scopes(role: str | None) -> tuple[str, ...]:
    """Expand a user's role tier into all document `user_role` scopes they may read."""
    if not role:
        return ()
    return _ROLE_HIERARCHY.get(role, ("all", role))


@dataclass(frozen=True, slots=True)
class PlatformDocInput:
    """Structured platform help or policy document submitted to PlatformKBIndexer."""

    doc_id: str
    category: PlatformCategory
    source_type: PlatformSourceType
    title: str
    content: str
    status: DocumentStatus = "current"
    supersedes_doc_id: str | None = None
    authority_weight: float | None = None
    client_platform: PlatformClientFilter = "all"
    min_client_version: str = ""
    max_client_version: str = ""
    user_role: UserRoleScope = "all"
    effective_from: str = "2025-01-01"
    effective_to: str = ""
    entry_path: str = ""
    deep_link: str = ""
    rule_ref: str = ""

    def resolved_authority_weight(self) -> float:
        if self.authority_weight is not None:
            return float(self.authority_weight)
        return DEFAULT_PLATFORM_AUTHORITY[self.source_type]

    def resolved_min_version_code(self) -> int:
        return version_to_code(self.min_client_version, default=0)

    def resolved_max_version_code(self) -> int:
        return version_to_code(self.max_client_version, default=MAX_VERSION_CODE)

    def resolved_effective_from_int(self) -> int:
        return date_to_int(self.effective_from, default=20250101)

    def resolved_effective_to_int(self) -> int:
        return date_to_int(self.effective_to, default=MAX_DATE_INT)


@dataclass(frozen=True, slots=True)
class PlatformChunkFilter:
    """Structured pre-filter for platform help & policy Hybrid RAG."""

    category: str | None = None
    categories: tuple[str, ...] = ()
    status: str | None = "current"
    source_types: tuple[str, ...] = ()
    client_platform: str | None = None
    client_version: str | None = None
    user_role: str | None = None
    effective_on: str | None = None
    include_superseded_for_history: bool = False

    def effective_status(self) -> str | None:
        if self.include_superseded_for_history:
            return None
        return self.status

    def to_milvus_expr(self) -> str:
        clauses: list[str] = []
        eff_status = self.effective_status()
        if eff_status:
            clauses.append(f"status == {json.dumps(eff_status)}")
        if self.category:
            clauses.append(f"category == {json.dumps(self.category)}")
        if self.categories:
            quoted = ", ".join(json.dumps(c) for c in self.categories)
            clauses.append(f"category in [{quoted}]")
        if self.source_types:
            quoted = ", ".join(json.dumps(s) for s in self.source_types)
            clauses.append(f"source_type in [{quoted}]")
        if self.client_platform and self.client_platform != "all":
            clauses.append(f'client_platform in ["all", {json.dumps(self.client_platform)}]')
        if self.client_version:
            v_code = version_to_code(self.client_version, default=-1)
            if v_code >= 0:
                clauses.append(f"min_version_code <= {v_code} and max_version_code >= {v_code}")
        if self.user_role:
            allowed = expand_role_scopes(self.user_role)
            if allowed:
                quoted = ", ".join(json.dumps(r) for r in allowed)
                clauses.append(f"user_role in [{quoted}]")
        if self.effective_on:
            d_int = date_to_int(self.effective_on, default=-1)
            if d_int > 0:
                clauses.append(
                    f"effective_from_int <= {d_int} and effective_to_int >= {d_int}"
                )
        return " and ".join(clauses)


@dataclass(frozen=True, slots=True)
class PlatformCitation:
    """Machine-verifiable citation pointing to a platform help/policy document & feature entry."""

    citation_id: str
    child_id: str
    parent_id: str
    doc_id: str
    doc_title: str
    category: str
    source_type: str
    status: str
    location_label: str
    client_platform: str
    min_client_version: str
    max_client_version: str
    user_role: str
    effective_from: str
    effective_to: str
    entry_path: str
    deep_link: str
    rule_ref: str
    quote: str
    parent_content: str
    authority_weight: float
    dense_rank: int | None
    bm25_rank: int | None
    rrf_score: float
    rerank_score: float | None
    final_score: float
    governance_notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class PlatformRetrievalResult:
    """End-to-end output of PlatformRAGPipeline.retrieve()."""

    query: str
    citations: tuple[PlatformCitation, ...]
    context_text: str
    has_sufficient_evidence: bool
    top_score: float
    trace: RetrievalTrace
    cache_metadata: dict[str, Any] = field(default_factory=dict)
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "has_sufficient_evidence": self.has_sufficient_evidence,
            "top_score": self.top_score,
            "context_text": self.context_text,
            "citations": [c.to_dict() for c in self.citations],
            "trace": self.trace.to_dict(),
            "cache_metadata": self.cache_metadata,
            "evidence": self.evidence,
        }
