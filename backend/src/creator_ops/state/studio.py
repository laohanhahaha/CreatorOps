"""LangGraph State TypedDicts and typed result models for CreatorOps Studio Assistant."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Annotated, Any, Literal, TypedDict

from creator_ops.platform_kb.types import PlatformChunkFilter, PlatformCitation

AssistantIntent = Literal[
    "general_chat",
    "platform_guide",
    "policy_consult",
    "goal_assessment",
    "video_diagnosis",
    "account_analysis",
    "content_strategy",
    "data_analysis",
    "clarification",
    "out_of_scope",
]

VALID_ASSISTANT_INTENTS: frozenset[str] = frozenset(
    {
        "general_chat",
        "platform_guide",
        "policy_consult",
        "goal_assessment",
        "video_diagnosis",
        "account_analysis",
        "content_strategy",
        "data_analysis",
        "clarification",
        "out_of_scope",
    }
)

_LARGE_INT_RE = re.compile(r"\b\d{1,3}(?:,\d{3})+\b|\b\d{4,}\b")


def extract_integers(text: str) -> set[int]:
    """Extract formatted or 4+ digit integers for deterministic grounding checks."""
    out: set[int] = set()
    for raw in _LARGE_INT_RE.findall(text):
        try:
            out.add(int(raw.replace(",", "")))
        except ValueError:
            continue
    return out


def _append_messages(
    existing: list[dict[str, Any]],
    incoming: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not existing:
        return list(incoming)
    if not incoming:
        return list(existing)
    return [*existing, *incoming]


def _append_worker_results(
    existing: list[dict[str, Any]],
    incoming: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Reducer safely merging parallel LangGraph Send worker outputs without overwrite conflicts."""
    if not existing:
        return list(incoming)
    if not incoming:
        return list(existing)
    return [*existing, *incoming]


def serialize_filter(f: PlatformChunkFilter | None) -> dict[str, Any] | None:
    if f is None:
        return None
    return {
        "category": f.category,
        "categories": list(f.categories),
        "status": f.status,
        "source_types": list(f.source_types),
        "client_platform": f.client_platform,
        "client_version": f.client_version,
        "user_role": f.user_role,
        "effective_on": f.effective_on,
        "include_superseded_for_history": f.include_superseded_for_history,
    }


def deserialize_filter(raw: dict[str, Any] | None) -> PlatformChunkFilter | None:
    if not raw:
        return None
    return PlatformChunkFilter(
        category=raw.get("category"),
        categories=tuple(raw.get("categories") or ()),
        status=raw.get("status", "current"),
        source_types=tuple(raw.get("source_types") or ()),
        client_platform=raw.get("client_platform"),
        client_version=raw.get("client_version"),
        user_role=raw.get("user_role"),
        effective_on=raw.get("effective_on"),
        include_superseded_for_history=bool(raw.get("include_superseded_for_history", False)),
    )


def serialize_citation(cit: PlatformCitation) -> dict[str, Any]:
    data = cit.to_dict()
    data["governance_notes"] = list(cit.governance_notes)
    return data


def deserialize_citation(raw: dict[str, Any]) -> PlatformCitation:
    return PlatformCitation(
        citation_id=str(raw["citation_id"]),
        child_id=str(raw["child_id"]),
        parent_id=str(raw["parent_id"]),
        doc_id=str(raw["doc_id"]),
        doc_title=str(raw["doc_title"]),
        category=str(raw["category"]),
        source_type=str(raw["source_type"]),
        status=str(raw["status"]),
        location_label=str(raw.get("location_label") or ""),
        client_platform=str(raw.get("client_platform") or "all"),
        min_client_version=str(raw.get("min_client_version") or ""),
        max_client_version=str(raw.get("max_client_version") or ""),
        user_role=str(raw.get("user_role") or "all"),
        effective_from=str(raw.get("effective_from") or ""),
        effective_to=str(raw.get("effective_to") or ""),
        entry_path=str(raw.get("entry_path") or ""),
        deep_link=str(raw.get("deep_link") or ""),
        rule_ref=str(raw.get("rule_ref") or ""),
        quote=str(raw.get("quote") or ""),
        parent_content=str(raw.get("parent_content") or ""),
        authority_weight=float(raw.get("authority_weight") or 1.0),
        dense_rank=raw.get("dense_rank"),
        bm25_rank=raw.get("bm25_rank"),
        rrf_score=float(raw.get("rrf_score") or 0.0),
        rerank_score=raw.get("rerank_score"),
        final_score=float(raw.get("final_score") or 0.0),
        governance_notes=tuple(raw.get("governance_notes") or ()),
    )


class StudioGraphState(TypedDict, total=False):
    """Main LangGraph state for CreatorOps Supervisor + Dynamic Multi-Agent Orchestration."""

    # Request, tenant, session & memory context
    request_id: str
    session_id: str
    user_id: str
    creator_id: str
    user_goal: str
    conversation_summary: str
    long_term_memories: list[dict[str, Any]]
    analysis_snapshots: list[dict[str, Any]]

    # Working messages may contain drafts. Only finalized user/assistant pairs are reusable.
    delivered_history: list[dict[str, Any]]
    # Structured multi-turn analytical context persisted across checkpoints only after delivery.
    analysis_context: dict[str, Any]
    question: str
    messages: Annotated[list[dict[str, Any]], _append_messages]
    active_subquestions: list[str]

    # Dynamic multi-agent orchestration, planning, parallel Send fan-in & shared evidence store
    execution_mode: str  # 'direct_answer' | 'direct_tool_use' | 'single_agent_delegation' | 'multi_agent_collaboration'
    execution_plan: dict[str, Any] | None
    task_results: dict[str, dict[str, Any]]
    evidence_store: dict[str, dict[str, Any]]
    tool_history: list[dict[str, Any]]
    handoff_queue: list[dict[str, Any]]
    replan_count: int
    delegation_depth: int
    agents_invoked: list[str]
    executed_tool_call_ids: list[str]
    active_batch_meta: dict[str, Any] | None
    worker_results: Annotated[list[dict[str, Any]], _append_worker_results]

    # Retrieval & evidence state (unified across RAG subgraph & agent retries)
    query_plan: dict[str, Any] | None
    executed_queries: list[dict[str, Any]]
    prior_searches: dict[str, list[str]]
    search_rounds: int
    first_scope: dict[str, Any] | None
    focused_parts: list[str]
    retrieved_citations: dict[str, dict[str, Any]]
    supported_refs: list[str]
    rewrite_refs: list[str]
    subquestion_coverage: list[dict[str, Any]]
    missing_info: list[dict[str, Any]]
    retrieval_traces: list[dict[str, Any]]
    rag_stop_reason: str | None

    # Progressive skills, eligibility & Data Agent execution state
    skills_loaded: list[str]
    resources_read: list[str]
    profile_fetched: bool
    eligibility_assessments: list[dict[str, Any]]
    diagnosis_reports: list[dict[str, Any]]
    analytics_results: dict[str, Any]
    analytics_counters: dict[str, int]
    data_evidences: list[dict[str, Any]]
    analysis_plans: list[dict[str, Any]]
    hypotheses: list[dict[str, Any]]
    data_gaps: list[str]
    charts: list[dict[str, Any]]
    verified_numbers: list[int]

    # Tool & verification loop control state
    pending_tool_calls: list[dict[str, Any]]
    current_tool_call: dict[str, Any] | None
    pending_submission: dict[str, Any] | None
    verification_result: dict[str, Any] | None
    tool_events: list[dict[str, Any]]
    guard_events: list[dict[str, Any]]

    # Budgets, usage, version snapshots, and final verified output
    budget: dict[str, int]
    usage: dict[str, Any]
    kb_version_snapshot: int
    data_version_snapshot: str
    data_source_snapshot: str
    final_answer: dict[str, Any] | None
    used_fallback: bool


class RagSubgraphState(TypedDict, total=False):
    """Private state for the compiled Agentic RAG knowledge retrieval subgraph."""

    question: str
    requested_query: str
    requested_extras: list[str]
    requested_filter: dict[str, Any]
    search_rounds: int
    max_search_rounds: int
    first_scope: dict[str, Any] | None
    focused_parts: list[str]
    prior_searches: dict[str, list[str]]
    retrieved_citations: dict[str, dict[str, Any]]
    supported_refs: list[str]
    rewrite_refs: list[str]
    retrieval_traces: list[dict[str, Any]]
    verified_numbers: list[int]
    eligibility_present: bool
    analytics_present: bool

    active_subquestions: list[str]
    current_plan: dict[str, Any] | None
    executed_queries: list[dict[str, Any]]
    subquestion_coverage: list[dict[str, Any]]
    missing_info: list[dict[str, Any]]
    last_round_refs: list[str]
    last_round_new_parents: int
    last_round_sufficient: bool
    last_round_top_score: float
    last_filter_expr: str
    last_evidence_meta: dict[str, Any]
    subgraph_steps: int
    rewrite_attempted: bool
    action: str
    stop_reason: str
    reuse_op: str | None
    reuse_refs: list[str]

    tool_output_text: str
    tool_details: dict[str, Any]


class EligibilitySubgraphState(TypedDict, total=False):
    """Private state for the compiled Personalized Eligibility Assessment subgraph."""

    question: str
    rule_id: str
    requested_creator_id: str | None
    profile: dict[str, Any] | None
    assessment: dict[str, Any] | None
    verified_numbers: list[int]
    error_message: str | None
    tool_output_text: str
    tool_details: dict[str, Any]


class AnalyticsSubgraphState(TypedDict, total=False):
    """Dual-track Data Agent state supporting fast operators & autonomous multi-step exploration."""

    # Entry & mode inputs
    mode: str  # 'operator' | 'autonomous'
    question: str
    tool_name: str
    arguments: dict[str, Any]
    existing_diagnosis_reports: list[dict[str, Any]]
    existing_chart_ids: list[str]
    evidence_seq_start: int
    analysis_context: dict[str, Any]

    # Autonomous exploration planning & hypothesis state
    objective: str
    target_metrics: list[str]
    dimensions: list[str]
    time_range: dict[str, Any]
    filters: list[dict[str, Any]]
    exclude_video_ids: list[str]
    baseline_mode: str
    data_coverage: dict[str, Any]
    analysis_plan: dict[str, Any] | None
    plan_history: list[dict[str, Any]]
    executed_steps: list[dict[str, Any]]
    pending_steps: list[dict[str, Any]]
    step_outputs: dict[str, Any]
    executed_fingerprints: list[str]
    anomaly_signals: list[dict[str, Any]]
    hypotheses: list[dict[str, Any]]
    data_gaps: list[str]
    plan_rounds: int
    max_plan_rounds: int
    steps_executed: int
    max_steps: int
    consecutive_no_gain: int
    last_step_gain: int
    next_action: str
    stop_reason: str

    # Fast-track & shared outputs
    raw_payload: Any
    new_diagnosis_report: dict[str, Any] | None
    new_data_evidences: list[dict[str, Any]]
    new_charts: list[dict[str, Any]]
    updated_analysis_context: dict[str, Any]
    verified_numbers: list[int]
    counter_increment: str | None
    drilldown_hints: list[str]
    error_message: str | None
    tool_output_text: str
    tool_details: dict[str, Any]


class VerificationSubgraphState(TypedDict, total=False):
    """Private state for the compiled Answer Fact-Checking & Verification subgraph."""

    question: str
    submission: dict[str, Any]
    retrieved_citations: dict[str, dict[str, Any]]
    supported_refs: list[str]
    rewrite_refs: list[str]
    retrieval_traces: list[dict[str, Any]]
    search_rounds: int
    max_search_rounds: int
    eligibility_assessments: list[dict[str, Any]]
    diagnosis_reports: list[dict[str, Any]]
    data_evidences: list[dict[str, Any]]
    hypotheses: list[dict[str, Any]]
    charts: list[dict[str, Any]]
    analytics_counters: dict[str, int]
    verified_numbers: list[int]
    task_results: dict[str, dict[str, Any]]
    evidence_store: dict[str, dict[str, Any]]
    execution_mode: str

    # Stepwise verification findings
    violations: list[dict[str, str]]
    abstention_gap: dict[str, str] | None
    clarify_required: bool
    reflection_notes: list[str]
    verdict: dict[str, Any]


@dataclass(frozen=True, slots=True)
class SubmittedAnswer:
    intent: AssistantIntent
    answer_markdown: str
    citation_ids: tuple[str, ...]
    rule_ids: tuple[str, ...]
    entry_paths: tuple[str, ...]
    follow_up_suggestions: tuple[str, ...] = ()
    evidence_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class AssistantTokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class AssistantQueryResult:
    """Structured API result returned by CreatorAssistantService (backward compatible + Data Agent fields)."""

    creator_id: str
    client_platform: str
    client_version: str
    user_role: str
    as_of_date: str
    question: str
    intent: AssistantIntent
    answer_markdown: str
    citation_ids: tuple[str, ...]
    citations: tuple[dict[str, Any], ...]
    rule_ids: tuple[str, ...]
    entry_paths: tuple[str, ...]
    follow_up_suggestions: tuple[str, ...]
    eligibility_assessments: tuple[dict[str, Any], ...]
    diagnosis_reports: tuple[dict[str, Any], ...]
    charts: tuple[dict[str, Any], ...]
    skills_loaded: tuple[str, ...]
    resources_read: tuple[str, ...]
    search_rounds: int
    hook_blocks: tuple[dict[str, Any], ...]
    retrieval_traces: tuple[dict[str, Any], ...]
    tool_events: tuple[dict[str, Any], ...]
    usage: AssistantTokenUsage
    latency_ms: float
    timing: dict[str, Any] = field(default_factory=dict)
    used_fallback: bool = False
    verification: dict[str, Any] = field(default_factory=dict)
    subquestion_coverage: tuple[dict[str, Any], ...] = ()
    thread_id: str | None = None
    # Data Agent structured provenance & analytical artifacts
    data_source: str = "platform_simulated"
    data_date_range: dict[str, Any] = field(default_factory=dict)
    data_evidences: tuple[dict[str, Any], ...] = ()
    analysis_plans: tuple[dict[str, Any], ...] = ()
    hypotheses: tuple[dict[str, Any], ...] = ()
    analysis_context: dict[str, Any] = field(default_factory=dict)
    # Multi-Agent orchestration, unified evidence & execution replay metadata
    request_id: str | None = None
    execution_mode: str = "direct_answer"
    execution_plan: dict[str, Any] | None = None
    task_results: tuple[dict[str, Any], ...] = ()
    evidence_store: dict[str, dict[str, Any]] = field(default_factory=dict)
    handoff_events: tuple[dict[str, Any], ...] = ()
    execution_summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "creator_id": self.creator_id,
            "client_platform": self.client_platform,
            "client_version": self.client_version,
            "user_role": self.user_role,
            "as_of_date": self.as_of_date,
            "question": self.question,
            "intent": self.intent,
            "answer_markdown": self.answer_markdown,
            "citation_ids": list(self.citation_ids),
            "citations": list(self.citations),
            "rule_ids": list(self.rule_ids),
            "entry_paths": list(self.entry_paths),
            "follow_up_suggestions": list(self.follow_up_suggestions),
            "eligibility_assessments": list(self.eligibility_assessments),
            "diagnosis_reports": list(self.diagnosis_reports),
            "charts": list(self.charts),
            "skills_loaded": list(self.skills_loaded),
            "resources_read": list(self.resources_read),
            "search_rounds": self.search_rounds,
            "hook_blocks": list(self.hook_blocks),
            "retrieval_traces": list(self.retrieval_traces),
            "tool_events": list(self.tool_events),
            "usage": self.usage.to_dict(),
            "latency_ms": self.latency_ms,
            "used_fallback": self.used_fallback,
            "timing": self.timing,
            "verification": self.verification,
            "subquestion_coverage": list(self.subquestion_coverage),
            "thread_id": self.thread_id,
            "data_source": self.data_source,
            "data_date_range": self.data_date_range,
            "data_evidences": list(self.data_evidences),
            "analysis_plans": list(self.analysis_plans),
            "hypotheses": list(self.hypotheses),
            "analysis_context": self.analysis_context,
            "request_id": self.request_id,
            "execution_mode": self.execution_mode,
            "execution_plan": self.execution_plan,
            "task_results": list(self.task_results),
            "evidence_store": self.evidence_store,
            "handoff_events": list(self.handoff_events),
            "execution_summary": self.execution_summary,
        }
