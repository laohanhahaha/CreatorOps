"""LangGraph State TypedDict and structured result models for Comment Triage Agent."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Annotated, Any, Literal, TypedDict

from .studio import _append_messages

AgentAction = Literal[
    "reply_with_citation",
    "ask_clarification",
    "check_resource",
    "escalate_human",
    "knowledge_gap",
]

VALID_AGENT_ACTIONS: frozenset[str] = frozenset(
    {
        "reply_with_citation",
        "ask_clarification",
        "check_resource",
        "escalate_human",
        "knowledge_gap",
    }
)


class CommentGraphState(TypedDict, total=False):
    """LangGraph State for Comment Review Triage workflow."""

    comment_text: str
    messages: Annotated[list[dict[str, Any]], _append_messages]
    search_rounds: int
    retrieved_citations: dict[str, dict[str, Any]]
    retrieval_traces: list[dict[str, Any]]
    skills_loaded: list[str]
    resources_read: list[str]
    hook_blocks: list[dict[str, Any]]
    tool_events: list[dict[str, Any]]
    logged_gaps: list[dict[str, Any]]
    pending_tool_calls: list[dict[str, Any]]
    pending_draft: dict[str, Any] | None
    submitted_draft: dict[str, Any] | None
    turns_used: int
    correction_attempts: int
    usage: dict[str, Any]
    used_fallback: bool


@dataclass(frozen=True, slots=True)
class SubmittedDraft:
    """Structured business decision produced by `submit_review_draft`."""

    draft_id: str | None
    action: AgentAction
    draft_text: str
    citation_ids: tuple[str, ...]
    intent: str
    reasoning: str


@dataclass(frozen=True, slots=True)
class TokenUsageSummary:
    """Normalized LLM token & cost accounting."""

    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    total_tokens: int
    cost_usd: float


@dataclass(frozen=True, slots=True)
class CommentTriageResult:
    """End-to-end result of running the LangGraph Comment Triage workflow."""

    comment_id: str
    video_id: str | None
    comment: str
    action: AgentAction
    draft_text: str
    intent: str
    reasoning: str
    draft_id: str | None
    citation_ids: tuple[str, ...]
    citations: tuple[dict[str, Any], ...]
    logged_gaps: tuple[dict[str, Any], ...]
    skills_loaded: tuple[str, ...]
    resources_read: tuple[str, ...]
    search_rounds: int
    hook_blocks: tuple[dict[str, Any], ...]
    retrieval_traces: tuple[dict[str, Any], ...]
    tool_events: tuple[dict[str, Any], ...]
    usage: TokenUsageSummary
    latency_ms: float
    used_fallback: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
