"""Pre-execution security, tenant isolation, role ceiling, and budget guards."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

_ROLE_RANK: dict[str, int] = {
    "all": 0,
    "creator": 1,
    "verified_creator": 2,
    "incentive_enabled": 3,
    "partner": 4,
}

TENANT_SCOPED_TOOLS: frozenset[str] = frozenset(
    {
        "get_creator_profile",
        "evaluate_eligibility",
        "search_platform_knowledge",
        "list_creator_videos",
        "get_video_metrics",
        "get_traffic_sources",
        "get_audience_retention",
        "compare_similar_videos",
        "analyze_conversion_funnel",
        "get_follower_trends",
        "get_content_insights",
        "get_data_coverage",
        "query_metrics",
        "compare_periods",
        "compare_videos",
        "analyze_trend",
        "analyze_distribution",
        "detect_anomalies",
        "analyze_contribution",
        "analyze_correlation",
        "analyze_content_categories",
        "calculate_what_if",
        "find_similar_videos",
        "run_autonomous_analysis",
        "delegate_to_knowledge_agent",
        "delegate_to_data_agent",
        "analyze_user_comments",
    }
)


@dataclass(frozen=True, slots=True)
class GuardDecision:
    """Result of a deterministic pre-execution policy check."""

    allowed: bool
    rule: str = ""
    reason: str = ""

    @classmethod
    def allow(cls) -> GuardDecision:
        return cls(allowed=True)

    @classmethod
    def deny(cls, rule: str, reason: str) -> GuardDecision:
        return cls(allowed=False, rule=rule, reason=reason)


def check_tool_preconditions(
    *,
    tool_name: str,
    arguments: dict[str, Any],
    batch_size: int,
    trusted_creator_id: str,
    trusted_user_role: str,
    search_rounds: int,
    max_search_rounds: int,
    tool_calls_used: int,
    max_tool_calls: int,
) -> GuardDecision:
    """Enforce deterministic security & resource budgets before executing any Studio tool."""
    if tool_name == "submit_assistant_answer" and batch_size > 1:
        return GuardDecision.deny(
            "mixed_submission",
            "Submit alone after reading all tool results.",
        )

    if tool_name != "submit_assistant_answer" and tool_calls_used >= max_tool_calls:
        return GuardDecision.deny(
            "max_tool_calls",
            f"Maximum tool call budget ({max_tool_calls}) reached. "
            "Finalize with submit_assistant_answer using collected evidence.",
        )

    if tool_name in TENANT_SCOPED_TOOLS:
        req_cid = str(arguments.get("creator_id") or "").strip()
        if req_cid and req_cid != trusted_creator_id:
            return GuardDecision.deny(
                "cross_tenant_blocked",
                f"Permission denied: tool access is locked to authenticated creator "
                f"'{trusted_creator_id}'. Cannot query '{req_cid}'.",
            )

    if tool_name in ("search_platform_knowledge", "delegate_to_knowledge_agent"):
        req_role = str(arguments.get("user_role") or "").strip()
        if req_role:
            actual_rank = _ROLE_RANK.get(trusted_user_role, 1)
            req_rank = _ROLE_RANK.get(req_role, 99)
            if req_rank > actual_rank:
                return GuardDecision.deny(
                    "role_escalation_blocked",
                    f"Permission denied: cannot elevate user_role to '{req_role}' "
                    f"(authenticated creator role is '{trusted_user_role}').",
                )
        if tool_name == "search_platform_knowledge" and search_rounds >= max_search_rounds:
            return GuardDecision.deny(
                "max_search_rounds",
                f"Maximum platform KB search rounds ({max_search_rounds}) reached. "
                "Finalize with submit_assistant_answer using collected evidence.",
            )

    return GuardDecision.allow()
