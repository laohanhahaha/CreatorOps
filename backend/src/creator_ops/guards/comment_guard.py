"""Deterministic safety & grounding guard for Comment Triage LangGraph workflow."""

from __future__ import annotations

import re
from typing import Any

from creator_ops.domain.comment_rules import is_commercial_escalation_comment
from creator_ops.guards.policy import GuardDecision
from creator_ops.state import VALID_AGENT_ACTIONS

_TIMESTAMP_RE = re.compile(r"\b\d{2}:\d{2}\b")


def check_comment_tool_guard(
    *,
    tool_name: str,
    search_rounds: int,
    max_search_rounds: int,
) -> GuardDecision:
    if tool_name == "rag_search" and search_rounds >= max_search_rounds:
        return GuardDecision.deny(
            "max_search_rounds",
            f"Maximum RAG retrieval rounds ({max_search_rounds}) reached. "
            "Do not search again; finalize with submit_review_draft using collected "
            "evidence, ask_clarification, or knowledge_gap.",
        )
    return GuardDecision.allow()


def verify_comment_draft(
    *,
    comment_text: str,
    draft_args: dict[str, Any],
    retrieved_citations: dict[str, dict[str, Any]],
) -> GuardDecision:
    """Enforce commercial red line, verified citation IDs, and grounded MM:SS timestamps."""
    action = str(draft_args.get("action") or "").strip()
    if action not in VALID_AGENT_ACTIONS:
        return GuardDecision.deny("invalid_action", f"Invalid action '{action}'.")

    draft_text = str(draft_args.get("draft_text") or "").strip()
    if not draft_text:
        return GuardDecision.deny("empty_draft", "draft_text must be non-empty.")

    cids = [str(c).strip() for c in (draft_args.get("citation_ids") or []) if str(c).strip()]

    if is_commercial_escalation_comment(comment_text) and action != "escalate_human":
        return GuardDecision.deny(
            "commercial_red_line",
            "This comment involves refund, payment, commercial licensing, invoice, or "
            "business sponsorship. Policy requires action='escalate_human' for creator handling.",
        )

    if action == "reply_with_citation":
        if not cids:
            valid_ids = sorted(retrieved_citations)
            return GuardDecision.deny(
                "missing_citations",
                "action='reply_with_citation' requires at least one verified citation_id "
                f"from rag_search. Available IDs: {valid_ids or 'none (call rag_search first or use knowledge_gap)'}.",
            )
        unknown = [cid for cid in cids if cid not in retrieved_citations]
        if unknown:
            valid_ids = sorted(retrieved_citations)
            return GuardDecision.deny(
                "fabricated_citation_id",
                f"Unknown citation_ids {unknown}. Only cite IDs actually returned by "
                f"rag_search in this session: {valid_ids}.",
            )
        mentioned_ts = set(_TIMESTAMP_RE.findall(draft_text))
        if mentioned_ts:
            allowed_ts = set(_TIMESTAMP_RE.findall(comment_text))
            for cid in cids:
                cit = retrieved_citations[cid]
                allowed_ts.update(_TIMESTAMP_RE.findall(str(cit.get("location_label") or "")))
                allowed_ts.update(_TIMESTAMP_RE.findall(str(cit.get("quote") or "")))
                allowed_ts.update(_TIMESTAMP_RE.findall(str(cit.get("parent_content") or "")))
            ungrounded_ts = sorted(mentioned_ts - allowed_ts)
            if ungrounded_ts:
                return GuardDecision.deny(
                    "ungrounded_timestamp",
                    f"Draft mentions timestamps {ungrounded_ts} that do not appear in the "
                    f"cited passages {cids} (valid timestamps: {sorted(allowed_ts)}). "
                    "Remove fabricated timestamps or cite the passage containing them.",
                )

    return GuardDecision.allow()
