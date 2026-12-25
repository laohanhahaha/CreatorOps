"""Compiled LangGraph Answer Fact-Checking, Cross-Agent Conflict & Reflection Subgraph."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from langgraph.graph import END, START, StateGraph

from creator_ops.nodes.verification_nodes import (
    check_citations_and_refs_node,
    check_cross_agent_and_reflection_node,
    check_evidence_and_preconditions_node,
    check_grounding_and_claims_node,
    decide_verification_verdict_node,
)
from creator_ops.state import StudioRuntimeContext, VerificationSubgraphState


def build_verification_subgraph() -> Any:
    """Compile the multi-stage deterministic verification + selective LLM reflection StateGraph."""
    builder = StateGraph(VerificationSubgraphState, context_schema=StudioRuntimeContext)
    builder.add_node("check_citations_and_refs", check_citations_and_refs_node)
    builder.add_node("check_evidence_and_preconditions", check_evidence_and_preconditions_node)
    builder.add_node("check_grounding_and_claims", check_grounding_and_claims_node)
    builder.add_node("check_cross_agent_and_reflection", check_cross_agent_and_reflection_node)
    builder.add_node("decide_verification_verdict", decide_verification_verdict_node)

    builder.add_edge(START, "check_citations_and_refs")
    builder.add_edge("check_citations_and_refs", "check_evidence_and_preconditions")
    builder.add_edge("check_evidence_and_preconditions", "check_grounding_and_claims")
    builder.add_edge("check_grounding_and_claims", "check_cross_agent_and_reflection")
    builder.add_edge("check_cross_agent_and_reflection", "decide_verification_verdict")
    builder.add_edge("decide_verification_verdict", END)
    return builder.compile(name="answer_verification_subgraph")


@lru_cache(maxsize=1)
def get_verification_subgraph() -> Any:
    return build_verification_subgraph()
