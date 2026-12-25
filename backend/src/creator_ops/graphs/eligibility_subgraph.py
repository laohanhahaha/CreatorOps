"""Compiled LangGraph Personalized Eligibility Assessment Subgraph."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from langgraph.graph import END, START, StateGraph

from creator_ops.nodes.eligibility_nodes import (
    check_hypothetical_premises_node,
    compute_eligibility_metrics_node,
    load_account_and_rule_node,
    package_eligibility_output_node,
    route_after_compute,
    route_after_load,
)
from creator_ops.state import EligibilitySubgraphState, StudioRuntimeContext


def build_eligibility_subgraph() -> Any:
    """Compile the deterministic eligibility evaluation StateGraph."""
    builder = StateGraph(EligibilitySubgraphState, context_schema=StudioRuntimeContext)
    builder.add_node("load_account_and_rule", load_account_and_rule_node)
    builder.add_node("compute_eligibility_metrics", compute_eligibility_metrics_node)
    builder.add_node("check_hypothetical_premises", check_hypothetical_premises_node)
    builder.add_node("package_eligibility_output", package_eligibility_output_node)

    builder.add_edge(START, "load_account_and_rule")
    builder.add_conditional_edges(
        "load_account_and_rule",
        route_after_load,
        {
            "compute_eligibility_metrics": "compute_eligibility_metrics",
            "package_eligibility_output": "package_eligibility_output",
        },
    )
    builder.add_conditional_edges(
        "compute_eligibility_metrics",
        route_after_compute,
        {
            "check_hypothetical_premises": "check_hypothetical_premises",
            "package_eligibility_output": "package_eligibility_output",
        },
    )
    builder.add_edge("check_hypothetical_premises", "package_eligibility_output")
    builder.add_edge("package_eligibility_output", END)
    return builder.compile(name="eligibility_assessment_subgraph")


@lru_cache(maxsize=1)
def get_eligibility_subgraph() -> Any:
    return build_eligibility_subgraph()
