"""Compiled dual-track LangGraph Data Agent & Video Diagnosis Subgraph."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from langgraph.graph import END, START, StateGraph

from creator_ops.nodes.analytics_nodes import (
    analyze_observations_node,
    authorize_and_cache_check_node,
    decide_next_action_node,
    evaluate_hypotheses_node,
    execute_analytics_op_node,
    execute_plan_steps_node,
    extract_charts_and_signals_node,
    inspect_data_coverage_node,
    plan_analysis_node,
    resolve_analysis_scope_node,
    route_after_auth,
    route_after_coverage,
    route_after_decide,
    route_analytics_entry,
    synthesize_analysis_node,
)
from creator_ops.state import AnalyticsSubgraphState, StudioRuntimeContext


def build_analytics_subgraph() -> Any:
    """
    Compile the dual-track Data Agent StateGraph:
      - Track A (Fast Operator / Compat): authorize_and_cache -> execute_op -> extract_charts -> END
      - Track B (Autonomous Exploration): resolve_scope -> inspect_coverage -> plan <-> execute/observe/hypothesize/decide -> synthesize -> END
    """
    builder = StateGraph(AnalyticsSubgraphState, context_schema=StudioRuntimeContext)

    # Track A nodes
    builder.add_node("authorize_and_cache_check", authorize_and_cache_check_node)
    builder.add_node("execute_analytics_op", execute_analytics_op_node)
    builder.add_node("extract_charts_and_signals", extract_charts_and_signals_node)

    # Track B autonomous planning & hypothesis verification nodes
    builder.add_node("resolve_analysis_scope", resolve_analysis_scope_node)
    builder.add_node("inspect_data_coverage", inspect_data_coverage_node)
    builder.add_node("plan_analysis", plan_analysis_node)
    builder.add_node("execute_plan_steps", execute_plan_steps_node)
    builder.add_node("analyze_observations", analyze_observations_node)
    builder.add_node("evaluate_hypotheses", evaluate_hypotheses_node)
    builder.add_node("decide_next_action", decide_next_action_node)
    builder.add_node("synthesize_analysis", synthesize_analysis_node)

    builder.add_conditional_edges(
        START,
        route_analytics_entry,
        {
            "authorize_and_cache_check": "authorize_and_cache_check",
            "resolve_analysis_scope": "resolve_analysis_scope",
        },
    )

    # Track A edges
    builder.add_conditional_edges(
        "authorize_and_cache_check",
        route_after_auth,
        {
            "execute_analytics_op": "execute_analytics_op",
            "extract_charts_and_signals": "extract_charts_and_signals",
        },
    )
    builder.add_edge("execute_analytics_op", "extract_charts_and_signals")
    builder.add_edge("extract_charts_and_signals", END)

    # Track B edges
    builder.add_edge("resolve_analysis_scope", "inspect_data_coverage")
    builder.add_conditional_edges(
        "inspect_data_coverage",
        route_after_coverage,
        {
            "plan_analysis": "plan_analysis",
            "synthesize_analysis": "synthesize_analysis",
        },
    )
    builder.add_edge("plan_analysis", "execute_plan_steps")
    builder.add_edge("execute_plan_steps", "analyze_observations")
    builder.add_edge("analyze_observations", "evaluate_hypotheses")
    builder.add_edge("evaluate_hypotheses", "decide_next_action")
    builder.add_conditional_edges(
        "decide_next_action",
        route_after_decide,
        {
            "plan_analysis": "plan_analysis",
            "synthesize_analysis": "synthesize_analysis",
        },
    )
    builder.add_edge("synthesize_analysis", END)

    return builder.compile(name="analytics_data_agent_subgraph")


@lru_cache(maxsize=1)
def get_analytics_subgraph() -> Any:
    return build_analytics_subgraph()
