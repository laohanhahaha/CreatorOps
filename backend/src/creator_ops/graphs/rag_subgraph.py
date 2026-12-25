"""Compiled LangGraph Agentic RAG Knowledge Retrieval Subgraph."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from langgraph.graph import END, START, StateGraph

from creator_ops.nodes.rag_nodes import (
    assess_evidence_node,
    hybrid_retrieve_node,
    lock_scope_and_plan_node,
    plan_followup_node,
    plan_rewrite_node,
    route_after_assess,
    route_after_plan,
    route_after_replan,
    synthesize_evidence_node,
)
from creator_ops.state import RagSubgraphState, StudioRuntimeContext


def build_rag_subgraph() -> Any:
    """Compile the reusable LangGraph StateGraph for Agentic RAG retrieval."""
    builder = StateGraph(RagSubgraphState, context_schema=StudioRuntimeContext)
    builder.add_node("lock_scope_and_plan", lock_scope_and_plan_node)
    builder.add_node("hybrid_retrieve", hybrid_retrieve_node)
    builder.add_node("assess_evidence", assess_evidence_node)
    builder.add_node("plan_followup", plan_followup_node)
    builder.add_node("plan_rewrite", plan_rewrite_node)
    builder.add_node("synthesize_evidence", synthesize_evidence_node)

    builder.add_edge(START, "lock_scope_and_plan")
    builder.add_conditional_edges(
        "lock_scope_and_plan",
        route_after_plan,
        {
            "hybrid_retrieve": "hybrid_retrieve",
            "synthesize_evidence": "synthesize_evidence",
        },
    )
    builder.add_edge("hybrid_retrieve", "assess_evidence")
    builder.add_conditional_edges(
        "assess_evidence",
        route_after_assess,
        {
            "plan_followup": "plan_followup",
            "plan_rewrite": "plan_rewrite",
            "synthesize_evidence": "synthesize_evidence",
        },
    )
    builder.add_conditional_edges(
        "plan_followup",
        route_after_replan,
        {
            "hybrid_retrieve": "hybrid_retrieve",
            "synthesize_evidence": "synthesize_evidence",
        },
    )
    builder.add_conditional_edges(
        "plan_rewrite",
        route_after_replan,
        {
            "hybrid_retrieve": "hybrid_retrieve",
            "synthesize_evidence": "synthesize_evidence",
        },
    )
    builder.add_edge("synthesize_evidence", END)
    return builder.compile(name="agentic_rag_subgraph")


@lru_cache(maxsize=1)
def get_rag_subgraph() -> Any:
    return build_rag_subgraph()
