"""Unit tests for the Multi-Agent Evaluation Suite (18 cases, 8 acceptance scenarios, 15 metrics)."""

from __future__ import annotations

from evals.multi_agent import (
    ACCEPTANCE_SCENARIOS,
    MULTI_AGENT_EVAL_CASES,
    CaseEvalScore,
    aggregate_suite_metrics,
)


def test_eval_suite_covers_18_categories_and_8_acceptance_scenarios() -> None:
    assert len(MULTI_AGENT_EVAL_CASES) == 18
    assert len({c.case_id for c in MULTI_AGENT_EVAL_CASES}) == 18
    assert len({c.category for c in MULTI_AGENT_EVAL_CASES}) == 18
    assert len(ACCEPTANCE_SCENARIOS) == 8
    assert len({c.case_id for c in ACCEPTANCE_SCENARIOS}) == 8


def test_metrics_aggregation_separates_simple_and_complex_and_supports_multipath() -> None:
    rows = [
        CaseEvalScore(
            case_id="ma_01_direct_answer",
            category="simple_direct_answer",
            complexity="simple",
            arm="D_adaptive_dynamic",
            task_success=True,
            intent_coverage=1.0,
            routing_accurate=True,
            task_decomposition_quality=1.0,
            tool_selection_accuracy=1.0,
            tool_execution_success_rate=1.0,
            evidence_groundedness=1.0,
            numerical_accuracy=1.0,
            citation_accuracy=1.0,
            unnecessary_delegation=False,
            replanning_attempted=False,
            replanning_succeeded=False,
            multi_turn_consistent=None,
            execution_mode="direct_answer",
            parallel_used=False,
            latency_ms=800.0,
            total_tokens=450,
            cost_usd=0.0002,
        ),
        CaseEvalScore(
            case_id="ma_05_multi_agent_parallel",
            category="multi_agent_parallel",
            complexity="complex",
            arm="D_adaptive_dynamic",
            task_success=True,
            intent_coverage=1.0,
            routing_accurate=True,
            task_decomposition_quality=1.0,
            tool_selection_accuracy=1.0,
            tool_execution_success_rate=1.0,
            evidence_groundedness=1.0,
            numerical_accuracy=1.0,
            citation_accuracy=1.0,
            unnecessary_delegation=False,
            replanning_attempted=True,
            replanning_succeeded=True,
            multi_turn_consistent=True,
            execution_mode="multi_agent_collaboration",
            parallel_used=True,
            latency_ms=4200.0,
            total_tokens=4200,
            cost_usd=0.0018,
        ),
    ]
    summary = aggregate_suite_metrics("D_adaptive_dynamic", rows)
    assert summary.n_cases == 2
    assert summary.task_success_rate == 1.0
    assert summary.unnecessary_delegation_rate == 0.0
    assert summary.replanning_success_rate == 1.0
    assert summary.multi_turn_consistency == 1.0
    assert summary.parallel_usage_rate == 0.5
    assert summary.simple_summary["n"] == 1
    assert summary.complex_summary["n"] == 1
    assert summary.simple_summary["p50_latency_ms"] == 800.0
    assert summary.complex_summary["p50_latency_ms"] == 4200.0
