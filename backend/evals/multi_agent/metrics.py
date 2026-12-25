"""15 Multi-Agent Evaluation Metrics supporting multi-path equivalence and simple vs complex splits."""

from __future__ import annotations

import statistics
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class CaseEvalScore:
    """Per-case graded outcome across all 15 multi-agent quality, routing, and efficiency metrics."""

    case_id: str
    category: str
    complexity: str  # 'simple' | 'medium' | 'complex' | 'multi_turn' | 'reliability'
    arm: str
    task_success: bool
    intent_coverage: float  # 0..1
    routing_accurate: bool
    task_decomposition_quality: float  # 0..1
    tool_selection_accuracy: float  # 0..1
    tool_execution_success_rate: float  # 0..1
    evidence_groundedness: float  # 0..1
    numerical_accuracy: float  # 0..1
    citation_accuracy: float  # 0..1
    unnecessary_delegation: bool
    replanning_attempted: bool
    replanning_succeeded: bool
    multi_turn_consistent: bool | None
    execution_mode: str
    parallel_used: bool
    latency_ms: float
    total_tokens: int
    cost_usd: float
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class SuiteEvalSummary:
    """Aggregated suite metrics matching Section 14 specifications."""

    arm: str
    n_cases: int
    task_success_rate: float
    intent_coverage: float
    routing_accuracy: float
    task_decomposition_quality: float
    tool_selection_accuracy: float
    tool_execution_success_rate: float
    evidence_groundedness: float
    numerical_accuracy: float
    citation_accuracy: float
    unnecessary_delegation_rate: float
    replanning_success_rate: float | None
    multi_turn_consistency: float | None
    parallel_usage_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    mean_tokens_per_task: float
    total_tokens: int
    cost_per_task_usd: float
    simple_summary: dict[str, Any]
    complex_summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, round((p / 100.0) * (len(s) - 1))))
    return round(s[idx], 2)


def _slice_summary(rows: list[CaseEvalScore]) -> dict[str, Any]:
    if not rows:
        return {"n": 0}
    n = len(rows)
    lats = [r.latency_ms for r in rows]
    return {
        "n": n,
        "task_success_rate": round(sum(1 for r in rows if r.task_success) / n, 4),
        "routing_accuracy": round(sum(1 for r in rows if r.routing_accurate) / n, 4),
        "unnecessary_delegation_rate": round(
            sum(1 for r in rows if r.unnecessary_delegation) / n, 4
        ),
        "evidence_groundedness": round(statistics.mean(r.evidence_groundedness for r in rows), 4),
        "numerical_accuracy": round(statistics.mean(r.numerical_accuracy for r in rows), 4),
        "p50_latency_ms": _pct(lats, 50),
        "p95_latency_ms": _pct(lats, 95),
        "mean_tokens": round(statistics.mean(r.total_tokens for r in rows), 1),
        "cost_per_task_usd": round(statistics.mean(r.cost_usd for r in rows), 6),
    }


def aggregate_suite_metrics(arm: str, rows: list[CaseEvalScore]) -> SuiteEvalSummary:
    n = max(1, len(rows))
    lats = [r.latency_ms for r in rows]
    replan_rows = [r for r in rows if r.replanning_attempted]
    mt_rows = [r for r in rows if r.multi_turn_consistent is not None]
    simple_rows = [r for r in rows if r.complexity == "simple"]
    complex_rows = [r for r in rows if r.complexity != "simple"]

    return SuiteEvalSummary(
        arm=arm,
        n_cases=len(rows),
        task_success_rate=round(sum(1 for r in rows if r.task_success) / n, 4),
        intent_coverage=round(statistics.mean(r.intent_coverage for r in rows), 4) if rows else 0.0,
        routing_accuracy=round(sum(1 for r in rows if r.routing_accurate) / n, 4),
        task_decomposition_quality=round(
            statistics.mean(r.task_decomposition_quality for r in rows), 4
        )
        if rows
        else 0.0,
        tool_selection_accuracy=round(statistics.mean(r.tool_selection_accuracy for r in rows), 4)
        if rows
        else 0.0,
        tool_execution_success_rate=round(
            statistics.mean(r.tool_execution_success_rate for r in rows), 4
        )
        if rows
        else 0.0,
        evidence_groundedness=round(statistics.mean(r.evidence_groundedness for r in rows), 4)
        if rows
        else 0.0,
        numerical_accuracy=round(statistics.mean(r.numerical_accuracy for r in rows), 4)
        if rows
        else 0.0,
        citation_accuracy=round(statistics.mean(r.citation_accuracy for r in rows), 4)
        if rows
        else 0.0,
        unnecessary_delegation_rate=round(
            sum(1 for r in rows if r.unnecessary_delegation) / n, 4
        ),
        replanning_success_rate=round(
            sum(1 for r in replan_rows if r.replanning_succeeded) / len(replan_rows), 4
        )
        if replan_rows
        else None,
        multi_turn_consistency=round(
            sum(1 for r in mt_rows if r.multi_turn_consistent) / len(mt_rows), 4
        )
        if mt_rows
        else None,
        parallel_usage_rate=round(sum(1 for r in rows if r.parallel_used) / n, 4),
        p50_latency_ms=_pct(lats, 50),
        p95_latency_ms=_pct(lats, 95),
        mean_tokens_per_task=round(statistics.mean(r.total_tokens for r in rows), 1) if rows else 0.0,
        total_tokens=sum(r.total_tokens for r in rows),
        cost_per_task_usd=round(statistics.mean(r.cost_usd for r in rows), 6) if rows else 0.0,
        simple_summary=_slice_summary(simple_rows),
        complex_summary=_slice_summary(complex_rows),
    )
