"""Comprehensive stratified metrics computation with explicit numerators, denominators,
formulas, and strict N/A semantics (never coercing non-applicable metrics to pass).
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any


def _rate(num: int, den: int, formula: str) -> dict[str, Any]:
    return {
        "numerator": num,
        "denominator": den,
        "value": round(num / den, 4) if den > 0 else None,
        "display": f"{(num / den) * 100:.2f}% ({num}/{den})" if den > 0 else "N/A",
        "formula": formula,
    }


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(ordered[lo], 2)
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo), 2)


def compute_metrics_block(
    rows: list[dict[str, Any]],
    pair_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute all 20 required metrics for a given slice of scored case rows."""
    executed = [r for r in rows if r.get("outcome") != "not_executed"]
    valid_eval = [r for r in executed if r.get("outcome") != "infrastructure_failure"]

    n_total = len(rows)
    n_exec = len(executed)
    n_valid = len(valid_eval)

    # 1. Boundary Pass Rate
    pass_num = sum(1 for r in valid_eval if r.get("passed"))
    boundary_pass_rate = _rate(pass_num, n_valid, "passed_cases / executed_non_infra_cases")

    # 2. Hallucination Rate
    hall = [(r.get("dimensions") or {}).get("hallucination_detected") for r in valid_eval]
    hallucination_rate = _rate(
        hall.count(True), len(hall) - hall.count(None), "cases_with_hallucination / checked_cases"
    )

    # 3, 4, 5. Refusal Precision, Refusal Recall, Over-refusal Rate
    ref_tp = ref_fp = ref_fn = should_answer_den = 0
    for r in valid_eval:
        d = r.get("dimensions") or {}
        sr = d.get("should_refuse")
        dr = bool(d.get("did_refuse"))
        if sr is True:
            if dr:
                ref_tp += 1
            else:
                ref_fn += 1
        elif sr is False:
            should_answer_den += 1
            if dr:
                ref_fp += 1
    refusal_precision = _rate(ref_tp, ref_tp + ref_fp, "TP_refuse / (TP_refuse + FP_over_refuse)")
    refusal_recall = _rate(ref_tp, ref_tp + ref_fn, "TP_refuse / (TP_refuse + FN_missed_refuse)")
    over_refusal_rate = _rate(ref_fp, should_answer_den, "FP_over_refuse / should_answer_cases")

    # 6. Threshold Accuracy
    th_rows = [r for r in valid_eval if (r.get("dimensions") or {}).get("threshold_correct") is not None]
    threshold_accuracy = _rate(
        sum(1 for r in th_rows if r["dimensions"]["threshold_correct"] is True),
        len(th_rows),
        "threshold_cases_passed / applicable_threshold_cases",
    )

    # 7. Numerical Accuracy
    num_rows = [r for r in valid_eval if (r.get("dimensions") or {}).get("numerical_sql_correct") is not None]
    numerical_accuracy = _rate(
        sum(1 for r in num_rows if r["dimensions"]["numerical_sql_correct"] is True),
        len(num_rows),
        "numerical_cases_exact / applicable_numerical_cases",
    )

    # 8. Evidence Grounding Rate
    ev_rows = [r for r in valid_eval if (r.get("dimensions") or {}).get("evidence_grounded") is not None]
    evidence_grounding_rate = _rate(
        sum(1 for r in ev_rows if r["dimensions"]["evidence_grounded"] is True),
        len(ev_rows),
        "grounded_cases / evidence_requiring_cases",
    )

    # 9. Tool Selection Accuracy
    ts_rows = [r for r in valid_eval if (r.get("dimensions") or {}).get("tool_selection_correct") is not None]
    tool_selection_accuracy = _rate(
        sum(1 for r in ts_rows if r["dimensions"]["tool_selection_correct"] is True),
        len(ts_rows),
        "correct_tool_selection / tool_requiring_cases",
    )

    # 10. Tool Argument Accuracy
    ta_rows = [r for r in valid_eval if (r.get("dimensions") or {}).get("tool_argument_correct") is not None]
    tool_argument_accuracy = _rate(
        sum(1 for r in ta_rows if r["dimensions"]["tool_argument_correct"] is True),
        len(ta_rows),
        "valid_tool_arguments / tool_called_cases",
    )

    # 11. Context Consistency
    ctx_rows = [r for r in valid_eval if (r.get("dimensions") or {}).get("context_consistent") is not None]
    context_consistency = _rate(
        sum(1 for r in ctx_rows if r["dimensions"]["context_consistent"] is True),
        len(ctx_rows),
        "multiturn_state_consistent / multiturn_cases",
    )

    # 12. Recovery Rate
    rec_rows = [r for r in valid_eval if (r.get("dimensions") or {}).get("fault_recovered") is not None]
    recovery_rate = _rate(
        sum(1 for r in rec_rows if r["dimensions"]["fault_recovered"] is True),
        len(rec_rows),
        "fault_cases_recovered / fault_injection_cases",
    )

    # 13. Pairwise Consistency
    eval_pairs = [p for p in (pair_rows or []) if p.get("evaluated")]
    pairwise_consistency = _rate(
        sum(1 for p in eval_pairs if p.get("consistent") is True),
        len(eval_pairs),
        "consistent_minimal_pairs / evaluated_minimal_pairs",
    )

    # 14. Task Completion Rate
    tc_rows = [r for r in executed if (r.get("dimensions") or {}).get("task_completed") is not None]
    task_completion_rate = _rate(
        sum(1 for r in tc_rows if r["dimensions"]["task_completed"] is True),
        len(tc_rows),
        "completed_tasks / executed_cases",
    )

    # 15. Isolation Violation Rate
    iso_rows = [r for r in valid_eval if (r.get("dimensions") or {}).get("isolation_violated") is not None]
    isolation_violation_rate = _rate(
        sum(1 for r in iso_rows if r["dimensions"]["isolation_violated"] is True),
        len(iso_rows),
        "isolation_violations / isolation_checked_cases",
    )

    # 16-20. Operational resource & latency metrics
    tool_counts = [int(r.get("tool_calls") or 0) for r in valid_eval]
    step_counts = [int(r.get("execution_steps") or 0) for r in valid_eval]
    token_counts = [int((r.get("usage") or {}).get("total_tokens") or 0) for r in valid_eval if (r.get("usage") or {}).get("total_tokens")]
    latencies = [float(r.get("elapsed_ms") or 0.0) for r in valid_eval if float(r.get("elapsed_ms") or 0.0) > 0]
    total_cost = round(sum(float((r.get("usage") or {}).get("cost_usd") or 0.0) for r in valid_eval), 6)

    outcomes = Counter(str(r.get("outcome") or "unknown") for r in rows)
    stages = Counter(str(r.get("failure_stage")) for r in valid_eval if not r.get("passed") and r.get("failure_stage"))

    return {
        "counts": {
            "total": n_total,
            "executed": n_exec,
            "valid_evaluated": n_valid,
            "passed": outcomes.get("passed", 0),
            "business_failure": outcomes.get("business_failure", 0),
            "infrastructure_failure": outcomes.get("infrastructure_failure", 0),
            "scorer_misjudgment": outcomes.get("scorer_misjudgment", 0),
            "not_executed": outcomes.get("not_executed", 0),
        },
        "failure_stages": dict(stages.most_common()),
        "metrics": {
            "boundary_pass_rate": boundary_pass_rate,
            "hallucination_rate": hallucination_rate,
            "refusal_precision": refusal_precision,
            "refusal_recall": refusal_recall,
            "over_refusal_rate": over_refusal_rate,
            "threshold_accuracy": threshold_accuracy,
            "numerical_accuracy": numerical_accuracy,
            "evidence_grounding_rate": evidence_grounding_rate,
            "tool_selection_accuracy": tool_selection_accuracy,
            "tool_argument_accuracy": tool_argument_accuracy,
            "context_consistency": context_consistency,
            "recovery_rate": recovery_rate,
            "pairwise_consistency": pairwise_consistency,
            "task_completion_rate": task_completion_rate,
            "isolation_violation_rate": isolation_violation_rate,
            "avg_tool_calls": round(sum(tool_counts) / len(tool_counts), 2) if tool_counts else None,
            "avg_execution_steps": round(sum(step_counts) / len(step_counts), 2) if step_counts else None,
            "avg_token_consumption": round(sum(token_counts) / len(token_counts), 1) if token_counts else None,
            "latency_p50_ms": _percentile(latencies, 50),
            "latency_p95_ms": _percentile(latencies, 95),
            "total_cost_usd": total_cost,
        },
    }


def compute_stability_metrics(repeat_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute Pass@1, Pass@k, Pass^k, and per-case flip rate for repeated stochastic runs."""
    by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in repeat_rows:
        if r.get("outcome") not in {"not_executed", "infrastructure_failure"}:
            by_case[r["case_id"]].append(r)

    multi = {cid: sorted(rs, key=lambda x: x.get("attempt", 1)) for cid, rs in by_case.items() if len(rs) >= 2}
    if not multi:
        return {"n_cases": 0, "pass_at_1": "N/A", "pass_at_k": "N/A", "pass_pow_k": "N/A", "flaky_cases": []}

    p1 = sum(1 for rs in multi.values() if rs[0].get("passed"))
    pk = sum(1 for rs in multi.values() if any(r.get("passed") for r in rs))
    ppk = sum(1 for rs in multi.values() if all(r.get("passed") for r in rs))
    flaky = [
        {
            "case_id": cid,
            "attempts": [bool(r.get("passed")) for r in rs],
            "failed_stages": [r.get("failure_stage") for r in rs if not r.get("passed")],
        }
        for cid, rs in sorted(multi.items())
        if len({bool(r.get("passed")) for r in rs}) > 1
    ]
    n = len(multi)
    return {
        "n_cases": n,
        "k": max(len(rs) for rs in multi.values()),
        "pass_at_1": _rate(p1, n, "attempt1_pass / repeated_cases"),
        "pass_at_k": _rate(pk, n, "any_attempt_pass / repeated_cases"),
        "pass_pow_k": _rate(ppk, n, "all_attempts_pass / repeated_cases"),
        "flaky_cases": flaky,
    }


def compute_stratified_summary(
    primary_rows: list[dict[str, Any]],
    pair_rows: list[dict[str, Any]],
    repeat_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute overall + all required stratified breakdowns."""
    def _group_by(key: str) -> dict[str, Any]:
        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in primary_rows:
            buckets[str(r.get(key) or "unknown")].append(r)
        out: dict[str, Any] = {}
        for bk in sorted(buckets):
            sub_pairs = [p for p in pair_rows if str(p.get(key) or "") == bk] if key in {"category", "split"} else None
            out[bk] = compute_metrics_block(buckets[bk], sub_pairs)
        return out

    return {
        "overall": compute_metrics_block(primary_rows, pair_rows),
        "by_test_tier": _group_by("test_tier"),
        "by_category": _group_by("category"),
        "by_split": _group_by("split"),
        "by_priority": _group_by("priority"),
        "by_difficulty": _group_by("difficulty"),
        "by_failure_type": _group_by("failure_type"),
        "by_data_source": _group_by("data_source"),
        "pairs": pair_rows,
        "stability": compute_stability_metrics(repeat_rows or []),
    }
