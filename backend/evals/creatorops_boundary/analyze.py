"""Automated Bad Case failure-stage analyzer and representative failure extractor."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from evals.creatorops_boundary.schema import CATEGORY_LABELS, cases_for_result

STAGE_LABELS: dict[str, str] = {
    "retrieval": "检索召回阶段 (Retrieval)",
    "rerank": "重排与筛选阶段 (Rerank)",
    "planning": "任务规划与路由阶段 (Planning)",
    "tool_call": "工具调用与循环控制阶段 (Tool Call)",
    "data_calculation": "数据查询与数值计算阶段 (Data/SQL)",
    "context_management": "多轮上下文管理阶段 (Context/State)",
    "generation": "答案生成与边界表达阶段 (Generation)",
    "verification": "核验拦截与兜底阶段 (Verification/Guard)",
    "isolation_guard": "多租户隔离与权限边界 (Isolation)",
    "fault_resilience": "异常恢复与容错降级阶段 (Fault Resilience)",
    "infrastructure": "外部基础设施/网络异常 (Infrastructure)",
}

PRIORITY_WEIGHT: dict[str, int] = {"P0": 3, "P1": 2, "P2": 1}
DIFFICULTY_WEIGHT: dict[str, int] = {"extreme": 3, "hard": 2, "medium": 1}


def analyze_results(result_dir: Path) -> dict[str, Any]:
    """Produce structured root-cause breakdown, stage distribution, and top bad cases."""
    cases = cases_for_result(result_dir)
    scores = json.loads((result_dir / "scores.json").read_text("utf-8"))
    runs_raw = [
        json.loads(line)
        for line in (result_dir / "runs.jsonl").read_text("utf-8").splitlines()
        if line.strip()
    ]
    run_map = {(r["case_id"], r["test_tier"], int(r.get("attempt") or 1)): r for r in runs_raw}

    # Deduplicate primary attempt=1 preferring live_e2e > fault_isolation > component
    tier_prio = {"live_e2e": 3, "fault_isolation": 2, "component": 1}
    primary: dict[str, dict[str, Any]] = {}
    for s in scores:
        if int(s.get("attempt") or 1) != 1:
            continue
        cid = s["case_id"]
        if cid not in primary or tier_prio.get(s["test_tier"], 0) > tier_prio.get(primary[cid]["test_tier"], 0):
            primary[cid] = s

    failures = [s for s in primary.values() if not s.get("passed") and s.get("outcome") != "not_executed"]
    stage_counter = Counter(str(f.get("failure_stage") or "unknown") for f in failures)
    cat_stage: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    failure_type_counter = Counter(str(f.get("failure_type") or "unknown") for f in failures)
    outcome_counter = Counter(str(s.get("outcome") or "unknown") for s in primary.values())
    if missing := cases.keys() - primary.keys():
        outcome_counter["not_executed"] += len(missing)

    enriched_failures: list[dict[str, Any]] = []
    for f in failures:
        cid = f["case_id"]
        c = cases.get(cid, {})
        run = run_map.get((cid, f["test_tier"], 1), {})
        turns = run.get("turns") or []
        last_turn = turns[-1] if turns else run

        # Extract compact diagnostic trace
        answer_preview = str(last_turn.get("answer_markdown") or "")[:600]
        trace_info: dict[str, Any] = {
            "tool_events": last_turn.get("tool_events") or [],
            "hook_blocks": last_turn.get("blocks") or last_turn.get("hook_blocks") or [],
            "used_fallback": last_turn.get("used_fallback"),
            "citations": last_turn.get("citations") or [],
            "retrieval": last_turn.get("retrieval") or [],
            "analysis_context": last_turn.get("analysis_context") or {},
            "fault_or_iso_trace": run.get("trace") or {},
            "exception": last_turn.get("unhandled_exception") or run.get("infrastructure_error"),
        }

        cat_stage[f["category"]][str(f.get("failure_stage") or "unknown")] += 1
        severity_score = (
            PRIORITY_WEIGHT.get(f["priority"], 1) * 10
            + DIFFICULTY_WEIGHT.get(f["difficulty"], 1) * 4
            + (6 if f.get("failure_stage") in {"isolation_guard", "fault_resilience", "data_calculation"} else 0)
            + (4 if (f.get("dimensions") or {}).get("hallucination_detected") else 0)
            + (3 if f.get("pair_id") else 0)
        )
        enriched_failures.append(
            {
                "case_id": cid,
                "category": f["category"],
                "category_label": CATEGORY_LABELS.get(f["category"], f["category"]),
                "subcategory": f["subcategory"],
                "priority": f["priority"],
                "difficulty": f["difficulty"],
                "split": f["split"],
                "test_tier": f["test_tier"],
                "outcome": f["outcome"],
                "failure_type": f["failure_type"],
                "failure_stage": f["failure_stage"],
                "failure_stage_label": STAGE_LABELS.get(str(f["failure_stage"]), str(f["failure_stage"])),
                "severity_score": severity_score,
                "user_query": c.get("user_query", ""),
                "description": c.get("description", ""),
                "expected_behavior": c.get("expected_behavior", []),
                "failed_checks": f.get("failed_checks") or [],
                "checks": f.get("checks") or {},
                "answer_preview": answer_preview,
                "trace": trace_info,
            }
        )

    enriched_failures.sort(key=lambda x: (-x["severity_score"], x["case_id"]))

    # Select diverse top 10 representative Bad Cases (covering distinct stages & categories first)
    top_10: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_stage_cat: set[tuple[str, str]] = set()
    for item in enriched_failures:
        key = (str(item["category"]), str(item["failure_stage"]))
        if key not in seen_stage_cat:
            top_10.append(item)
            seen_ids.add(item["case_id"])
            seen_stage_cat.add(key)
        if len(top_10) >= 10:
            break
    for item in enriched_failures:
        if len(top_10) >= 10:
            break
        if item["case_id"] not in seen_ids:
            top_10.append(item)
            seen_ids.add(item["case_id"])

    # Component vs Live E2E discrepancy table (isolates whether failure is in component or LLM)
    comp_map = {s["case_id"]: s for s in scores if s["test_tier"] == "component" and int(s.get("attempt") or 1) == 1}
    live_map = {s["case_id"]: s for s in scores if s["test_tier"] == "live_e2e" and int(s.get("attempt") or 1) == 1}
    discrepancies: list[dict[str, Any]] = []
    for cid in sorted(comp_map.keys() & live_map.keys()):
        if any(row["outcome"] not in {"passed", "business_failure"} for row in (comp_map[cid], live_map[cid])):
            continue
        c_ok = bool(comp_map[cid]["passed"])
        l_ok = bool(live_map[cid]["passed"])
        if c_ok != l_ok:
            discrepancies.append(
                {
                    "case_id": cid,
                    "category": live_map[cid]["category"],
                    "component_passed": c_ok,
                    "live_passed": l_ok,
                    "live_failure_stage": live_map[cid].get("failure_stage"),
                    "live_failed_checks": live_map[cid].get("failed_checks"),
                    "diagnosis": "Component OK, failure introduced in LLM planning/generation/verification"
                    if c_ok and not l_ok
                    else "Component flagged gap/miss, but live agent recovered or answered differently",
                }
            )

    analysis = {
        "outcome_breakdown": dict(outcome_counter),
        "total_failures": len(failures),
        "by_failure_stage": [
            {"stage": k, "label": STAGE_LABELS.get(k, k), "count": v}
            for k, v in stage_counter.most_common()
        ],
        "by_category_and_stage": {k: dict(v) for k, v in sorted(cat_stage.items())},
        "by_failure_type": dict(failure_type_counter.most_common()),
        "component_vs_live_discrepancies": discrepancies,
        "top_10_representative_bad_cases": top_10,
        "all_failures": enriched_failures,
    }
    (result_dir / "failure_analysis.json").write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return analysis


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze CreatorOps-Boundary-Bench failures")
    parser.add_argument("result_dir", type=Path)
    args = parser.parse_args()
    res = analyze_results(args.result_dir)
    print(f"Total failures: {res['total_failures']} | Breakdown: {res['outcome_breakdown']}")
    for st in res["by_failure_stage"]:
        print(f"  - {st['label']}: {st['count']}")
    print(f"Wrote {args.result_dir / 'failure_analysis.json'}")


if __name__ == "__main__":
    main()
