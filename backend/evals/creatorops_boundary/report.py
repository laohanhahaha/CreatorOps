"""Generate interactive single-file HTML report and structured summaries for CreatorOps-Boundary-Bench."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from evals.creatorops_boundary.analyze import STAGE_LABELS, analyze_results
from evals.creatorops_boundary.schema import CATEGORY_LABELS, cases_for_result

TEMPLATE_PATH = Path(__file__).with_name("report.html")


def build_report(result_dir: Path) -> Path:
    """Compile summary.json, scores.json, runs.jsonl, and failure_analysis.json into explorer.html."""
    summary_doc = json.loads((result_dir / "summary.json").read_text("utf-8"))
    scores = json.loads((result_dir / "scores.json").read_text("utf-8"))
    runs_raw = [
        json.loads(line)
        for line in (result_dir / "runs.jsonl").read_text("utf-8").splitlines()
        if line.strip()
    ]
    analysis = analyze_results(result_dir)
    cases = cases_for_result(result_dir)
    run_map = {(r["case_id"], r["test_tier"], int(r.get("attempt") or 1)): r for r in runs_raw}

    # Build primary attempt=1 list (prefer live_e2e > fault_isolation > component)
    tier_prio = {"live_e2e": 3, "fault_isolation": 2, "component": 1}
    primary: dict[str, dict[str, Any]] = {}
    repeats_map: dict[str, list[list[Any]]] = {}
    for s in scores:
        cid = s["case_id"]
        att = int(s.get("attempt") or 1)
        if s["test_tier"] == "live_e2e":
            repeats_map.setdefault(cid, []).append([att, bool(s.get("passed"))])
        if att != 1:
            continue
        if cid not in primary or tier_prio.get(s["test_tier"], 0) > tier_prio.get(primary[cid]["test_tier"], 0):
            primary[cid] = s

    items: list[dict[str, Any]] = []
    for cid, case in sorted(cases.items()):
        sc = primary.get(cid)
        if sc is None:
            items.append(
                {
                    "id": cid,
                    "category": case["category"],
                    "category_label": CATEGORY_LABELS.get(case["category"], case["category"]),
                    "subcategory": case["subcategory"],
                    "priority": case["priority"],
                    "difficulty": case["difficulty"],
                    "split": case["split"],
                    "data_source": case["data_source"],
                    "pair_id": case.get("pair_id"),
                    "test_tier": "not_executed",
                    "outcome": "not_executed",
                    "reason": ("此项需要真实会话，离线未执行。" if summary_doc["meta"].get("tier_requested") == "offline"
                               else "没有本次运行的执行记录。"),
                    "passed": False,
                    "failure_stage": None,
                    "query": case["user_query"],
                    "description": case["description"],
                    "checks": {},
                    "turns": [],
                    "trace": {},
                    "ms": 0,
                    "tokens": 0,
                    "repeats": [],
                }
            )
            continue

        run = run_map.get((cid, sc["test_tier"], 1), {})
        turns_view: list[dict[str, Any]] = []
        for t in run.get("turns") or []:
            turns_view.append(
                {
                    "turn": t.get("turn", 1),
                    "question": t.get("question", case["user_query"]),
                    "answer": t.get("answer_markdown", ""),
                    "blocks": t.get("blocks") or [b.get("rule") for b in (t.get("hook_blocks") or [])],
                    "docs": sorted({str(c.get("doc_id")) for c in (t.get("citations") or []) if c.get("doc_id")}),
                    "tools": [
                        f"{'× ' if e.get('is_error') else ''}{e.get('tool')}"
                        for e in (t.get("tool_events") or [])
                    ],
                    "analysis_context": t.get("analysis_context") or {},
                    "used_fallback": bool(t.get("used_fallback")),
                }
            )
        items.append(
            {
                "id": cid,
                "category": case["category"],
                "category_label": CATEGORY_LABELS.get(case["category"], case["category"]),
                "subcategory": case["subcategory"],
                "priority": case["priority"],
                "difficulty": case["difficulty"],
                "split": case["split"],
                "data_source": case["data_source"],
                "construction_method": case["construction_method"],
                "failure_type": case["failure_type"],
                "pair_id": case.get("pair_id"),
                "test_tier": sc["test_tier"],
                "outcome": sc["outcome"],
                "reason": sc.get("reason"),
                "passed": bool(sc["passed"]),
                "failure_stage": sc.get("failure_stage"),
                "failure_stage_label": STAGE_LABELS.get(str(sc.get("failure_stage")), "") if sc.get("failure_stage") else "",
                "query": case["user_query"],
                "description": case["description"],
                "expected_behavior": case["expected_behavior"],
                "forbidden_behavior": case["forbidden_behavior"],
                "checks": sc.get("checks") or {},
                "failed_checks": sc.get("failed_checks") or [],
                "dimensions": sc.get("dimensions") or {},
                "turns": turns_view,
                "trace": run.get("trace") or {k: run[k] for k in ("citations", "has_sufficient_evidence", "eligibility_assessments") if k in run},
                "ms": sc.get("elapsed_ms") or 0,
                "tokens": int((sc.get("usage") or {}).get("total_tokens") or 0),
                "repeats": sorted(repeats_map.get(cid, [])),
            }
        )

    payload = {
        "meta": summary_doc["meta"],
        "summary": summary_doc["unified_primary"],
        "by_tier": summary_doc.get("by_tier_detailed") or {},
        "analysis": {
            "by_failure_stage": analysis["by_failure_stage"],
            "outcome_breakdown": analysis["outcome_breakdown"],
            "top_10": [x["case_id"] for x in analysis["top_10_representative_bad_cases"]],
        },
        "categories": CATEGORY_LABELS,
        "stages": STAGE_LABELS,
        "items": items,
    }
    encoded = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    html = TEMPLATE_PATH.read_text("utf-8").replace("__BOUNDARY_DATA__", encoded, 1)
    out_path = result_dir / "explorer.html"
    out_path.write_text(html, encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build interactive HTML report for CreatorOps-Boundary-Bench")
    parser.add_argument("result_dir", type=Path)
    args = parser.parse_args()
    out = build_report(args.result_dir)
    print(f"Generated interactive boundary report -> {out}")


if __name__ == "__main__":
    main()
