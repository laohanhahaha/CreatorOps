"""Rescore the recorded v1 live conversations without calling any model or changing source results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evals.creatorops_boundary import RESULTS_ROOT
from evals.creatorops_boundary.holdout import rubric_digest
from evals.creatorops_boundary.report import build_report
from evals.creatorops_boundary.runner import (
    CASES_PATH,
    build_parser,
    load_ground_truth,
    score_records,
)
from evals.creatorops_boundary.schema import file_sha256, load_cases_jsonl


def replay(source: Path, out: Path):
    manifest = json.loads((source / "manifest.json").read_text("utf-8"))
    cases = [
        c
        for c in load_cases_jsonl(CASES_PATH)
        if c["category"] not in {"agent_fault_boundary", "isolation_permission_boundary"}
    ]
    definitions = {r["id"]: r["definition"] for r in manifest["jobs"] if r["suite"] == "boundary"}
    if definitions != {c["case_id"]: c for c in cases}:
        raise ValueError("History does not cover the same v1 questions")
    recorded = [
        row for row in load_cases_jsonl(source / "runs.jsonl") if row["suite"] == "boundary"
    ]
    if len(recorded) != len(cases) or {r["id"] for r in recorded} != set(definitions):
        raise ValueError("Expected one trajectory per v1 live question")
    rows = [r["run"] for r in recorded]
    if any(r["id"] != r["run"]["case_id"] or r["run"]["test_tier"] != "live_e2e" for r in recorded):
        raise ValueError("Mismatched trajectory")
    out.mkdir(exist_ok=False, parents=True)
    (out / "runs.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    args = build_parser().parse_args(["--tier", "live", "--mode", manifest["mode"]])
    results = score_records(
        args,
        cases,
        cases,
        load_ground_truth(),
        rows,
        out,
        replay_meta={
            "tier_requested": "historical_replay",
            "replay_source": source.name,
            "source_sha256": file_sha256(source / "runs.jsonl"),
            "rubric_sha256": rubric_digest(),
            "llm_model": manifest["model"],
            "new_model_calls": 0,
        },
    )
    original = {r["id"]: r["passed"] for r in recorded}
    changes = [
        {
            "id": s["case_id"],
            "original": original[s["case_id"]],
            "rescored": s["passed"],
            "failed_checks": s["failed_checks"],
        }
        for s in results["scores"]
        if s["passed"] != original[s["case_id"]]
    ]
    (out / "changes.json").write_text(
        json.dumps(changes, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    build_report(out)
    print(results["summary"]["overall"]["counts"])
    print(changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=RESULTS_ROOT.parent / "unified_v1")
    parser.add_argument("--out", type=Path, default=RESULTS_ROOT / "unified_v1_rescored")
    options = parser.parse_args()
    replay(options.source, options.out)
