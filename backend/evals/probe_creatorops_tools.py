"""Measure projected tool content for a two-call video diagnosis without contacting any model."""

from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from statistics import mean, median
from typing import Any

from creator_ops.config import get_settings
from creator_ops.domain import (
    compute_conversion_funnel,
    compute_similar_videos_comparison,
)
from creator_ops.platform import PlatformRepository

ROOT = Path(__file__).parent / "results" / "creatorops_probe"
Row = dict[str, Any]


def measure(repo: PlatformRepository, scenario: Row) -> Row:
    cid, vid = scenario["creator_id"], scenario["video_id"]
    a = compute_similar_videos_comparison(repo, cid, vid)
    # Reconstruct the original two-tool payload for this historical size simulation.
    b = compute_conversion_funnel(repo, cid, vid)
    if b.pop("peer_video_ids") != a["peer_video_ids"] or b.pop("baseline_limit") != 10:
        raise ValueError(f"Peer selection mismatch for {vid}")
    for first, second in [
        ("rows", "comparison_rows"),
        ("markdown_table", "comparison_table"),
        ("what_if_ctr_recovery", "what_if_ctr_recovery"),
        ("peer_sample_size", "peer_sample_size"),
    ]:
        if a[first] != b[second]:
            raise ValueError(f"Inconsistent tool result for {vid} ({first})")
    if a["video_id"] != b["video"]["video_id"]:
        raise ValueError("Video mismatch")
    # Keep the full b for UI charts/table and preserve ids from a. Only the LLM view is reduced.
    merged = {**b, "peer_video_ids": a["peer_video_ids"]}
    compact = {k: v for k, v in merged.items() if k not in {"charts", "comparison_table"}}
    original = sum(len(json.dumps(data, ensure_ascii=False, indent=2)) for data in (a, b))
    pretty = len(json.dumps(merged, ensure_ascii=False, indent=2))
    wire = json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
    replay = json.loads(wire)
    if (
        replay["comparison_rows"] != a["rows"]
        or replay["signals"] != b["signals"]
        or replay["what_if_ctr_recovery"] != a["what_if_ctr_recovery"]
    ):
        raise ValueError("Projection failed")
    return dict(
        case=scenario["scenario_id"],
        before_chars=original,
        merged_chars=pretty,
        projected_chars=len(wire),
        charts=len(b["charts"]),
    )


def run(out: Path) -> None:
    cfg = get_settings()
    with closing(
        sqlite3.connect(cfg.resolved_sqlite_path().as_uri() + "?mode=ro", uri=True)
    ) as conn:
        conn.row_factory = sqlite3.Row
        repo = PlatformRepository(conn)
        rows = [measure(repo, r) for r in repo.list_scenarios(flagship_only=False) if r["video_id"]]
    totals = {
        key: sum(r[key] for r in rows)
        for key in ("before_chars", "merged_chars", "projected_chars")
    }
    latency_trace = ROOT.parent / "creatorops_m12" / "agent_eval_trace.jsonl"
    trace = [json.loads(line) for line in latency_trace.read_text(encoding="utf8").splitlines()]
    old_cases = {}
    for kind in sorted({r["actual_intent"] for r in trace}):
        sub = [r for r in trace if r["actual_intent"] == kind]
        old_cases[kind] = dict(
            n=len(sub),
            mean_s=round(mean(r["latency_ms"] for r in sub) / 1000, 3),
            median_s=round(median(r["latency_ms"] for r in sub) / 1000, 3),
            mean_tokens=round(mean(r["total_tokens"] for r in sub)),
            hook_blocks=sum(r["hook_blocks"] for r in sub),
        )
    res = dict(
        historical_by_intent=old_cases,
        video_cases=len(rows),
        sum_chars=totals,
        mean_chars={k: round(v / len(rows), 1) for k, v in totals.items()},
        merged_reduction=round(1 - totals["merged_chars"] / totals["before_chars"], 5),
        projected_reduction=round(1 - totals["projected_chars"] / totals["before_chars"], 5),
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    with out.open("x", encoding="utf8") as f:
        json.dump({**res, "paired_video_checks": rows}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "tool_sizes.json")
    run(parser.parse_args().out)
