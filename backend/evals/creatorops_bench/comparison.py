"""Render paired verdicts and all known misses without any service dependencies."""

from __future__ import annotations

import json
from pathlib import Path

from evals.creatorops_bench.challenge import paired, read_pairs
from evals.creatorops_bench.challenge_set import ROOT
from evals.creatorops_bench.runtime import HERE, Row, save


def read(path: str) -> Row:
    return json.loads((ROOT / path).read_text("utf8"))


def sensitivity(rows: list[Row]) -> Row:
    # Isolate the two comparison rules; compact historical records omit other verified numbers.
    changes = {"period_change_mismatch", "follow_change_mismatch"}
    kept = [a for a in rows if "original" in a]
    return dict(
        n=len(kept),
        creators=len({a["creator"] for a in kept}),
        already_blocked=sum(bool(changes.intersection(a["original"])) for a in kept),
        detects_edit=sum(
            not changes.intersection(a["original"]) and bool(changes.intersection(a["edited"]))
            for a in kept
        ),
        misses_edit=sum(not changes.intersection(a["original"] + a["edited"]) for a in kept),
        any_rule_blocks_original=sum(bool(a["original"]) for a in kept),
    )


def render() -> Path:
    fixture = read_pairs()
    sources = ["before.json", "after.json", "current/replay.json"]
    logs = [read(name) for name in sources]
    rows = fixture["pairs"]
    for log in logs:
        if log["fixture"] != fixture["fingerprint"] or [r["id"] for r in log["results"]] != [
            r["id"] for r in rows
        ]:
            raise ValueError("Mismatched or out-of-order pairs")
    stages = [paired(logs[0], log, "holdout")["after"] for log in logs]
    output = []
    for i, r in enumerate(rows):
        if r["split"] != "holdout":
            continue
        checks = [log["results"][i] for log in logs]
        output.append(
            dict(**r, decisions=[{k: x[k] for k in ("valid", "invalid")} for x in checks])
        )
    archive = {
        name: sensitivity(read(name)["rows"])
        for name in (
            "archive_before.json",
            "archive_after.json",
            "current/archive_replay.json",
            "secondary_baseline.json",
            "secondary_final.json",
        )
    }
    save(ROOT / "archive_sensitivity.json", archive)
    data = json.dumps(
        dict(stages=stages, items=output, fixture=fixture["fingerprint"], archive=archive),
        ensure_ascii=False,
        separators=(",", ":"),
    ).replace("<", r"\u003c")
    page = ROOT / "comparison.html"
    page.write_text(
        (HERE / "comparison.html").read_text("utf8").replace("__PAIRS__", data), encoding="utf8"
    )
    return page


if __name__ == "__main__":
    print(render())
