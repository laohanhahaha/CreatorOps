"""Build a self-contained, offline HTML drill-down of the first full attempt per case."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evals.creatorops_bench.reference import gold
from evals.creatorops_bench.report import GROUPS, build, route_counts
from evals.creatorops_bench.runtime import HERE, OUT, Row, load_rows, run_cases, save
from evals.creatorops_bench.scoring import recovered


def dataset(out: Path) -> Row:
    report = build(out)
    refs = gold()
    meta = json.loads((out / "manifest.json").read_text("utf8"))
    tasks = {c["id"]: c for c in run_cases(meta)}
    scores = json.loads((out / "scores.json").read_text("utf8"))
    results = []
    for row, score in zip(load_rows(out / "runs.jsonl"), scores, strict=True):
        if row["variant"] != "full" or row["attempt"] != 1:
            continue
        key = row["id"]
        task = tasks[key]
        routes = route_counts([{**row, **score}])
        details = []
        for i, turn in enumerate(task["turns"]):
            t = row["turns"][i] if i < len(row["turns"]) else {}
            details.append(
                dict(
                    question=turn["q"],
                    answer=t.get("answer_markdown", row.get("error", "该轮没有返回结果")),
                    ref={**refs[key][i], **{k: v for k, v in turn.items() if k != "q" and v}},
                    blocks=t.get("blocks", []),
                    docs=[c["doc_id"] for c in t.get("citations", [])],
                    checks=score["checks"][i] if i < len(score["checks"]) else {},
                    tools=[
                        e["tool"] + (" ×" if e["is_error"] else "")
                        for e in t.get("tool_events", [])
                    ],
                    scope=t.get("analysis_context", {}).get("excluded_video_ids"),
                    data=[
                        dict(
                            id=e["evidence_id"],
                            op=e["operator"],
                            videos=e["summary"].get("sample_videos"),
                            start=e["time_range"].get("start_date"),
                            end=e["time_range"].get("end_date"),
                            excluded=e["summary"].get("excluded_video_ids"),
                        )
                        for e in t.get("data_evidences", [])
                    ],
                )
            )
        repeats = sorted(
            (s["attempt"], s["passed"]) for s in scores if s["variant"] == "full" and s["id"] == key
        )
        results.append(
            dict(
                id=key,
                session=row["session"],
                creator=task["creator"],
                passed=score["passed"],
                failed=score["failed"],
                repeats=repeats,
                turns=details,
                ms=row["elapsed_ms"],
                tokens=row["usage"]["total_tokens"],
                planned=bool(routes["planned"]),
                replanned=bool(routes["replanned"]),
                recovered=any(recovered(t) for t in row["turns"]),
                fallback=any(t["used_fallback"] for t in row["turns"]),
                error=row.get("error"),
            )
        )
    return dict(
        groups={k: v for k, v in GROUPS.items() if any(i[0] == k for i, _, _ in meta["schedule"])},
        rephrased=report["rephrased"],
        items=sorted(results, key=lambda x: x["id"]),
        model=report["model"],
        mode=report["mode"],
        primary=report["primary"],
        stable=report["stability"],
        complete=report["primary_complete"],
        service=report["service"],
        scoring=report["scoring"],
    )


def attach_wording(primary: Row, rewritten: Row) -> Row:
    """Link distinct sessions without pooling denominators or accepting partial pairs."""
    if (
        primary["rephrased"]
        or not rewritten["rephrased"]
        or not primary["complete"]
        or not rewritten["complete"]
        or any(primary[k] != rewritten[k] for k in ("model", "mode", "service", "scoring"))
    ):
        raise ValueError("Compare complete, matching original and rephrased runs")
    original = {r["id"]: r for r in primary["items"] if r["id"][0] in "AD"}
    new = {r["id"]: r for r in rewritten["items"]}
    if len(original) != 35 or original.keys() != new.keys():
        raise ValueError("Expected 35 matched A and D tasks")
    if {r["session"] for r in original.values()} & {r["session"] for r in new.values()}:
        raise ValueError("Comparisons require separate sessions")
    for k, a in original.items():
        b = new[k]
        x, y = a["turns"][0], b["turns"][0]
        if a["creator"] != b["creator"] or x["ref"] != y["ref"] or x["question"] == y["question"]:
            raise ValueError(f"Mismatched task or unchanged question {k}")
        a["rewrite"] = b
    pairs = {}
    for group in ("A", "D"):
        ids = sorted(k for k in original if k.startswith(group))
        results: Row = dict(n=len(ids))
        for metric in ("planned", "replanned", "passed"):
            before = {k for k in ids if original[k][metric]}
            after = {k for k in ids if new[k][metric]}
            results[metric] = dict(
                original=len(before),
                rewritten=len(after),
                both=sorted(before & after),
                only_original=sorted(before - after),
                only_rewritten=sorted(after - before),
                neither=sorted(set(ids) - (before | after)),
            )
        pairs[group] = results
    primary["wording_pairs"] = pairs
    return pairs


def render(out: Path, compare_wording: Path | None = None) -> None:
    payload = dataset(out)
    if compare_wording:
        pairs = attach_wording(payload, dataset(compare_wording))
        save(out / "wording_pairs.json", pairs)
    template = (HERE / "dashboard.html").read_text("utf8")
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    (out / "explorer.html").write_text(template.replace("__BENCHMARK__", encoded), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--compare-wording", type=Path, help="Attach the separate 35-question run")
    args = parser.parse_args()
    render(args.out, args.compare_wording)
