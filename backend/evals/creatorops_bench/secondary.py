"""Probe numerical sensitivity on secondary model answers excluded from primary development."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evals.creatorops_bench.archive_pairs import check, perturb
from evals.creatorops_bench.challenge_set import ROOT
from evals.creatorops_bench.reference import gold
from evals.creatorops_bench.runtime import OUT, Row, cases, digest, load_rows, save, snapshot
from evals.creatorops_bench.scoring import selected_ids, supported


def run(stage: str, out: Path) -> None:
    target = out / f"secondary_{stage}.json"
    if stage != "replay" and target.exists():
        raise FileExistsError(target)
    s = snapshot()
    answers = []
    primary = {
        t["answer_markdown"]
        for r in load_rows(OUT / "runs.jsonl")
        if r["variant"] == "full" and r["attempt"] == 1
        for t in r["turns"]
    }
    refs = gold()
    items = {t["id"]: t for t in cases()}
    for directory in (OUT, OUT.parent / "creatorops_bench_v2"):
        meta = json.loads((directory / "manifest.json").read_text("utf8"))
        if any(s[k] != meta[k] for k in ("db", "cases")):
            raise ValueError("Mismatched data")
        for r in load_rows(directory / "runs.jsonl"):
            if r.get("error") or (
                directory == OUT and r["variant"] == "full" and r["attempt"] == 1
            ):
                continue
            c = items[r["id"]]
            for i, t in enumerate(r["turns"]):
                ref = refs[c["id"]][i]
                if "delta_pct" not in ref:
                    continue
                text = t["answer_markdown"]
                turn = c["turns"][i]
                entry: Row = dict(
                    batch=directory.name,
                    id=c["id"],
                    creator=c["creator"],
                    session=r["session"],
                    turn=i + 1,
                )
                answers.append(entry)
                selected = [e for e in t["data_evidences"] if e["evidence_id"] in selected_ids(t)]
                edit = perturb(text, ref, turn["metric"])
                if t["used_fallback"]:
                    entry["skip"] = "fallback"
                elif text in primary:
                    entry["skip"] = "duplicate"
                elif not edit or not supported(selected, c["creator"], turn, ref):
                    entry["skip"] = "no_sql_bound_edit"
                else:
                    altered, amount = edit
                    primary.add(text)
                    entry.update(
                        amount=amount,
                        changed_to=f"{float(amount) + 2.37:.2f}",
                        fingerprint=digest([text, altered, selected]),
                        original=check(text, turn["q"], t),
                        edited=check(altered, turn["q"], t),
                    )
    valid = [a for a in answers if not a.get("skip")]
    summary = dict(
        candidates=len(answers),
        pairs=len(valid),
        creators=len({a["creator"] for a in valid}),
        original_block=sum(bool(a["original"]) for a in valid),
        newly_blocked=sum(not a["original"] and bool(a["edited"]) for a in valid),
        both_allowed=sum(not a["original"] and not a["edited"] for a in valid),
    )
    frozen = digest(
        [{k: v for k, v in a.items() if k not in ("original", "edited")} for a in answers]
    )
    if stage != "baseline":
        base = json.loads((ROOT / "secondary_baseline.json").read_text("utf8"))
        if frozen != base["fingerprint"]:
            raise ValueError("Edited text, evidence or sampling changed")
        print(base["summary"], summary)
    save(target, dict(snapshot=s, fingerprint=frozen, summary=summary, rows=answers))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--stage", choices=("baseline", "final", "replay"), default="replay")
    args = parser.parse_args()
    run(args.stage, args.out)
