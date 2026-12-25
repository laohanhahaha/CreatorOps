"""Swap just the question when checking the same archived answer and edited percentage."""

import argparse
import json
from pathlib import Path

from evals.creatorops_bench.archive_pairs import check, perturb
from evals.creatorops_bench.reference import gold
from evals.creatorops_bench.runtime import Row, digest, load_rows, run_cases, save, snapshot


def compare(original: Path, rewritten: Path) -> Row:
    dirs = (original, rewritten)
    meta = [json.loads((d / "manifest.json").read_text("utf8")) for d in dirs]
    current = snapshot()
    if (
        "wording" in meta[0]
        or "wording" not in meta[1]
        or any(meta[0][k] != meta[1][k] for k in ("service", "model", "mode", "cases", "db"))
        or any(meta[0][k] != current[k] for k in ("cases", "db"))
    ):
        raise ValueError("Need matched original and rewritten tasks and current SQL references")
    tasks = [{c["id"]: c["turns"][0] for c in run_cases(m) if c["id"][0] == "A"} for m in meta]
    refs = gold()
    rules = {"follow_change_mismatch", "period_change_mismatch"}
    results = []
    for i, d in enumerate(dirs):
        batch = load_rows(d / "runs.jsonl")
        info = json.loads((d / "sensitivity.json").read_text("utf8"))
        if info["archive"] != digest(batch):
            raise ValueError("Rerun the sensitivity check on this archive first")
        signatures = {
            r["id"]: r["fingerprint"]
            for r in info["rows"]
            if r["id"][0] == "A" and not r.get("skip")
        }
        for j, target in enumerate(dirs):
            blocked, hit, miss = [], [], []
            for row in batch:
                key = row["id"]
                if key not in signatures or row["variant"] != "full" or row["attempt"] != 1:
                    continue
                turn = row["turns"][0]
                answer = turn["answer_markdown"]
                pair = perturb(answer, refs[key][0], tasks[i][key]["metric"])
                if (
                    pair is None
                    or digest([answer, pair[0], turn["data_evidences"]]) != signatures[key]
                ):
                    raise ValueError(f"Answer or perturbation changed for {key}")
                question = tasks[j][key]["q"]
                if rules.intersection(check(answer, question, turn)):
                    blocked.append(key)
                elif rules.intersection(check(pair[0], question, turn)):
                    hit.append(key)
                else:
                    miss.append(key)
            if sorted(blocked + hit + miss) != sorted(tasks[i]):
                raise ValueError("Need one eligible edit per complex question in both arms")
            results.append(
                dict(
                    answers=d.name,
                    questions=target.name,
                    original_trigger=sorted(blocked),
                    detected=sorted(hit),
                    missed=sorted(miss),
                )
            )
    return dict(rules=sorted(rules), rows=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("rewritten", type=Path)
    args = parser.parse_args()
    save(args.original / "question_sensitivity.json", compare(args.original, args.rewritten))
