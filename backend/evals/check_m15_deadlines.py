"""Offline only. Apply the current time guard to fixed responses, never change their scores."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import cast

from creator_ops.platform_kb.types import PlatformCitation
from creator_ops.retrieval import deadline_error, time_condition, violation
from evals.m13_runtime import Row, digest
from evals.m15_cases import OUT
from evals.report_m14 import review_digest, write_json
from evals.report_m15 import key_of, read_json, validate
from evals.run_m15 import load_holdout, load_rows, policy_source


def check(out: Path) -> Row:
    cases = load_holdout()
    rows = load_rows(out / "paired.jsonl")
    meta = read_json(out / "manifest.json")
    arms = validate(cases, rows, meta)
    reviews = read_json(out / "reviews.json")
    results = []
    for q in cases:
        if q["group"] != "condition":
            continue
        for policy, group in arms.items():
            r = group[q["id"]]
            review = reviews[key_of(r)]
            if review_digest(r) != review["digest"]:
                raise ValueError("Review no longer matches stored response")
            # The guard only consumes parent text. Reconstruct it from submitted IDs,
            # never inject reference passages or missing evidence.
            refs = [
                cast(PlatformCitation, SimpleNamespace(parent_content=c["text"]))
                for step in r["rounds"]
                for c in step["refs"]
                if c["ref"] in r["final"]
            ]
            premise = time_condition(q["query"], refs)
            if premise is None or r["fallback"]:
                continue
            reason = deadline_error(q["query"], r["answer"], refs) or violation(
                premise, r["answer"], q["query"]
            )
            results.append(
                dict(
                    id=q["id"],
                    policy=policy,
                    digest=review["digest"],
                    review=review["label"],
                    block=bool(reason),
                    reason=reason,
                    tool_hint=premise.explain(),
                )
            )
    return dict(
        coverage=len(results),
        counts=Counter(f"{r['review']}_{'blocked' if r['block'] else 'allowed'}" for r in results),
        results=results,
        policy_source=policy_source(),
        original_source=meta["policy_source"],
        paired=digest(rows),
        reviews=digest(reviews),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    result = check(args.out)
    write_json(args.out / "deadline_check.json", result)
    print(result["coverage"], result["counts"])
