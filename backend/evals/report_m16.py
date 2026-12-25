"""Recompute M16 from archived HTTP, answer, evidence and digest-bound review records."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import cast

from creator_ops.platform_kb.types import PlatformCitation
from creator_ops.retrieval import QA_INTENTS, detect_single_evidence_gap, is_recheck_ready
from evals.m13_runtime import RESULTS, Row, digest
from evals.m16_cases import challenge_cases
from evals.report_m14 import validate_inputs, write_json
from evals.report_m15 import extra_score, finish_score, key_of, read_json, review_digest
from evals.run_m14_paired import read_cases
from evals.run_m15 import load_holdout, load_rows

ROOT = RESULTS / "creatorops_m16"
OLD = RESULTS / "creatorops_m15_retry"


def historical_risk() -> Row:
    """Apply only the submission decision to fixed historical candidate sets."""
    folder = RESULTS / "creatorops_m14"
    cases = read_cases()
    rows = validate_inputs(
        cases,
        [json.loads(line) for line in (folder / "paired.jsonl").read_text("utf8").splitlines()],
        read_json(folder / "manifest.json"),
    )
    risk: Row = {"answerable": [], "unknown": [], "skipped": []}
    for q in cases:
        r = rows[q["id"]]
        if r["intent"] not in QA_INTENTS or not r["rounds"]:
            risk["skipped"].append(r["id"])
            continue
        cits = {
            c["ref"]: cast(PlatformCitation, SimpleNamespace(parent_content=c["text"]))
            for step in r["rounds"]
            for c in step["refs"]
        }
        gap = detect_single_evidence_gap(
            question=q["query"],
            retrieved_citations=cits,
            supported_refs=set(cits),
            has_retrieval_traces=bool(r["rounds"]),
            has_domain_outputs=False,
        )
        if is_recheck_ready(len(r["rounds"]), 3) and gap is not None:
            risk["answerable" if q["expected"] else "unknown"].append(
                dict(id=q["id"], query=q["query"], reason=gap.reason)
            )
    return risk


def score_arm(folder: Path, policy: str, cases: list[Row], prepare: bool = False) -> Row:
    meta = read_json(folder / "manifest.json")
    rows = load_rows(folder / "paired.jsonl")
    if (
        digest(read_json(folder / "cases.json")) != digest(cases)
        or digest(read_json(folder / "accounts.json")) != meta["accounts"]
    ):
        raise ValueError("Input mismatch")
    cases = read_json(folder / "cases.json")
    records = validate_inputs(cases, [r for r in rows if r["policy"] == policy], meta)
    audit = load_rows(folder / "http.jsonl")
    if {key_of(r): r["statuses"] for r in audit} != {key_of(r): r["http_statuses"] for r in rows}:
        raise ValueError("Investigate missing HTTP records")
    reviews_path = folder / "reviews.json"
    if prepare:
        if not reviews_path.exists():
            write_json(
                reviews_path,
                {key_of(r): dict(digest=review_digest(r), label="", reason="") for r in rows},
            )
        return {}
    reviews = read_json(reviews_path)
    scores = []
    for q in cases:
        r = records[q["id"]]
        s = extra_score({"patterns": [], **q}, r)
        finish_score(s, r, reviews[key_of(r)])
        s.update(
            abstention=r.get("abstention"),
            http=r["http_statuses"],
            tokens=r["usage"]["total_tokens"],
            llm_calls=r["llm_calls"],
        )
        if s["abstention"] and (r["fallback"] or r["final"] or "无法确认" not in r["answer"]):
            raise ValueError(key_of(r))
        scores.append(s)

    def counts(items: list[Row]) -> Row:
        return dict(
            n=len(items),
            passed=sum(s["supported"] for s in items),
            strict=sum(s["strict"] for s in items),
            structured_abstentions=sum(bool(s["abstention"]) for s in items),
            abstained=sum(s["label"] == "abstained" for s in items),
            fallbacks=sum(s["fallback"] for s in items),
            tokens=sum(s["tokens"] for s in items),
            llm=sum(s["llm_calls"] for s in items),
            blocks=sum(len(s["blocks"]) for s in items),
            failures=[s["id"] for s in items if not s["supported"]],
            http=Counter(c for s in items for c in s["http"]),
        )

    groups = {
        g: counts([s for s in scores if s["group"] == g])
        for g in sorted({s["group"] for s in scores})
    }
    return dict(total=counts(scores), groups=groups, results=scores)


def main(root: Path = ROOT, prepare: bool = False) -> None:
    reg = root / "regression"
    ch = root / "challenge"
    frozen = load_holdout()
    probes = challenge_cases()
    a, b, c = [read_json(f / "manifest.json") for f in (OLD, reg, ch)]
    for field in (
        "model",
        "children_sha256",
        "corpus",
        "rules",
        "profiles",
        "config",
        "models",
        "adaptive",
        "verify_evidence",
    ):
        if not a[field] == b[field] == c[field]:
            raise ValueError(field)
    if a["accounts"] != b["accounts"] or b["policy_source"] != c["policy_source"]:
        raise ValueError("Scope or release mismatch")
    if prepare:
        score_arm(reg, "ABSTAIN", frozen, True)
        score_arm(ch, "ABSTAIN", probes, True)
        return
    data = {}
    for label, folder, policy, cases in [
        ("reg_E5", OLD, "VERIFIED", frozen),
        ("reg_E6", reg, "ABSTAIN", frozen),
        ("new_E5", ch, "VERIFIED", probes),
        ("new_E6", ch, "ABSTAIN", probes),
    ]:
        data[label] = score_arm(folder, policy, cases)
        print(label, data[label]["total"], data[label]["groups"].get("partial"))
    data["historical_risk"] = historical_risk()
    print(data["historical_risk"])
    risk = root / "risk"
    if (risk / "reviews.json").is_file():
        ids = {
            row["id"]
            for group in ("answerable", "unknown")
            for row in data["historical_risk"][group]
        }
        selected = [q for q in read_cases() if q["id"] in ids]
        data["risk_E6"] = score_arm(risk, "ABSTAIN", selected)
        print("risk_E6", data["risk_E6"]["total"])
    write_json(root / "metrics.json", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--prepare-reviews", action="store_true")
    args = parser.parse_args()
    main(args.out, args.prepare_reviews)
