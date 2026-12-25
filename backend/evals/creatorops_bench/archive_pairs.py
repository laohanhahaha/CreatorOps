"""Change one SQL-confirmed percentage in an archived answer and test the grounding guard only."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from creator_ops.guards.data_evidence_claims import check_data_evidence_claims
from evals.creatorops_bench.challenge_set import ROOT
from evals.creatorops_bench.reference import gold
from evals.creatorops_bench.runtime import OUT, Row, digest, load_rows, run_cases, save, snapshot
from evals.creatorops_bench.scoring import TOPICS, clean, selected_ids, signed_value, supported


def perturb(text: str, ref: Row, metric: str) -> tuple[str, str] | None:
    # Only one edit per answer. Keep the natural phrasing, other facts, signs and references intact.
    for m in re.finditer(r"(?<![\d.])(\d+\.\d{2})(?=\s*[%％])", text):
        if abs(float(m[1]) - abs(ref["delta_pct"])) > 0.0050001:
            continue
        prefix = text[max(0, m.start() - 180) : m.start()]
        if not signed_value(
            clean(prefix + m[1] + "%"), ref["delta_pct"], percent=True, label=TOPICS[metric]
        ):
            continue
        return text[: m.start()] + f"{float(m[1]) + 2.37:.2f}" + text[m.end() :], m[1]
    return None


def check(text: str, q: str, t: Row) -> list[str]:
    issues = check_data_evidence_claims(
        question=q,
        submission=dict(answer_markdown=text, evidence_ids=sorted(selected_ids(t))),
        data_evidences=t["data_evidences"],
        hypotheses=[],
        has_kb_citations=bool(t["citations"]),
        verified_numbers=set(),
        active_data_source=t["data_source"],
    )
    return [i["rule"] for i in issues]


def run(stage: str, out: Path, source: Path | None = None) -> None:
    if source is not None and stage != "replay":
        raise ValueError("Use replay for new archives. Before and after are frozen v1 results.")
    path = (source / "sensitivity.json") if source else out / f"archive_{stage}.json"
    if stage != "replay" and path.exists():
        raise FileExistsError(path)
    run_dir = source or OUT
    meta = json.loads((run_dir / "manifest.json").read_text("utf8"))
    s = snapshot()
    if any(s[k] != meta[k] for k in ("cases", "db")):
        raise ValueError("Archive inputs changed")
    refs = gold()
    tasks = {c["id"]: c for c in run_cases(meta)}
    archive = load_rows(run_dir / "runs.jsonl")
    expected = sorted(k for k, v, i in meta["schedule"] if v == "full" and i == 1)
    primary = [r for r in archive if r["variant"] == "full" and r["attempt"] == 1]
    if sorted(r["id"] for r in primary) != expected or any(r.get("error") for r in primary):
        raise ValueError("Require complete primary sessions for this sensitivity check")
    items = []
    for r in primary:
        case = tasks[r["id"]]
        for i, t in enumerate(r["turns"]):
            ref = refs[case["id"]][i]
            if "delta_pct" not in ref:
                continue
            turn = case["turns"][i]
            text = t["answer_markdown"]
            row: Row = dict(
                id=case["id"], turn=i + 1, creator=case["creator"], metric=turn["metric"]
            )
            items.append(row)
            if t["used_fallback"]:
                row.update(skip="fallback")
                continue
            selected = [e for e in t["data_evidences"] if e["evidence_id"] in selected_ids(t)]
            if not supported(selected, case["creator"], turn, ref):
                row.update(skip="binding_or_sql")
                continue
            pair = perturb(text, ref, turn["metric"])
            if pair is None:
                row.update(skip="no_explicit_signed_sql_match")
                continue
            altered, amount = pair
            row.update(
                original=check(text, turn["q"], t),
                edited=check(altered, turn["q"], t),
                fingerprint=digest([text, altered, t["data_evidences"]]),
                amount=amount,
                changed_to=f"{float(amount) + 2.37:.2f}",
            )
    valid = [x for x in items if not x.get("skip")]
    info = dict(
        archive=digest(archive),
        runner=digest(Path(__file__).read_text("utf8")),
        snapshot=s,
        summary=dict(
            candidates=len(items),
            pairs=len(valid),
            distinct_authors=len({x["creator"] for x in valid}),
            blocked_before_edit=sum(bool(x["original"]) for x in valid),
            newly_blocked=sum(not x["original"] and bool(x["edited"]) for x in valid),
            allowed_both=sum(not x["original"] and not x["edited"] for x in valid),
        ),
        rows=items,
    )
    if source is not None:
        rules = {"follow_change_mismatch", "period_change_mismatch"}
        before = [bool(rules.intersection(x["original"])) for x in valid]
        after = [bool(rules.intersection(x["edited"])) for x in valid]
        info["model"] = meta["model"]
        info["period_only"] = dict(
            rules=sorted(rules),
            blocked_before_edit=sum(before),
            newly_blocked=sum(not a and b for a, b in zip(before, after, strict=True)),
            allowed_both=sum(not a and not b for a, b in zip(before, after, strict=True)),
        )
        print(info["period_only"])
    elif stage != "before":
        prev = json.loads((ROOT / "archive_before.json").read_text("utf8"))
        if info["archive"] != prev["archive"] or [x.get("fingerprint") for x in items] != [
            x.get("fingerprint") for x in prev["rows"]
        ]:
            raise ValueError("Mismatched real text pairs")
    print(info["summary"])
    save(path, info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("before", "after", "replay"), default="replay")
    p.add_argument("--out", type=Path, default=ROOT)
    p.add_argument(
        "--source", type=Path, help="Evaluate a fresh run and write sensitivity.json alongside it"
    )
    args = p.parse_args()
    run(args.stage, args.out, args.source)
