"""Check M17 archives against M16 and score the same questions without inference."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from evals.m13_runtime import RESULTS, Row, digest
from evals.report_m14 import validate_inputs, write_json
from evals.report_m15 import extra_score, read_json
from evals.run_m15 import load_rows

ROOT = RESULTS / "creatorops_m17"
REFERENCE = RESULTS / "creatorops_m16"
SETS = ("regression", "challenge", "risk")


def arm(path: Path, policy: str) -> Row:
    meta = read_json(path / "manifest.json")
    base = read_json(REFERENCE / path.name / "manifest.json")
    for field in (
        "cases",
        "accounts",
        "model",
        "profiles",
        "rules",
        "corpus",
        "children_sha256",
        "models",
        "adaptive",
        "verify_evidence",
        "config",
    ):
        if meta[field] != base[field]:
            raise ValueError(f"{path}: different {field}")
    cases = read_json(path / "cases.json")
    records = [r for r in load_rows(path / "paired.jsonl") if r["policy"] == policy]
    rows = validate_inputs(cases, records, meta)
    audit = {
        r["id"]: r["statuses"] for r in load_rows(path / "http.jsonl") if r["policy"] == policy
    }
    if audit != {k: r["http_statuses"] for k, r in rows.items()}:
        raise ValueError("Missing HTTP audit")
    scores = []
    for q in cases:
        r = rows[q["id"]]
        item = extra_score({"patterns": [], **q}, r)
        for i, plan in enumerate(r["strategy"]):
            if plan["strategy"] == "rewrite":
                if i != 1 or r["rounds"][0]["filters"] != r["rounds"][i]["filters"]:
                    raise ValueError("Out-of-scope rewrite")
                if set(plan["rewrite_refs"]) - {c["ref"] for c in r["rounds"][i]["refs"]}:
                    raise ValueError("Unknown rewritten evidence")
        scores.append(item)
    pos = [s for s in scores if s["positive"]]
    neg = [s for s in scores if not s["positive"]]
    return dict(
        policy_source=meta["policy_source"],
        n=len(scores),
        positives=len(pos),
        negatives=len(neg),
        union=sum(s["union"]["complete"] for s in pos),
        final=sum(s["final"]["complete"] for s in pos),
        missed=[s["id"] for s in pos if not s["final"]["complete"]],
        pattern_misses=[s["id"] for s in pos if s["missing_patterns"]],
        structured_unknown=sum(bool(rows[s["id"]].get("abstention")) for s in neg),
        check_unknown=[s["id"] for s in neg if not rows[s["id"]].get("abstention")],
        fallback=[s["id"] for s in scores if s["fallback"]],
        outside=[s["id"] for s in scores if s["union"]["outside"]],
        rewritten=[s["id"] for s in scores if "rewrite" in s["methods"]],
        rewrite_supported=[
            r["id"] for r in records if any(t.get("rewrite_refs") for t in r["strategy"])
        ],
        http=Counter(code for r in records for code in r["http_statuses"]),
        tokens=sum(r["usage"]["total_tokens"] for r in records),
        estimated_usd=round(sum(r["usage"]["cost_usd"] for r in records), 6),
        answer_digest=digest({k: (r["answer"], r["final"]) for k, r in rows.items()}),
    )


def sol(path: Path, policy_hash: str) -> Row:
    data: Row = {}
    for name in ("r159", "team", "software"):
        x = read_json(path / f"{name}.json")
        a = x["agent"]
        old = read_json(ROOT / "r159" / f"{name}.json")["agent"]
        if (
            x["policy_source"] != policy_hash
            or a["id"] != name
            or a["creator_id"] != old["creator_id"]
            or any(a["direct"][k] != old["direct"][k] for k in ("filters", "query"))
        ):
            raise ValueError("Sol control differs")
        if not x["events"] or any(
            e.get("model") != "gpt-6.1-sol" or e["requested_tier"] != "priority" or e["http"] != 200
            for e in x["events"]
        ):
            raise ValueError("Check model responses")
        refs = {c["ref"]: c for r in a["rounds"] for c in r["refs"]}
        data[name] = dict(
            tiers=Counter(e["tier"] for e in x["events"]),
            final=a["final"],
            rule_cited=any(
                refs[k]["allowed"]
                and refs[k]["doc"] == "guide_multi_device_security"
                and "最多 3 名" in refs[k]["text"]
                for k in a["final"]
            ),
            answer=a["answer"],
            latency_ms=a["latency_ms"],
            fallback=a["fallback"],
        )
    return data


def main() -> None:
    results: Row = {}
    for label, folder, policy in [
        ("E6", REFERENCE, "ABSTAIN"),
        ("E7a", ROOT, "REWRITE"),
        ("E7b", ROOT / "final", "REWRITE"),
        ("E7c", ROOT / "scoped", "REWRITE"),
    ]:
        meta = {key: arm(folder / key, policy) for key in SETS}
        hashes = {s["policy_source"] for s in meta.values()}
        if len(hashes) != 1:
            raise ValueError("Mixed policy releases")
        results[label] = dict(
            sets=meta,
            sol=sol(folder / "sol_e7" if policy == "REWRITE" else ROOT / "r159", hashes.pop()),
        )
        print(
            label,
            [
                (
                    k,
                    s["final"],
                    s["missed"],
                    s["pattern_misses"],
                    s["check_unknown"],
                    s["fallback"],
                    s["outside"],
                )
                for k, s in meta.items()
            ],
        )
    write_json(ROOT / "metrics.json", results)


if __name__ == "__main__":
    main()
