"""Offline report for the original suites and one comparable paired experiment."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from evals.orchestration_ablation import ARMS, canonical, grade, interrupted
from evals.unified import OUT, boundary, fingerprint, live_spec, runtime

NAMES = {
    "bench": "业务任务",
    "boundary": "边界问答",
    "agent": "编排专项",
    "accept": "核心验收",
    "rewrite": "同题改写",
    "controls": "故障与隔离",
}


def turns(r):
    return r.get("run", {}).get("turns", [])


def stats(rows):
    valid = [r for r in rows if not r.get("error") and not interrupted(r)]
    n = len(valid)
    traces = [[t.get("execution_summary") or {} for t in turns(r)] for r in valid]
    return dict(
        attempted=len(rows),
        count=n,
        passed=sum(r["passed"] for r in valid),
        mean_tokens=round(statistics.mean(r["tokens"] for r in valid)) if n else None,
        p50_seconds=round(statistics.median(r["elapsed_ms"] for r in valid) / 1000, 1)
        if n
        else None,
        delegated=sum(any(t.get("specialist_agents_invoked") for t in trace) for trace in traces),
        parallel=sum(any(t.get("parallel_execution_used") for t in trace) for trace in traces),
        plan_updates=sum(sum(t.get("replan_count", 0) for t in trace) for trace in traces),
        fallback=sum(any(t.get("used_fallback") for t in turns(r)) for r in valid),
    )


def primary(rows, manifest):
    mapping = {(x["suite"], x["id"]): x for x in rows}
    if len(mapping) != len(rows):
        raise ValueError("Duplicated source run")
    selected = []
    seen = {}
    dup = {}
    for item in manifest:
        key = item["suite"], item["id"]
        if key[0] in ("controls", "rewrite"):
            continue
        h = item["input_hash"]
        if h in seen:
            dup[key[1]] = seen[h]
        elif key in mapping:
            seen[h] = key[1]
            selected.append(mapping[key])
    return selected, dup


def detail(row, spec, alias=None):
    sc = row.get("score", {})
    errs = sc.get("failed_checks") or sc.get("failed") or []
    if not row["passed"] and not errs:
        errs = ["原专项评分未通过"]
    key = row.get("arm", row["suite"])
    info = []
    source = spec.get("conversation_history") or [dict(q=spec.get("user_query", ""))]
    for i, ref in enumerate(source):
        t = turns(row)[i] if i < len(turns(row)) else {}
        trace = t.get("execution_summary") or {}
        sql = [
            v["metric"] + " " + v["start"] + " 至 " + v["end"] + " = " + str(v["value"])
            for v in ref.get("values", [])
        ]
        info.append(
            dict(
                question=ref["q"],
                answer=t.get("answer_markdown") or t.get("answer_preview") or "",
                mode=t.get("execution_mode"),
                tools=trace.get("tools_called", []),
                sql=sql,
            )
        )
    return dict(
        group=key,
        id=row["id"],
        name=NAMES.get(key, key),
        alias=alias,
        turns=info,
        status="中断"
        if row.get("error") or interrupted(row)
        else "通过"
        if row["passed"]
        else "未通过",
        failed=errs,
        tokens=row.get("tokens", 0),
        seconds=round(row["elapsed_ms"] / 1000, 1),
    )


def create(out, paired):
    original = json.loads((out / "manifest.json").read_text("utf8"))
    paired_meta = json.loads((paired / "paired_manifest.json").read_text("utf8"))
    jobs = original["jobs"]
    rows = runtime.load_rows(out / "runs.jsonl")
    raw = runtime.load_rows(paired / "paired_runs.jsonl")
    records = canonical(raw)
    p = list(records.values())
    base, duplicates = primary(rows, jobs)
    cases = {c["case_id"]: c for c in paired_meta["cases"]}
    if paired_meta["arms"] != ARMS or any(a not in ARMS or i not in cases for a, i in records):
        raise ValueError("Unexpected arm or case in paired results")
    for row in p:
        if not interrupted(row) and grade(cases[row["id"]], row["run"]) != row["score"]:
            raise ValueError(f"Score no longer matches the frozen case: {row['arm']} {row['id']}")
    original_ids = {x["input_hash"] for x in jobs}
    hashes = {fingerprint(c) for c in cases.values()}
    if len(hashes) != len(cases) or original_ids.intersection(hashes):
        raise ValueError("Duplicate input in new cases")
    sources = {(j["suite"], j["id"]): j["definition"] for j in jobs}
    entries = []
    for r in rows:
        suite = r["suite"]
        src = sources[suite, r["id"]]
        if suite in ("agent", "accept"):
            spec = dict(conversation_history=[dict(q=q) for q in src["turns"]])
        else:
            spec = live_spec(suite, src)
        entries.append(detail(r, spec, duplicates.get(r["id"])))
    entries.extend(detail(r, cases[r["id"]]) for r in p)
    boundary_rows = {x["id"]: x for x in rows if x["suite"] in ("boundary", "controls")}
    pairs = boundary.score_minimal_pairs(
        [v for (s, _), v in sources.items() if s in ("boundary", "controls")],
        {k: v["score"] for k, v in boundary_rows.items() if "score" in v},
        {k: v["run"] for k, v in boundary_rows.items() if "run" in v},
    )
    matched = [
        i for i in cases if all((a, i) in records and not interrupted(records[a, i]) for a in ARMS)
    ]
    groups = {k: stats([x for x in rows if x["suite"] == k]) for k in NAMES}
    by_arm = {a: stats([x for x in p if x["arm"] == a]) for a in ARMS}
    strict = {a: stats([records[a, i] for i in matched]) for a in ARMS}
    categories = {
        k: stats([x for x in boundary_rows.values() if x["score"]["category"] == k])
        for k in sorted({v["score"]["category"] for v in boundary_rows.values()})
    }
    failures = Counter(
        f
        for x in rows
        for f in x.get("score", {}).get("failed", x.get("score", {}).get("failed_checks", []))
    )
    original_outcomes = {x["id"]: x["passed"] for x in rows if x["suite"] == "bench"}
    wording = Counter(
        (original_outcomes[x["id"]], x["passed"])
        for x in rows
        if x["suite"] == "rewrite" and x["id"] in original_outcomes
    )
    report = dict(
        base_model=original["model"],
        experiment_model=paired_meta["model"],
        retrieval=original["mode"],
        suites=groups,
        base=stats(base),
        duplicates=duplicates,
        rewrite_pairs=dict(
            both=wording[True, True],
            only_original=wording[True, False],
            only_rewrite=wording[False, True],
            neither=wording[False, False],
        ),
        invalid_attempts=Counter(interrupted(x) for x in raw if interrupted(x)),
        valid_forced_defaults=sum(x.get("forced_defaults", 0) for x in p if not interrupted(x)),
        attempt_tokens=sum(x.get("tokens", 0) for x in raw),
        full_group_by_category={
            cat: stats([x for x in p if x["arm"] == "F" and x["category"] == cat])
            for cat in sorted({x["category"] for x in p})
        },
        by_arm=by_arm,
        matched_ids=matched,
        matched_stats=strict,
        paired_pending=[
            (a, i)
            for a in ARMS
            for i in cases
            if (a, i) not in records or interrupted(records[a, i])
        ],
        boundary_categories=categories,
        contrast_pairs=pairs,
        failed_checks=failures.most_common(20),
        total_base_tokens=sum(x.get("tokens", 0) for x in rows),
        total_experiment_tokens=sum(x["tokens"] for x in p),
        transitions={
            a: {
                b: [i for i in matched if records[a, i]["passed"] and not records[b, i]["passed"]]
                for b in ARMS
                if b != a
            }
            for a in ARMS
        },
    )
    runtime.save(out / "summary.json", report)
    with (out / "scores.jsonl").open("w", encoding="utf8") as fp:
        for row in rows + p:
            is_new = "arm" in row
            model = paired_meta["model"] if is_new else original["model"]
            error = row.get("error") or interrupted(row)
            item = dict(
                id=row["id"],
                suite=row["suite"],
                arm=row.get("arm"),
                model=None if row["suite"] == "controls" else model,
                alias_of=duplicates.get(row["id"]),
                elapsed_ms=row["elapsed_ms"],
                tokens=row.get("tokens"),
                interruption=error,
                passed=None if error else row["passed"],
                score=row.get("score"),
            )
            fp.write(json.dumps(item, ensure_ascii=False) + "\n")
    template = Path(__file__).with_name("unified_report.html").read_text("utf8")
    data = json.dumps(
        dict(report=report, entries=entries, names=NAMES, arms=ARMS), ensure_ascii=False
    ).replace("<", r"\u003c")
    (out / "report.html").write_text(template.replace("/*PAYLOAD*/", data), encoding="utf8")
    print(
        "Original", report["base"], "Paired", len(matched), "Pending", len(report["paired_pending"])
    )
    for a, s in by_arm.items():
        print(a, s)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--paired", type=Path)
    args = parser.parse_args()
    create(args.out, args.paired or args.out / "sol")
