"""Build a local, auditable report on the common cases only, retaining failed answers."""

import argparse
import csv
import json
import math
import statistics as st
from collections import Counter
from pathlib import Path

from evals.creatorops_bench import runtime
from evals.orchestration_ablation import canonical, interrupted
from evals.orchestration_v2 import scoring
from evals.orchestration_v2.run import OUT, load

NAMES = dict(
    simple="简单查数",
    specialist="专业分析",
    parallel="跨域并行",
    dependency="前置依赖",
    escalation="升级与重规划",
    recovery="缺失与恢复",
    memory="多轮记忆",
    conflict="信息冲突",
    isolation="权限与边界",
)


def provider_errors(row):
    return sum(
        bool(call.get("error"))
        for turn in row["run"].get("turns", [])
        for call in turn.get("requests", [])
    )


def metrics(rows):
    if not rows:
        return dict(n=0)
    sec = sorted(r["elapsed_ms"] / 1000 for r in rows)
    total = sum(r["tokens"] for r in rows)
    n = len(rows)
    ok = sum(r["passed"] for r in rows)

    def mean(key):
        return round(sum(r["run"]["usage"][key] for r in rows) / n, 1)

    return dict(
        n=n,
        passed=ok,
        pass_pct=round(100 * ok / n, 2),
        tokens=total,
        mean_tokens=round(total / n, 1),
        input=mean("input_tokens"),
        output=mean("output_tokens"),
        cache_read=mean("cache_read_tokens"),
        mean_s=round(st.mean(sec), 2),
        p50_s=round(st.median(sec), 2),
        p95_s=round(sec[math.ceil(0.95 * n) - 1], 2),
        max_s=round(max(sec), 2),
        mean_calls=round(st.mean(r["score"]["routing"]["calls"] for r in rows), 2),
        recovered_errors=sum(bool(provider_errors(r)) for r in rows),
        forced_defaults=sum(r.get("forced_defaults", 0) for r in rows),
        **{
            k: sum(r["score"]["routing"][k] for r in rows)
            for k in ["delegated", "parallel", "replanned", "fallback"]
        },
    )


def report(folder):
    meta = json.loads((folder / "paired_manifest.json").read_text("utf8"))
    specs = {x["case_id"]: x for x in meta["cases"]}
    arms = meta["arms"]
    protocol = meta["protocol"]
    if meta["cases"] != load(protocol["split"]) or protocol["scorer"] != runtime.digest(
        Path(scoring.__file__).read_text("utf8")
    ):
        raise ValueError("Cases or scorer changed. Use the frozen version for replay.")
    raw = runtime.load_rows(folder / "paired_runs.jsonl")
    records = canonical(raw)
    valid = {k: r for k, r in records.items() if not interrupted(r)}
    for (a, cid), r in valid.items():
        if (
            a not in arms
            or r["category"] != specs[cid]["category"]
            or r["score"] != scoring.grade(specs[cid], r["run"])
            or r["passed"] != r["score"]["passed"]
        ):
            raise ValueError(f"Unexpected result {a} {cid}")
    matched = [i for i in specs if all((a, i) in valid for a in arms)]
    clean = [i for i in matched if all(not provider_errors(valid[a, i]) for a in arms)]
    pending = [(a, i) for a in arms for i in specs if (a, i) not in valid]
    summary = dict(
        model=meta["model"],
        retrieval=meta["mode"],
        split=protocol["split"],
        repeat=meta["repeat"],
        planned=len(arms) * len(specs),
        attempts=len(raw),
        completed=len(valid),
        matched=len(matched),
        attempts_tokens=sum(r["tokens"] for r in raw),
        valid_tokens=sum(r["tokens"] for r in valid.values()),
        interruptions=Counter(interrupted(r) for r in raw if interrupted(r)),
        workers=Counter(r["workers"] for r in valid.values()),
        progress={a: metrics([r for (k, _), r in valid.items() if k == a]) for a in arms},
        paired={a: metrics([valid[a, i] for i in matched]) for a in arms},
        paired_no_request_error={a: metrics([valid[a, i] for i in clean]) for a in arms},
        by_category={
            k: {
                a: metrics([valid[a, i] for i in matched if specs[i]["category"] == k])
                for a in arms
            }
            for k in NAMES
        },
        pending=pending,
    )
    if "F" in arms and matched:
        summary["paired_vs_full"] = {}
        for a in arms:
            if a == "F":
                continue
            pairs = [(valid["F", i], valid[a, i]) for i in matched]
            wins = sum(x["passed"] and not y["passed"] for x, y in pairs)
            losses = sum(y["passed"] and not x["passed"] for x, y in pairs)
            summary["paired_vs_full"][a] = dict(
                full_only=wins,
                other_only=losses,
                both=sum(x["passed"] and y["passed"] for x, y in pairs),
                full_faster=sum(x["elapsed_ms"] < y["elapsed_ms"] for x, y in pairs),
                full_lower_tokens=sum(x["tokens"] < y["tokens"] for x, y in pairs),
            )
    rows = []
    details = {}
    for i, spec in specs.items():
        turns = spec["conversation_history"]
        details[i] = dict(
            category=spec["category"],
            questions=[t["q"] for t in turns],
            reference=[
                dict(values=t["values"], docs=t["docs"], video=t["video"], patterns=t["patterns"])
                for t in turns
            ],
            runs={},
        )
        for a in arms:
            r = valid.get((a, i))
            if r is None:
                continue
            route = r["score"]["routing"]
            data = dict(
                id=i,
                arm=a,
                category=r["category"],
                passed=r["passed"],
                seconds=round(r["elapsed_ms"] / 1000, 2),
                tokens=r["tokens"],
                failed=" / ".join(r["score"]["failed"]),
                calls=route["calls"],
                delegated=route["delegated"],
                parallel=route["parallel"],
                replanned=route["replanned"],
                fallback=route["fallback"],
                workers=r["workers"],
                request_errors=provider_errors(r),
                input_tokens=r["run"]["usage"]["input_tokens"],
                output_tokens=r["run"]["usage"]["output_tokens"],
                cache_read=r["run"]["usage"]["cache_read_tokens"],
            )
            rows.append(data)
            details[i]["runs"][a] = dict(
                **data,
                modes=route["modes"],
                answers=[t.get("answer_markdown", "") for t in r["run"]["turns"]],
                tools=[
                    (t.get("execution_summary") or {}).get("tools_called", [])
                    for t in r["run"]["turns"]
                ],
            )
    runtime.save(folder / "summary.json", summary)
    if rows:
        with (folder / "cases.csv").open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    page = Path(__file__).with_name("report.html").read_text("utf8")
    payload = json.dumps(
        dict(stats=summary, arms=arms, labels=NAMES, details=details), ensure_ascii=False
    ).replace("<", r"\u003c")
    (folder / "report.html").write_text(page.replace("/*DATA*/", payload), encoding="utf8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "directory", nargs="?", type=Path, default=OUT / "dev" / "ABCDEFGH" / "repeat_01"
    )
    data = report(parser.parse_args().directory)
    print(
        data["completed"],
        "/",
        data["planned"],
        "matched",
        data["matched"],
        "tokens",
        data["attempts_tokens"],
    )
    for arm, metrics_dict in data["paired"].items():
        print(arm, metrics_dict)
