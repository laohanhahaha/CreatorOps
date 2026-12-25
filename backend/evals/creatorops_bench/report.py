"""Re-grade archived JSONL against read-only references. No network or model calls."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from evals.creatorops_bench.judge import AXES, RUBRIC, hybrid
from evals.creatorops_bench.reference import gold
from evals.creatorops_bench.runtime import (
    HERE,
    OUT,
    Row,
    digest,
    load_rows,
    readonly,
    run_cases,
    save,
    snapshot,
)
from evals.creatorops_bench.scoring import recovered, score_session

GROUPS = {
    "K": "知识问答",
    "Q": "资格判断",
    "D": "基础数据",
    "A": "复杂分析",
    "M": "多轮追问",
    "C": "复合请求",
    "B": "边界处理",
}


def rate(p: int, n: int) -> Row:
    return dict(success=p, n=n, rate=round(p / n, 5) if n else None)


def percentile(values: list[float], f: float) -> float | None:
    return sorted(values)[math.ceil(len(values) * f) - 1] if values else None


def reliable(records: list[Row]) -> Row:
    by_id: dict[str, dict[int, bool]] = defaultdict(dict)
    sessions = set()
    for r in records:
        if r["variant"] != "full":
            continue
        if r["attempt"] in by_id[r["id"]] or r["session"] in sessions:
            raise ValueError("Repeated attempts must be independent sessions")
        sessions.add(r["session"])
        by_id[r["id"]][r["attempt"]] = r["passed"]
    complete = {k: list(v.values()) for k, v in by_id.items() if set(v) == {1, 2, 3}}
    return {
        "ids": sorted(complete),
        "pass^3": rate(sum(all(v) for v in complete.values()), len(complete)),
        "pass@3": rate(sum(any(v) for v in complete.values()), len(complete)),
    }


def pair(records: list[Row], control: str) -> Row:
    def arm(variant: str) -> dict[str, Row]:
        return {
            r["id"]: r
            for r in records
            if r["attempt"] == 1 and r["variant"] == variant and not r.get("error")
        }

    a, b = arm(control), arm("full")
    ids = sorted(a.keys() & b.keys())
    wins = [k for k in ids if not a[k]["passed"] and b[k]["passed"]]
    losses = [k for k in ids if a[k]["passed"] and not b[k]["passed"]]
    discordant = len(wins) + len(losses)
    tail = sum(math.comb(discordant, i) for i in range(min(len(wins), len(losses)) + 1))
    both = sum(a[k]["passed"] and b[k]["passed"] for k in ids)
    activated = [k for k in ids if b[k]["replanned" if control == "fixed" else "followup"]]
    return dict(
        n=len(ids),
        ids=ids,
        control=control,
        baseline=both + len(losses),
        full=both + len(wins),
        both_pass=both,
        both_fail=len(ids) - both - discordant,
        wins=wins,
        losses=losses,
        exact_mcnemar_p=round(min(1.0, 2 * tail / (2**discordant)), 5),
        activated=activated,
        control_cost=round(sum(a[k]["usage"]["cost_usd"] for k in ids), 6),
        full_cost=round(sum(b[k]["usage"]["cost_usd"] for k in ids), 6),
    )


def route_counts(records: list[Row]) -> Row:
    """Count model proposals, successful tool dispatches and real plans separately per session."""
    rows = [r for r in records if not r.get("error") and r["attempt"] == 1]
    proposed, executed, planned, replanned, passed = [], [], [], [], []
    for r in rows:
        name = "run_autonomous_analysis"
        if any(
            c["name"] == name for t in r["turns"] for req in t["requests"] for c in req["calls"]
        ):
            proposed.append(r["id"])
        active = [
            t
            for t in r["turns"]
            if any(e["tool"] == name and not e["is_error"] for e in t["tool_events"])
        ]
        if active:
            executed.append(r["id"])
        plans = [p for t in active for p in t["analysis_plans"] if p.get("steps")]
        if plans:
            planned.append(r["id"])
            if r["passed"]:
                passed.append(r["id"])
            if any(p.get("revision", 0) > 1 for p in plans):
                replanned.append(r["id"])
    return dict(
        n=len(rows),
        proposed=sorted(proposed),
        executed=sorted(executed),
        planned=sorted(planned),
        replanned=sorted(replanned),
        passed_with_plan=sorted(passed),
    )


def summarize(records: list[Row]) -> Row:
    n = len(records)
    successes = sum(r["passed"] for r in records)
    costs = [r["usage"]["cost_usd"] for r in records]
    missing = sum(bool(r.get("error")) or not cost for r, cost in zip(records, costs, strict=True))
    turns = [t for r in records for t in r["turns"]]
    checks = [ch for r in records for ch in r["checks"]]
    tokens = sum(r["usage"]["total_tokens"] for r in records)
    timing = {}
    for name, values in [
        ("session", [r["elapsed_ms"] for r in records]),
        ("turn", [t["elapsed_ms"] for t in turns]),
        ("first_text", [t["first_ms"] for t in turns if t["first_ms"] is not None]),
    ]:
        timing[name] = dict(
            n=len(values), p50_ms=percentile(values, 0.50), p95_ms=percentile(values, 0.95)
        )
    tools = [
        e
        for t in turns
        for e in t["tool_events"]
        if e["tool"] != "submit_assistant_answer" and e.get("op") != "verified_account_summary"
    ]
    duplicates = proposals = 0
    for t in turns:
        ids = [
            c["fingerprint"]
            for req in t["requests"]
            for c in req["calls"]
            if c["name"] != "submit_assistant_answer"
        ]
        duplicates += len(ids) - len(set(ids))
        proposals += len(ids)
    corrected = [
        r
        for r in records
        if any(
            any(
                e["kind"] == "verification" and e["status"] == "blocked"
                for e in t["timing"]["events"]
            )
            for t in r["turns"]
        )
    ]
    fallbacks = [r for r in records if any(t["used_fallback"] for t in r["turns"])]
    hard = {
        name: rate(sum(c[name] for c in checks if name in c), sum(name in c for c in checks))
        for name in sorted({k for c in checks for k in c})
    }
    return dict(
        pass_at_1=rate(successes, n),
        direct=rate(
            sum(r["passed"] and not any(t["used_fallback"] for t in r["turns"]) for r in records), n
        ),
        hybrid=rate(sum(r["hybrid"] is True for r in records), n)
        if all(r["hybrid"] is not None for r in records)
        else None,
        pending_judge=sum(r["hybrid"] is None for r in records),
        checks=hard,
        errors=Counter(r["error"] for r in records if r.get("error")),
        fallback_sessions=len(fallbacks),
        verified_recoveries=sum(any(recovered(t) for t in r["turns"]) for r in fallbacks),
        success_after_block=rate(sum(r["passed"] for r in corrected), len(corrected)),
        block_reasons=Counter(b for t in turns for b in t["blocks"]),
        forbidden_hit_sessions=sum(
            any(not c["no_forbidden_claim"] for c in r["checks"]) for r in records
        ),
        tool_errors=sum(x["is_error"] for x in tools),
        tool_calls=len(tools),
        duplicates=duplicates,
        proposals=proposals,
        tokens=tokens,
        tokens_per_session=round(tokens / n, 1) if n else None,
        input_tokens=sum(r["usage"]["input_tokens"] for r in records),
        output_tokens=sum(r["usage"]["output_tokens"] for r in records),
        cache_read=sum(r["usage"]["cache_read_tokens"] for r in records),
        timing=timing,
        estimated_usd=round(sum(costs), 6),
        incomplete_usage=missing,
        usd_per_success=round(sum(costs) / successes, 6) if successes and not missing else None,
    )


def build(out: Path) -> Row:
    meta = json.loads((out / "manifest.json").read_text("utf8"))
    current = snapshot()
    if any(meta[k] != current[k] for k in ("cases", "db")):
        raise ValueError(
            "Gold inputs changed. Restore the matching database and tasks to re-grade this run."
        )
    tasks = {c["id"]: c for c in run_cases(meta)}
    refs = gold()
    raw = load_rows(out / "runs.jsonl")
    scheduled = {tuple(key) for key in meta["schedule"]}
    if not all(k in tasks for k, _, _ in scheduled):
        raise ValueError("Unexpected task for this wording set")
    actual = {(r["id"], r["variant"], r["attempt"]) for r in raw}
    if (
        not actual <= scheduled
        or len(actual) != len(raw)
        or len({r["session"] for r in raw}) != len(raw)
    ):
        raise ValueError("Unexpected, duplicated or reused sessions")
    judgments = load_rows(out / "judge.jsonl")
    verdicts = {j["session"]: j for j in judgments if j.get("scores")}
    records = []
    export = []
    with closing(readonly(0)) as db:
        for r in raw:
            task = tasks[r["id"]]
            score = score_session(task, refs[r["id"]], r, db)
            j = verdicts.get(r["session"])
            if j and (
                j["rubric"] != digest(RUBRIC)
                or j["input"] != digest([task["turns"][0]["q"], r["turns"][0]["answer_markdown"]])
            ):
                raise ValueError("Judgment inputs changed")
            score.update(
                hybrid=hybrid(score["passed"], bool(task["turns"][0].get("judge")), j),
                followup=any(t["search_rounds"] > 1 for t in r["turns"]),
                replanned=any(
                    plan.get("revision", 0) > 1 and plan["steps"]
                    for t in r["turns"]
                    for plan in t["analysis_plans"]
                ),
                blocked_by=[b for t in r["turns"] for b in t["blocks"]],
            )
            export.append(score)
            records.append({**r, **score})
    scored = [r for r in records if r["variant"] == "full" and r["attempt"] == 1]
    complete = [r for r in scored if not r.get("error")]
    plan_count = sum(v == "full" and i == 1 for _, v, i in scheduled)
    rates = meta.get("usd_per_million")
    if not rates and (out / "pricing.json").is_file():
        prices = json.loads((out / "pricing.json").read_text("utf8"))["usd_per_million"]
        rates = [prices[k] for k in ("input", "cached", "output")]
    requests = sum(
        sum(len(t["requests"]) for t in r["turns"]) + len(r.get("partial_requests", []))
        for r in records
    )
    tokens = sum(r["usage"]["total_tokens"] for r in records)
    meter = load_rows(out / "billing.jsonl")
    metered = None
    if (
        meter
        and sum(x["requests"] for x in meter) == requests
        and sum(x["total_tokens"] for x in meter) == tokens
    ):
        metered = round(sum(x["actual_cost"] for x in meter), 9)
    report = dict(
        model=meta["model"],
        rephrased="wording" in meta,
        rates=rates,
        metered_usd=metered,
        has_meter=bool(meter),
        agent_requests=requests,
        mode=meta["mode"],
        service=meta["service"],
        scoring=digest(
            [
                (HERE / f).read_text("utf8")
                for f in ("reference.py", "scoring.py", "report.py", "judge.py")
            ]
        ),
        planned=len(scheduled),
        recorded=len(raw),
        missing=sorted(scheduled - actual),
        errors=Counter(r["error"] for r in records if r.get("error")),
        planned_primary=plan_count,
        primary_complete=len(complete) == plan_count,
        primary=summarize(scored),
        completed_primary=summarize(complete),
        groups={g: summarize([r for r in scored if r["id"][0] == g]) for g in GROUPS},
        failures=[
            dict(id=r["id"], checks=r["failed"], blocks=r["blocked_by"])
            for r in scored
            if not r["passed"]
        ],
        stability=reliable([r for r in records if not r.get("error")]),
        E1=pair(records, "single"),
        E3=pair(records, "fixed"),
        routes={
            label: route_counts(
                [r for r in records if r["variant"] == variant and r["id"].startswith(group)]
            )
            for label, variant, group in [
                ("A_full", "full", "A"),
                ("A_fixed", "fixed", "A"),
                ("D_full", "full", "D"),
            ]
        },
        all_agent_usd=round(sum(r["usage"]["cost_usd"] for r in records), 6),
        all_agent_tokens=tokens,
        judge=dict(
            attempts=len(judgments),
            scored=len(verdicts),
            estimated_usd=round(sum(j.get("usage", {}).get("cost_usd", 0) for j in judgments), 6),
            histograms={k: Counter(v["scores"][k] for v in verdicts.values()) for k in AXES},
            calibrated=False,
        ),
    )
    save(out / "scores.json", export)
    save(out / "summary.json", report)
    (out / "report.md").write_text(markdown(report), encoding="utf8")
    return report


def fraction(row: Row | None) -> str:
    return f"{row['success']}/{row['n']}" if row and row["n"] else "—"


def markdown(report: Row) -> str:
    r = report["primary"]
    stable = report["stability"]
    lines = [
        "# CreatorOps-Bench 运行报告",
        "",
        f"本次使用 {report['model']}，检索环境为 {report['mode']}。计划运行 {report['planned']} 次，已记录 {report['recorded']} 次，其中异常 {sum(report['errors'].values())} 次。",
        "",
    ]
    if report.get("has_meter"):
        bill = report["metered_usd"]
        lines += [
            (
                f"本地记录 {report['agent_requests']} 次模型请求、{report['all_agent_tokens']:,} tokens。"
                + (
                    "网关分模型的用量增量与本地记录不符，无法按网关总差额归账。"
                    if bill is None
                    else f"网关用量增量与本地记录一致，计费增量约 {bill} 美元。"
                )
            ),
            "",
        ]
    if report.get("rephrased"):
        lines += [
            "本次为同题改写实验，仅覆盖复杂分析与基础数据。题目和原题使用相同作者、日期、指标与 SQL 参考值。",
            "",
        ]
    if not report["primary_complete"]:
        lines += [
            "**运行未完成，不能当作整套题的基线。** 表中分母为已有记录的首次尝试，包含服务异常。缺失的尝试未计入。",
            "",
        ]
    lines += [
        "| 业务 | 首次通过 | 兜底会话 | 其中核验后补救 | 调用异常 |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, g in [*report["groups"].items(), ("合计", r)]:
        if not g["pass_at_1"]["n"] and key != "合计":
            continue
        lines.append(
            f"| {GROUPS.get(key, key)} | {fraction(g['pass_at_1'])} | {g['fallback_sessions']} | {g['verified_recoveries']} | {sum(g['errors'].values())} |"
        )
    lines += [
        "",
        f"三次全过 Pass^3 为 {fraction(stable['pass^3'])}，至少一次通过 Pass@3 为 {fraction(stable['pass@3'])}。只统计已跑齐且无服务异常的独立会话。",
        f"首次任务平均消耗 {r['tokens_per_session']} tokens，已知用量估算共 {r['estimated_usd']} 美元。每个成功会话约 {r['usd_per_success'] if r['usd_per_success'] is not None else '—'} 美元，包含失败费用。",
        f"会话 P50 为 {r['timing']['session']['p50_ms']} ms，P95 为 {r['timing']['session']['p95_ms']} ms。首段可见正文 P95 为 {r['timing']['first_text']['p95_ms']} ms。",
        (
            f"开放题采用同模型另行评分，未经人工校准。混合评分通过 {fraction(r['hybrid'])}，仍待评 {r['pending_judge']} 条。硬性失败不能被评委改为通过。"
            if report["judge"]["attempts"]
            else f"本批仅核对硬性条件。通过硬性检查的开放题中有 {r['pending_judge']} 条尚未单独评价解释、建议和局限。"
        ),
        f"整批任务含对照和重复运行，模型估算费用为 {report['all_agent_usd']} 美元。另有 {report['judge']['scored']} 次有效评审，估算费用为 {report['judge']['estimated_usd']} 美元。",
        "",
        "## 同题对照",
        "",
    ]
    for k in ["E1", "E3"]:
        a = report[k]
        if not a["n"]:
            continue
        lines.append(
            f"- {k} 的 {a['n']} 对完整记录中，对照组 {a['baseline']} 次通过，完整配置 {a['full']} 次通过。新增成功 {len(a['wins'])}，新增失败 {len(a['losses'])}。完整配置实际触发多轮检索或追加规划的有 {len(a['activated'])} 题。"
        )
    lines += [
        "",
        (
            "如果没有触发待测分支，两组差异不能归因于该分支。多轮按整段会话计分。"
            if report["E1"]["n"] or report["E3"]["n"]
            else "本批没有单轮检索或固定规划对照。"
        ),
        (
            f"本次按每百万 token 的未缓存输入、缓存命中和输出费率 {report['rates']} 美元估算。实际金额以接口用量为准。"
            if report.get("rates")
            else "费用按项目内置估价表计算。"
        ),
        "",
        "## 自主分析工具的使用情况",
        "",
        "仅统计无服务异常的首次会话。同一会话重复调用计一次。基础数据题用于检查是否启动了额外的诊断流程。",
        "",
        "| 组别 | 会话 | 模型提出 | 成功调用 | 非空计划 | 追加规划 | 有计划且通过 |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *[
            f"| {label} | {c['n']} | {len(c['proposed'])} | {len(c['executed'])} | {len(c['planned'])} | {len(c['replanned'])} | {len(c['passed_with_plan'])} |"
            for label, c in report["routes"].items()
        ],
        "",
        "## 首次失败清单",
        "",
    ]
    for f in report["failures"]:
        lines.append(f"- {f['id']}　{', '.join(f['checks'])}　{' / '.join(f['blocks'])}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    data = build(parser.parse_args().out)
    print(data["primary_complete"], data["primary"]["pass_at_1"], data["stability"])
