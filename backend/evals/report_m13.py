"""Recompute the M13 report without GPU, database or cloud credentials."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict
from math import ceil
from statistics import mean, median

from evals.creatorops_datasets import AGENT_E2E_CASES
from evals.m13_runtime import OUT, RESULTS, Row, digest


def read(name: str) -> list[Row]:
    return [json.loads(s) for s in (OUT / f"{name}.jsonl").read_text(encoding="utf8").splitlines()]


def check_manifest(group: str, inputs: list[Row]) -> Row:
    info = json.loads((OUT / f"{group}_meta.json").read_text(encoding="utf8"))
    if digest(inputs) != info["cases"]:
        raise ValueError(f"{group} labels changed")
    return info


def p95(values: list[float]) -> float:
    return sorted(values)[ceil(len(values) * 0.95) - 1]


def retrieval(rows: list[Row]) -> Row:
    yes = [r for r in rows if r["gold"]]
    no = [r for r in rows if not r["gold"]]
    durations = [r["ms"] for r in rows]
    return dict(
        n=len(rows),
        answerable=len(yes),
        unanswerable=len(no),
        hit1=sum(r["hit1"] for r in yes),
        mrr5=round(mean(r["rr"] for r in yes), 4) if yes else None,
        complete=sum(r["complete"] for r in yes),
        accepted=sum(r["accepted"] for r in yes),
        grounded=sum(r["complete"] and r["accepted"] for r in yes),
        false_accept=sum(r["accepted"] for r in no),
        scope_errors=sum(bool(r["wrong"]) for r in rows),
        mean_pairs=round(mean(r["evidence"]["pairs"] for r in rows), 2),
        widened=sum(r["evidence"]["expanded"] for r in rows),
        retried=sum(r["evidence"]["retried"] for r in rows),
        retry_helped=sum(r["evidence"]["retry_helped"] for r in rows),
        retry_confirmed=sum(
            r["evidence"]["retry_helped"] and r["complete"] and r["accepted"] for r in rows
        ),
        p50_ms=round(median(durations), 2),
        p95_ms=p95(durations),
    )


def assistant(rows: list[Row]) -> Row:
    events = [e for r in rows for e in r["timing"]["events"]]
    llms = [e for e in events if e["kind"] == "llm_call"]
    tools = [e for e in events if e["kind"] == "tool_exec"]
    retries = [e for e in events if e["kind"] == "retry_attempt"]
    actual = [r["latency_ms"] for r in rows]
    tokens = [r["usage"]["total_tokens"] for r in rows]
    for r in rows:
        calls = r["timing"]["events"]
        if r["checks"]["submitted"]:
            assert r["timing"]["submitted_ms"] is not None
            assert calls[-1]["name"] == "submit_assistant_answer" and calls[-1]["status"] == "ok"
        assert r["usage"]["total_tokens"] == sum(
            e.get("prompt_tokens", 0) + e.get("output_tokens", 0)
            for e in calls
            if e["kind"] == "llm_call"
        )
    by_tool: Counter[str] = Counter()
    for e in tools:
        by_tool[e["name"]] += e["duration_ms"]
    return dict(
        n=len(rows),
        passed=sum(r["passed"] for r in rows),
        check_passed={k: sum(r["checks"][k] for r in rows) for k in rows[0]["checks"]},
        mean_tokens=round(mean(tokens), 1),
        total_tokens=sum(tokens),
        mean_ms=round(mean(actual), 2),
        p50_ms=round(median(actual), 2),
        p95_ms=p95(actual),
        llm_pct=round(100 * sum(r["llm_ms"] for r in rows) / sum(actual), 2),
        tool_pct=round(100 * sum(r["tool_ms"] for r in rows) / sum(actual), 2),
        tool_ms={k: round(v, 2) for k, v in by_tool.most_common()},
        turns=len(llms),
        calls=len(tools),
        retry_count=len(retries),
        retries=Counter(e["reason"] for e in retries),
        blocks=Counter(b for r in rows for b in r["blocks"]),
        first_event_p50_ms=round(
            median(
                r["timing"]["first_model_event_ms"]
                for r in rows
                if r["timing"]["first_model_event_ms"] is not None
            ),
            2,
        ),
        prompt_tokens=sum(e.get("prompt_tokens", 0) for e in llms),
        cache_read=sum(e.get("cache_read_tokens", 0) for e in llms),
        output_tokens=sum(e.get("output_tokens", 0) for e in llms),
        cost_usd=round(sum(r["usage"]["cost_usd"] for r in rows), 6),
    )


def run() -> None:
    queries = json.loads((OUT / "retrieval_cases.json").read_text(encoding="utf8"))
    cases = json.loads((OUT / "agent_cases.json").read_text(encoding="utf8"))
    replay_cases = [asdict(q) for q in AGENT_E2E_CASES]
    env = check_manifest("retrieval", queries)
    agent_env = check_manifest("agent", cases)
    replay_env = check_manifest("replay", replay_cases)
    assert env["children_sha256"] == agent_env["children_sha256"] == replay_env["children_sha256"]
    results = read("retrieval")
    replay = read("replay")
    agent = read("agent")

    def check_keys(source: list[Row], observed: list[Row], key: str) -> None:
        assert len(source) == len(observed) == len({r[key] for r in observed})
        assert {r[key] for r in observed} == {r[key] for r in source}

    check_keys(cases, agent, "case_id")
    check_keys(replay_cases, replay, "case_id")
    labels = {r["case_id"]: r for r in cases}
    question = {q["id"]: q["query"] for q in queries}
    old = json.loads(
        (RESULTS / "creatorops_m12" / "agent_eval_results.json").read_text(encoding="utf8")
    )["cases"]
    check_keys(replay_cases, old, "case_id")
    compared = {r["case_id"]: r for r in old}
    retrieval_by_arm = {}
    groups = ["single", "compound", "unknown", "boundary"]
    assert len(results) == 2 * len(queries)
    for arm in ("fixed30", "adaptive"):
        rows = [r for r in results if r["arm"] == arm]
        check_keys(queries, rows, "id")
        retrieval_by_arm[arm] = dict(
            all=retrieval(rows),
            **{g: retrieval([r for r in rows if r["group"] == g]) for g in groups},
        )
    skills = {
        skill: assistant([r for r in agent if labels[r["case_id"]]["expected_skill"] == skill])
        for skill in sorted({q["expected_skill"] for q in cases})
    }
    new = assistant(replay)
    expanded = assistant(agent)
    before_tokens = mean(r["total_tokens"] for r in old)
    before_ms = mean(r["latency_ms"] for r in old)
    old_pass = sum(r["passed"] for r in old)
    paired = dict(
        previous_tokens=before_tokens,
        previous_ms=before_ms,
        previous_passed=old_pass,
        token_change_pct=round(100 * (new["mean_tokens"] / before_tokens - 1), 2),
        time_change_pct=round(100 * (new["mean_ms"] / before_ms - 1), 2),
        fewer_tokens=sum(
            r["usage"]["total_tokens"] < compared[r["case_id"]]["total_tokens"] for r in replay
        ),
        faster=sum(r["latency_ms"] < compared[r["case_id"]]["latency_ms"] for r in replay),
    )
    summary = dict(
        retrieval=retrieval_by_arm, replay=new, paired=paired, agent=expanded, skills=skills
    )
    (OUT / "metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8"
    )
    base = retrieval_by_arm["fixed30"]["all"]
    adaptive = retrieval_by_arm["adaptive"]["all"]
    lines = [
        "# CreatorOps M13 评测报告",
        "",
        f"在 {env['device']}、Milvus {env['milvus']}、{', '.join(env['models'])} 与 {agent_env['model']} 上实测。使用同一份模拟平台数据库和 {env['children']} 个检索子块。检索题与 Agent 题在各自运行前固定，原 12 例仅用于历史对照。",
        "",
        "## 平台知识检索",
        "",
        "同一批 300 题交替执行两组配置，关闭缓存，不提供人工类目。两组都使用元数据过滤、双路召回、RRF 和精排。固定组最多精排 30 条。自适应组先精排 8 条，低分或缺项时补齐至多 30 条，仍缺字段时对一个缺口追加一次检索，最多再打分 8 条。",
        "",
        "| 配置 | 首条命中 | 前五完整 | 完整且放行 | 无答案误放 | 平均精排数 | P50 | P95 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in [("固定", base), ("自适应及核验", adaptive)]:
        lines.append(
            f"| {name} | {row['hit1']}/240 | {row['complete']}/240 | {row['grounded']}/240 | {row['false_accept']}/60 | {row['mean_pairs']} | {row['p50_ms']} ms | {row['p95_ms']} ms |"
        )
    lines.extend(
        [
            "",
            f"首条命中要求命中任一标注原文。前五完整要求每个指定来源及其证据片段都出现在父块中。自适应组扩容 {adaptive['widened']} 次，定向重检 {adaptive['retried']} 次，其中 {adaptive['retry_helped']} 次减少规则判定的缺项，{adaptive['retry_confirmed']} 次最终通过原文及放行检查。两组返回内容违反角色、端、版本、状态或日期的题数分别为 {base['scope_errors']} 和 {adaptive['scope_errors']}。",
            "",
            "| 分组 | 固定组 | 自适应组 | 口径 |",
            "|---|---:|---:|---|",
        ]
    )
    for g, title in zip(groups, ["单问", "复合问题", "缺字段", "版本或权限边界"], strict=True):
        b = retrieval_by_arm["fixed30"][g]
        a = retrieval_by_arm["adaptive"][g]
        key, label = (
            ("grounded", "完整且放行") if b["answerable"] else ("false_accept", "无答案误放")
        )
        lines.append(f"| {title} | {b[key]}/{b['n']} | {a[key]}/{a['n']} | {label} |")
    lines.extend(
        [
            "",
            "## Agent 对照与扩集",
            "",
            f"原 12 题沿用 M12 严格子串评分，历史通过 {old_pass}/12，本轮通过 {new['passed']}/12。平均累计 Token 从 {before_tokens:,.0f} 变为 {new['mean_tokens']:,.0f}（{paired['token_change_pct']:+.1f}%），其中 {paired['fewer_tokens']} 题减少。平均延迟从 {before_ms / 1000:.2f} 秒变为 {new['mean_ms'] / 1000:.2f} 秒（{paired['time_change_pct']:+.1f}%），其中 {paired['faster']} 题更快。两轮运行期间模型、请求负载和缓存状态可能有波动，多项改动共同作用，不能拆出单项贡献。",
            "",
            f"新增 100 例按 {agent_env['workers']} 个独立会话并发执行，单会话内工具仍按顺序调用。按结构化提交、意图、Skill、指定来源、禁引文档、事实、归因、图表和禁报数值等适用条件联合评分，通过 {expanded['passed']}/100。数字允许规范千分位，语义相近但缺指定事实仍可能失分。",
            "",
            "| 样本 | 通过 | 模型轮数 | 重试 | 平均 Token | 延迟 P50 | 延迟 P95 | 模型用时占比 | 工具用时占比 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for title, row in [("原题复测", new), ("新增合计", expanded), *skills.items()]:
        lines.append(
            f"| {title} | {row['passed']}/{row['n']} | {row['turns']} | {row['retry_count']} | {row['mean_tokens']:,.0f} | {row['p50_ms'] / 1000:.1f} s | {row['p95_ms'] / 1000:.1f} s | {row['llm_pct']}% | {row['tool_pct']}% |"
        )
    lines.extend(
        [
            "",
            "模型用时包含等待和重试，工具用时包含排队。按总耗时加权计算。首个模型事件可能是工具调用，不等于用户看见答案的时间。新增并发组不与历史单会话组直接比较延迟。",
            "",
            f"历史 12 题累计消耗 {new['total_tokens']:,} Token，新增题累计 {expanded['total_tokens']:,} Token。模型调用共记录 {expanded['retry_count']} 次重试。两批已完成请求的 SDK 合计费用估算为 {new['cost_usd'] + expanded['cost_usd']:.4f} 美元，不含其他探测请求。",
            "",
            "### 对实现的取舍",
            "",
            f"原题复测的工具执行占比仅 {new['tool_pct']}%。保留后端顺序调度，复用现有上下文压缩和结果去重，未调整意图路由。后续优先分析反复检索和提交被驳回引起的额外模型轮次。",
            "",
            "首事件延迟以 Stratum 重试层向外转发的时刻计。重试层会缓存输出，本次主评测没有采集供应商首包时间。后续增加的 provider_first_event_ms 记录成功尝试的首个有效事件，包含此前重试的等待，另有一次 DeepSeek 冒烟验证。",
            "",
            "## 误差与复核",
            "",
            "检索题由 60 组事实的多种问法、双问组合及 30 组无答案题构成，Agent 题部分共用问法模板及模拟数据。题目间存在相关性，不能视作 400 个独立真实用户。规则检查只覆盖部分请求字段，不能证明全文正确。两个实验在共享设备上运行，绝对耗时受负载影响。",
            "",
            "### 新增 Agent 未通过记录",
            "",
        ]
    )
    for r in sorted(agent, key=lambda r: r["case_id"]):
        if not r["passed"]:
            lines.append(
                f"- {r['case_id']} · {labels[r['case_id']]['question']}　未通过 {', '.join(k for k, v in r['checks'].items() if not v)}"
            )
            if (
                r["case_id"] == "new_037"
                and "近 30 天有效播放量" in r["answer"]
                and "失效时长无法确认" in r["answer"]
            ):
                lines.append(
                    "  - 复核发现回答已说明邀请时效无法确认，另行说明了无关的近 30 天有效播放口径。评分器在全文匹配天数导致误判，保留原分。"
                )
    if expanded["passed"] == 100:
        lines.append("按固定评分条件全部通过。")
    lines.extend(["", "### 自适应组检索错例", ""])
    for r in sorted(results, key=lambda r: r["id"]):
        if r["arm"] != "adaptive":
            continue
        err = (
            ("误放" if r["accepted"] else "")
            if not r["gold"]
            else ("证据不全" if not r["complete"] else "" if r["accepted"] else "误拒")
        )
        if err:
            lines.append(f"- {r['id']} · {err} · {question[r['id']]}")
    (OUT / "summary_report.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    run()
