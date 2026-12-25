"""Replay frozen Agent decisions and compare with the independent E4 retrieval run."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from creator_ops.state import VALID_AGENT_ACTIONS
from evals.run_agent_holdout_v2 import DEST, E4, MODEL, Row
from evals.run_holdout_v2 import OUT, SHA, dataset, score


def classify(q: Row, r: Row) -> Row:
    gold = set(q["gold"])
    parents = set(r.get("parents", []))
    valid = not r["error"] and not r.get("fallback")
    if valid and r["action"] not in VALID_AGENT_ACTIONS:
        raise ValueError("Unknown action")
    reply = valid and r["action"] == "reply_with_citation"
    complete = reply and bool(gold) and gold <= parents
    return dict(
        valid=valid,
        reply=reply,
        nonreply=valid and not reply,
        hit=reply and bool(gold & parents),
        complete=complete,
        exact=complete and parents == gold,
        extra=reply and bool(parents - gold),
        mixed=reply and bool(q["scope"]) and any(v != q["scope"] for v in r["videos"]),
        missing=" ".join(sorted(gold - parents)),
        additional=" ".join(sorted(parents - gold)),
    )


def read_rows(path: Path, expected: set[str], mode: str | None = None) -> dict[str, Row]:
    rows = {}
    with path.open(encoding="utf8") as f:
        for line in f:
            r = json.loads(line)
            if mode and r["mode"] != mode:
                continue
            if r["id"] in rows:
                raise ValueError("Duplicate row " + r["id"])
            rows[r["id"]] = r
    if set(rows) != expected:
        raise ValueError("Incomplete or unrecognized question set")
    return rows


def report(out: Path) -> Row:
    meta = json.loads((out / "meta.json").read_text("utf8"))
    base = json.loads((OUT / "meta.json").read_text("utf8"))
    if (
        meta["sha256"] != SHA
        or base["sha256"] != SHA
        or meta["model"] != MODEL
        or meta["config"] != asdict(E4)
        or base["specs"][4]["config"] != meta["config"]
        or meta["models"] != base["models"]
    ):
        raise ValueError("Configuration mismatch")
    cases = dataset()[2]
    ids = {q["id"] for q in cases}
    agent = read_rows(out / "rows.jsonl", ids)
    baseline = read_rows(OUT / "rows.jsonl", ids, "E4")
    details = []
    for q in cases:
        k = q["id"]
        r, b = agent[k], baseline[k]
        if b["queries"][0] != q["question"] or (
            not r["error"]
            and (
                len(r["refs"]) != len(r["parents"])
                or r["searches"] > 2
                or r["searches"] != len(r["traces"])
                or r["calls"] != len(r["stops"])
                or not r["calls"]
            )
        ):
            raise ValueError("Invalid run " + k)
        e4 = score(q, b)
        details.append(
            dict(
                id=k,
                question=q["question"],
                scope=q["scope"],
                gold=" ".join(q["gold"]),
                multi=len(q["gold"]) > 1,
                errata=q["errata"],
                e4_accept=e4["accepted"],
                e4_complete=e4["complete"],
                e4_pass_all=e4["complete"] and e4["accepted"],
                action=r.get("action"),
                error=r["error"],
                fallback=r.get("fallback"),
                **classify(q, r),
                cited=" ".join(r.get("parents", [])),
                calls=r["calls"],
                searches=r.get("searches"),
                tokens=r.get("usage", {}).get("total_tokens"),
                ms=r["ms"],
                draft=r.get("draft", ""),
            )
        )
    yes = [d for d in details if d["gold"]]
    no = [d for d in details if not d["gold"]]
    multi = [d for d in yes if d["multi"]]
    scoped = [d for d in yes if d["scope"]]
    valid = [d for d in details if d["valid"]]
    replies = [d for d in yes if d["reply"]]
    tracked = [d for d in details if d["tokens"] is not None]
    durations = sorted(d["ms"] for d in details)
    stats: Row = dict(
        n=len(details),
        valid=len(valid),
        errors=sum(bool(d["error"]) for d in details),
        fallbacks=sum(bool(d["fallback"]) for d in details),
        actions=Counter(d["action"] for d in valid),
        calls=sum(d["calls"] for d in details),
        provider_stops=Counter(s for r in agent.values() for s in r.get("stops", [])),
        hook_blocks=Counter(h for r in agent.values() for h in r.get("hook_rules", [])),
        tool_errors=Counter(
            t["tool"] for r in agent.values() for t in r.get("tools", []) if t["is_error"]
        ),
        skills=Counter(s for r in agent.values() for s in r.get("skills", [])),
        search_rounds=Counter(r["searches"] for r in agent.values() if "searches" in r),
        avg_searches=mean(d["searches"] for d in tracked) if tracked else None,
        total_tokens=sum(d["tokens"] for d in tracked),
        usage_rows=len(tracked),
        mean_ms=mean(durations),
        p95_ms=durations[math.ceil(0.95 * len(durations)) - 1],
        gained=[d["id"] for d in yes if d["complete"] and not d["e4_pass_all"]],
        lost=[d["id"] for d in yes if not d["complete"] and d["e4_pass_all"]],
        corrected=[d["id"] for d in no if d["e4_accept"] and d["nonreply"]],
        newly_replied=[d["id"] for d in no if not d["e4_accept"] and d["reply"]],
    )
    lines = [
        "# CreatorOps · DeepSeek Flash 独立复验",
        "",
        f"{meta['utc']} · {meta['model']} · {meta['device']} · Milvus {meta['milvus']}",
        "",
        "16 期新编模拟教程，另加 10 期旧资料作干扰。沿用冻结的 192 条评论和 E4 配置，关闭检索缓存。Agent 使用原始评论与可选视频 ID，可改写查询，最多检索两轮、运行八轮。关闭深度思考，草稿、缺口均不写入业务库。",
        "",
        "## 分流与引用",
        "",
        "E4 按原始评论检索，统计前五条和证据门控。Agent 统计最终提交的动作与引用。两列对应不同处理阶段，不能据此分离模型、改写、重检与提示词各自的贡献。",
        "",
        "| 样本与判据 | E4 检索 | Flash 草稿 |",
        "|---|---:|---:|",
    ]

    def rate(group: list[Row], field: str) -> str:
        n = len(group)
        count = sum(d[field] for d in group)
        stats.setdefault("rates", {}).setdefault(field, {})[str(n)] = count
        return f"{count}/{n} ({count / n:.1%})" if n else "—"

    for label, group, bfield, afield in [
        ("可答题放行 / 直接答复", yes, "e4_accept", "reply"),
        ("可答题放行且找全 / 答复且引全", yes, "e4_pass_all", "complete"),
        ("复合题放行且找全 / 答复且引全", multi, "e4_pass_all", "complete"),
        ("无答案题放行 / 直接答复", no, "e4_accept", "reply"),
    ]:
        lines.append(f"| {label} | {rate(group, bfield)} | {rate(group, afield)} |")

    lines += [
        "",
        f"可答题中，明确转为其他动作 {rate(yes, 'nonreply')}，引用至少一个必要父块 {rate(yes, 'hit')}，引用集合与标注完全相等 {rate(yes, 'exact')}。可答题直接答复中，有额外引用 {rate(replies, 'extra')}，额外引用可能提供有用补充。限定视频的可答题中引用其他期 {rate(scoped, 'mixed')}。",
        "",
        f"无答案题中明确未直接答复 {rate(no, 'nonreply')}。直接答复按 reply_with_citation 动作计，包括内容谨慎、实际只解释证据不足的草稿。未直接答复包括澄清与缺口登记。调用失败与兜底不计为有效动作，仍保留在总分母中。",
        "",
        f"按题对照，E4 未放行或未找全、Agent 引全 {len(stats['gained'])} 题，反方向 {len(stats['lost'])} 题。E4 放行的无答案题中 {len(stats['corrected'])} 题被 Agent 转为其他动作，另有 {len(stats['newly_replied'])} 道原本拦截的题得到直接答复。",
        "",
        "标注只指定必要父块。引用去重后包含全部必要父块即算引全。该指标无法证明草稿逐句正确，样本也不能代表真实用户分布。",
        "",
        "## 运行记录",
        "",
        f"共 {len(details)} 题，{len(valid)} 题有效，终态异常 {stats['errors']} 题，兜底 {stats['fallbacks']} 题。共调用模型 {stats['calls']} 次，Hook 拦截 {sum(stats['hook_blocks'].values())} 次。",
        "",
        f"并发上限 {meta['concurrency']}，单题平均 {stats['mean_ms'] / 1000:.2f} 秒，P95 {stats['p95_ms'] / 1000:.2f} 秒。计时含检索及生成，排除并发槽等待与建库。",
    ]
    if tracked:
        lines += [
            "",
            f"有用量记录的 {len(tracked)} 题平均检索 {stats['avg_searches']:.2f} 轮，平均 {stats['total_tokens'] / len(tracked):,.0f} tokens，含服务端缓存读取。",
        ]
    lines += ["", "## 待复核题目", "", "| 编号 | 评论 | 动作 | 原因 |", "|---|---|---|---|"]
    for d in details:
        issue = ""
        if not d["valid"]:
            issue = "异常或兜底"
        elif d["gold"] and not d["reply"]:
            issue = "可答未直接回复"
        elif not d["gold"] and d["reply"]:
            issue = "无答案却提交回复"
        elif d["reply"] and not d["complete"]:
            issue = "缺少 " + d["missing"]
        if issue:
            lines.append(f"| {d['id']} | {d['question']} | {d['action']} | {issue} |")
    lines += [
        "",
        "[逐题草稿与标注](detail.csv) · [用量与配对统计](summary.json) · [原始记录](rows.jsonl) · [检索基线](../holdout_v2/report.md)",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    (out / "summary.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf8"
    )
    with (out / "detail.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(details[0]))
        w.writeheader()
        w.writerows(details)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEST)
    report(parser.parse_args().out)
