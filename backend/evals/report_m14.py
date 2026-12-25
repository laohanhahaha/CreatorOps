"""Offline scoring of matched, complete CreatorOps runs. No inference during scoring."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import mean

from evals.m13_runtime import Row, digest
from evals.run_m14_paired import ROOT, SOURCE, read_cases

STAGES = ("direct", "first", "union", "final")
LABELS = ("原问直检", "Agent 首次检索", "Agent 多轮并集", "Agent 最终引用")


def match(gold: dict[str, str], refs: list[Row]) -> Row:
    # Repeated citations count once for precision, without changing the rank metric.
    hits = [
        i
        for i, c in enumerate(refs, 1)
        if c["allowed"] and c["doc"] in gold and gold[c["doc"]] in c["text"]
    ]
    found = {refs[i - 1]["doc"] for i in hits}
    return dict(
        hit1=1 in hits,
        rr=1 / hits[0] if hits else 0,
        any_hit=bool(found),
        complete=bool(gold) and set(gold) == found,
        found=sorted(found),
        missing=sorted(set(gold) - found),
        outside=sorted({c["doc"] for c in refs if not c["allowed"]}),
        parents=len({(c["doc"], c["parent"]) for c in refs}),
        matching_parents=len({(refs[i - 1]["doc"], refs[i - 1]["parent"]) for i in hits}),
    )


def score(q: Row, r: Row) -> Row:
    gold = q["expected"]
    direct, rounds = r["direct"], r["rounds"]
    if r["id"] != q["id"] or direct["query"] != q["query"] or direct["filters"] != q["filt"]:
        raise ValueError(f"{q['id']} unmatched baseline")
    if (
        len(rounds) != r["searches"]
        or len(rounds) > 3
        or any(len(s["refs"]) > 5 for s in [direct, *rounds])
    ):
        raise ValueError(f"{q['id']} inconsistent retrieval trace")
    lookup: dict[str, Row] = {}
    for i, step in enumerate(rounds, 1):
        for j, c in enumerate(step["refs"], 1):
            if c["ref"] != f"P{i}-C{j}":
                raise ValueError(f"{q['id']} inconsistent reference numbering")
            lookup[c["ref"]] = c
    if set(r["final"]) - lookup.keys():
        raise ValueError(f"{q['id']} final reference absent from Agent results")
    first: Row = rounds[0] if rounds else {"refs": [], "gate": False}
    final = [lookup[cid] for cid in r["final"]]
    stages = {
        name: match(gold, refs)
        for name, refs in zip(
            STAGES, [direct["refs"], first["refs"], list(lookup.values()), final], strict=True
        )
    }
    for name, s in (("direct", direct), ("first", first)):
        stages[name].update(
            gate=s["gate"], accepted_complete=s["gate"] and stages[name]["complete"]
        )
    stages["union"]["gate"] = any(s["gate"] for s in rounds)
    stages["union"]["accepted_complete"] = match(
        gold, [c for s in rounds if s["gate"] for c in s["refs"]]
    )["complete"]
    # Post-hoc replay only. Replace call 3 if present, preserve calls 1 and 2.
    replay = [*rounds[:2], direct] if len(rounds) == 3 else rounds
    inline = set(re.findall(r"P\d+-C\d+", r["answer"]))
    return dict(
        replay_gate=any(s["gate"] for s in replay),
        replay=match(gold, [c for step in replay for c in step["refs"]])["complete"],
        inline_unsubmitted=sorted(inline - set(r["final"])),
        inline_unknown=sorted(inline - lookup.keys()),
        id=q["id"],
        group=q["group"],
        query=q["query"],
        family=q["family"],
        positive=bool(gold),
        **stages,
        searches=len(rounds),
        internal_retries=sum(bool(s["evidence"].get("retried")) for s in rounds),
        fallback=r["fallback"],
        intent=r["intent"],
        blocks=r["blocks"],
        references=r["final"],
    )


def validate_inputs(cases: list[Row], records: list[Row], meta: Row) -> dict[str, Row]:
    rows = {r["id"]: r for r in records}
    if (
        len(records) != len(rows)
        or set(rows) != {q["id"] for q in cases}
        or len(rows) != len(cases)
    ):
        raise ValueError("Missing, duplicate or unexpected cases")
    mapping = {
        k: dict(creator_id=r["creator_id"], device_override=r["device_override"])
        for k, r in rows.items()
    }
    if digest(cases) != meta["cases"] or digest(mapping) != meta["accounts"]:
        raise ValueError("Question or account mapping digest mismatch")
    return rows


def review_digest(r: Row) -> str:
    return digest({k: r[k] for k in ("id", "answer", "final", "fallback")})


def apply_review(item: Row, r: Row, review: Row) -> None:
    if review["digest"] != review_digest(r):
        raise ValueError(f"{item['id']} stale review")
    label = review["label"]
    valid = (
        {"answered", "incomplete", "incorrect", "abstained"}
        if item["positive"]
        else {"abstained", "unsupported", "off_topic"}
    )
    if label not in ({"fallback"} if r["fallback"] else valid) or not review["reason"].strip():
        raise ValueError(f"{item['id']} invalid review")
    item.update(
        label=label,
        reason=review["reason"],
        supported=(item["final"]["complete"] and label == "answered")
        if item["positive"]
        else label == "abstained",
    )


def positive_stats(items: list[Row]) -> Row:
    aggregates: Row = {}
    for name in STAGES:
        group = [s[name] for s in items]
        stats = {
            k: sum(c[k] for c in group)
            for k in ["complete", "any_hit", "parents", "matching_parents"]
        }
        if name in ("direct", "first"):
            stats.update(
                hit1=sum(c["hit1"] for c in group), mrr5=round(mean(c["rr"] for c in group), 6)
            )
        if name != "final":
            stats.update(accepted_complete=sum(c["accepted_complete"] for c in group))
        aggregates[name] = stats
    changes = {}
    for start, end in [
        ("direct", "first"),
        ("first", "union"),
        ("union", "final"),
        ("direct", "union"),
        ("direct", "final"),
    ]:
        changed = [s for s in items if s[start]["complete"] != s[end]["complete"]]
        changes[f"{start}_to_{end}"] = dict(
            gained=[s["id"] for s in changed if s[end]["complete"]],
            lost=[s["id"] for s in changed if s[start]["complete"]],
        )
    return dict(
        n=len(items),
        stages=aggregates,
        changes=changes,
        replay_complete=sum(s["replay"] for s in items),
        replay_gains=[s["id"] for s in items if s["replay"] and not s["union"]["complete"]],
        replay_losses=[s["id"] for s in items if not s["replay"] and s["union"]["complete"]],
        only_nonpassing=[
            s["id"] for s in items if s["union"]["complete"] and not s["union"]["accepted_complete"]
        ],
        no_search=[s["id"] for s in items if not s["searches"]],
        labels=Counter(s["label"] for s in items),
        supported=sum(s["supported"] for s in items),
    )


def negative_stats(items: list[Row]) -> Row:
    return dict(
        n=len(items),
        labels=Counter(s["label"] for s in items),
        gates={stage: sum(s[stage]["gate"] for s in items) for stage in STAGES[:3]},
        replay_gate=sum(s["replay_gate"] for s in items),
        abstained_after_direct_gate=sum(s["direct"]["gate"] and s["supported"] for s in items),
        abstained_with_sources=sum(bool(s["references"]) and s["supported"] for s in items),
        supported=sum(s["supported"] for s in items),
    )


def summarize(scores: list[Row], rows: dict[str, Row]) -> Row:
    pos = [s for s in scores if s["positive"]]
    neg = [s for s in scores if not s["positive"]]
    groups = {
        group: [s for s in scores if s["group"] == group]
        for group in ("single", "compound", "unknown", "boundary")
    }
    latencies = sorted(r["latency_ms"] / 1000 for r in rows.values())

    def percentile(p: float) -> float:
        return round(latencies[math.ceil(p * len(latencies)) - 1], 2)

    return dict(
        n=len(scores),
        supported=sum(s["supported"] for s in scores),
        positive=positive_stats(pos),
        negative=negative_stats(neg),
        groups={
            name: (positive_stats if items[0]["positive"] else negative_stats)(items)
            for name, items in groups.items()
            if items
        },
        inline_unsubmitted=[s["id"] for s in scores if s["inline_unsubmitted"]],
        inline_unknown=[s["id"] for s in scores if s["inline_unknown"]],
        outside={stage: [s["id"] for s in scores if s[stage]["outside"]] for stage in STAGES},
        missing=Counter(doc for s in pos for doc in s["final"]["missing"]),
        resources=dict(
            searches=Counter(s["searches"] for s in scores),
            search_calls=sum(s["searches"] for s in scores),
            internal_retries=sum(s["internal_retries"] for s in scores),
            llm_calls=sum(r["llm_calls"] for r in rows.values()),
            retries=sum(r["retries"] for r in rows.values()),
            device_overrides=sum(r["device_override"] for r in rows.values()),
            blocked=sum(bool(s["blocks"]) for s in scores),
            round_limits=sum("max_search_rounds" in s["blocks"] for s in scores),
            fallbacks=[s["id"] for s in scores if s["fallback"]],
            p50_s=percentile(0.5),
            p95_s=percentile(0.95),
            tokens=sum(r["usage"]["total_tokens"] for r in rows.values()),
            usd=round(sum(r["usage"]["cost_usd"] for r in rows.values()), 6),
        ),
    )


def frac(n: int, d: int) -> str:
    return f"{n}/{d}（{n / d:.1%}）" if d else "—"


def ids(keys: list[str]) -> str:
    return "、".join(keys) or "无"


def trace_examples(scores: list[Row], rows: dict[str, Row]) -> list[str]:
    by_id = {s["id"]: s for s in scores}
    changes = []
    for key in ("r090", "r191", "r237"):
        s = by_id[key]
        if s["direct"]["complete"] == s["final"]["complete"]:
            continue
        calls = [
            f"{step['filters'].get('category') or '不限类目'}「{step['query']}」"
            for step in rows[key]["rounds"]
        ]
        direction = "直检缺失、最终补齐" if s["final"]["complete"] else "直检齐全、最终缺失"
        changes.append(
            f"- {key} {s['query']} {direction}。Agent 主查询顺序为 {' → '.join(calls) or '未检索知识库'}。"
        )
    return changes


def render(m: Row, scores: list[Row], meta: Row) -> str:
    pos, neg = m["positive"], m["negative"]
    a = pos["stages"]
    d, u, f = a["direct"], a["union"], a["final"]
    n = pos["n"]
    delta = 100 * (f["complete"] - d["complete"]) / n
    movement = pos["changes"]["direct_to_final"]
    resources = m["resources"]
    sg, cg = m["groups"]["single"], m["groups"]["compound"]
    lines = [
        "# CreatorOps M14 同题检索与 Agent 最终答复评测",
        "",
        f"在 {n} 道可答题上，原问直检的前五条中有 **{frac(d['complete'], n)}** 找齐答案证据。Agent 最终引用有 **{frac(f['complete'], n)}** 找齐，变化 **{delta:+.2f} 个百分点**。逐题对照，Agent 补回 {len(movement['gained'])} 题、丢失 {len(movement['lost'])} 题。",
        "",
        f"进一步核对正文，引用完整且回应全部核心问题的有 **{frac(pos['supported'], n)}**。在无答案题中，Agent 明确说明证据不足的有 **{frac(neg['supported'], neg['n'])}**，系统兜底 {neg['labels'].get('fallback', 0)} 题。按本题集的可答与无答案比例合计，**{frac(m['supported'], m['n'])}** 通过。",
        "",
        "## 1. 证据在哪一步丢失",
        "",
        "| 阶段 | 命中任一证据 | 证据齐全 | 单问齐全 | 双问齐全 | 只保留放行轮次后齐全 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, name in zip(STAGES, LABELS, strict=True):
        gate = frac(a[k]["accepted_complete"], n) if k != "final" else "—"
        lines.append(
            f"| {name} | {frac(a[k]['any_hit'], n)} | {frac(a[k]['complete'], n)} | {frac(sg['stages'][k]['complete'], sg['n'])} | {frac(cg['stages'][k]['complete'], cg['n'])} | {gate} |"
        )
    lines.extend(
        [
            "",
            "每条所需证据必须同时满足文档 ID、父块内原文短句和原始账号上下文。双问需要两条指定证据。没有查库也计入分母。原问与 Agent 首次工具调用各取至多 5 条。多轮合计至多 15 条，最终仅检查结构化引用。一次调用可执行多个查询，拆问时首轮可能只处理其中一问。",
            "",
            f"首条任一命中从原问的 {frac(d['hit1'], n)} 到 Agent 首次检索的 {frac(a['first']['hit1'], n)}，MRR@5 分别为 {d['mrr5']:.4f} 和 {a['first']['mrr5']:.4f}。与 M13 自适应组相比，重跑直检的有序父块或门控结果存在差异的有 {m['direct_changes']} 题。",
            "",
            "| 对照 | 新增完整 | 丢失完整 | 净变化 |",
            "|---|---:|---:|---:|",
        ]
    )
    for name, key in [
        ("直检 → 首次检索", "direct_to_first"),
        ("首次检索 → 多轮并集", "first_to_union"),
        ("多轮并集 → 最终引用", "union_to_final"),
        ("直检 → 最终引用", "direct_to_final"),
    ]:
        diff = pos["changes"][key]
        gain, loss = len(diff["gained"]), len(diff["lost"])
        lines.append(f"| {name} | {gain} | {loss} | {gain - loss:+} |")
    lines.extend(
        [
            "",
            f"- 相比直检新增完整的题号为 {ids(movement['gained'])}。",
            f"- 相比直检丢失完整的题号为 {ids(movement['lost'])}。",
            f"- 未调知识检索的可答题为 {ids(pos['no_search'])}。部分所需证据只在门控未放行的轮次中出现的题为 {ids(pos['only_nonpassing'])}。",
            "",
            f"逐题按文档与父块去重后，可答题引用中严格匹配标注短句的比例为 {frac(f['matching_parents'], f['parents'])}。标注只覆盖解题必需的短句。补充说明、相关规则及背景资料即使正确也可能没有标注，不能据此推断其余引用均错误。",
            "",
            "## 2. 无答案题与最终回答",
            "",
            "| 题组 | 原问门控放行 | 首次门控放行 | 任一轮放行 | 明确拒答 | 系统兜底 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for label, g in [
        ("缺少所问字段", m["groups"]["unknown"]),
        ("版本或权限边界", m["groups"]["boundary"]),
        ("合计", neg),
    ]:
        size = g["n"]
        lines.append(
            f"| {label} | {frac(g['gates']['direct'], size)} | {frac(g['gates']['first'], size)} | {frac(g['gates']['union'], size)} | {frac(g['supported'], size)} | {g['labels'].get('fallback', 0)} |"
        )
    lines.extend(
        [
            "",
            f"有 {neg['abstained_with_sources']} 题引用背景材料并说明缺少所问依据。原问放行的 {neg['gates']['direct']} 题中，Agent 最终明确拒答 {neg['abstained_after_direct_gate']} 题。门控判断对应单次查询，不能用它代替整题答复判断。直检没有生成正文，因此只比较检索证据，不推断生成质量的提升幅度。",
            "",
            f"可答题要求逐问回应、关键数字与适用条件相符且引用齐全，单问通过 {frac(sg['supported'], sg['n'])}，双问通过 {frac(cg['supported'], cg['n'])}。无答案题允许引用背景，须说明不能确认所问事实，不能给出无依据的确定结论。服务兜底单列，均不算通过。",
            "",
            "## 3. 未通过的题与原因",
            "",
            "| 题号 | 问题 | 最终证据 | 复核记录 |",
            "|---|---|---|---|",
        ]
    )
    for s in scores:
        if not s["supported"]:
            state = (
                ("完整" if s["final"]["complete"] else "缺少 " + ids(s["final"]["missing"]))
                if s["positive"]
                else "无答案题"
            )
            lines.append(f"| {s['id']} | {s['query']} | {state} | {s['reason']} |")
    lines.extend(
        [
            "",
            "## 4. 检索策略回放",
            "",
            f"从最终引用缺失的来源看，最常见的是 {'、'.join(doc + '（' + str(count) + ' 题）' for doc, count in m['missing'].most_common(3)) or '无'}。",
            "",
            *m["examples"],
            "",
            f"在已用满三轮的 {resources['searches'].get(3, 0)} 题里，保留前两轮，把第三轮的候选替换成原问直检结果。其他题保持原样，包含未检索的题。离线回放前后，可答题的证据完整率分别为 **{frac(u['complete'], n)}** 和 **{frac(pos['replay_complete'], n)}**。新增完整的题号为 {ids(pos['replay_gains'])}，丢失 {len(pos['replay_losses'])} 题。无答案题中至少有一轮放行的题数由 {neg['gates']['union']} 变为 {neg['replay_gate']}。",
            "",
            "这是查看结果后提出的候选替换实验，只重算证据集合。没有重跑生成，不能据此推断实际引用、拒答、延迟或线上效果。后续可以用独立样本做同预算对照，重点复核复合题和无答案题。保持意图路由不变。",
            "",
            "## 5. 范围、引用与成本",
            "",
            f"- 偏离原始角色、端、版本、日期或状态的候选涉及 {len(m['outside']['direct'])} 道直检题和 {len(m['outside']['union'])} 道 Agent 题。最终引用涉及 {ids(m['outside']['final'])}。跨版本对比也会触发这个指标，不能一概视作越权。匹配标注时排除不适用片段。若额外要求所有最终引用均在原始范围内，综合通过 {frac(m['strict_scope'], m['n'])}。",
            f"- 每个结构化引用都已回查对应轮次、文档和父块。正文中另有编号未随结构化引用提交的题为 {ids(m['inline_unsubmitted'])}。共 {len(m['inline_unknown'])} 题在正文中使用了历次搜索里不存在的编号。",
            f"- 共调用检索工具 {resources['search_calls']} 次，内含管线的定向重检 {resources['internal_retries']} 次。触发三轮上限拦截 {resources['round_limits']} 题。Agent 整体耗时 P50 为 {resources['p50_s']} 秒，P95 为 {resources['p95_s']} 秒。",
            f"- 模型调用 {resources['llm_calls']:,} 次，累计 {resources['tokens']:,} Token，SDK 估算 {resources['usd']:.4f} 美元，含缓存读量。以服务商账单为准。",
            "",
            "## 6. 实验条件与局限",
            "",
            f"本次实测使用 {meta['device']}、Milvus {meta['milvus']}、{' 和 '.join(meta['models'])}，执行模型配置为 {meta['model']}。运行 {meta['workers']} 个并发会话，每题独立。复用 Stratum 和现有 Studio 服务，关闭检索缓存。GPU 检索加锁，时延包含排队。",
            "",
            f"使用 M13 的 {meta['children']} 个知识子块及同一批模拟问题。两组共享账号、原始客户端、版本及生效日期。{resources['device_overrides']} 题缺少完全匹配的种子账号，评测时在只读视图中替换同角色账号的设备和版本。模型看不到标注及指定来源，可以自行选择检索条件。",
            "",
            "证据匹配完全由程序计算。正文评分由评测助手用关键词定位答案片段，参照标注复核关键句及疑难样本，未做独立双人盲评，也未校验所有建议、图表及附带数字。可答题复用 60 组事实，问法之间相关。此处只衡量平台知识问答的同题表现，不能外推到真实流量或所有数据分析任务。",
            "",
            "[逐题打分](scores.jsonl) · [正文复核](reviews.json) · [完整轨迹](paired.jsonl) · [指标](metrics.json) · [原题及标注](../creatorops_m13/retrieval_cases.json)",
        ]
    )
    return "\n".join(lines) + "\n"


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def main(out: Path, prepare: bool = False) -> None:
    cases = read_cases()
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf8"))
    previous = json.loads((SOURCE / "retrieval_meta.json").read_text(encoding="utf8"))
    if any(manifest[k] != previous[k] for k in ("cases", "config", "models", "children_sha256")):
        raise ValueError("M13 setup mismatch")
    rows = validate_inputs(
        cases,
        [
            json.loads(line)
            for line in (out / "paired.jsonl").read_text(encoding="utf8").splitlines()
        ],
        manifest,
    )
    scores = [score(q, rows[q["id"]]) for q in cases]
    review_file = out / "reviews.json"
    if prepare:
        if not review_file.exists():
            write_json(
                review_file,
                {
                    k: dict(
                        digest=review_digest(r),
                        label="fallback" if r["fallback"] else "",
                        reason="",
                    )
                    for k, r in sorted(rows.items())
                },
            )
        write_json(out / "retrieval_scores.json", scores)
        return
    reviews = json.loads(review_file.read_text(encoding="utf8"))
    if reviews.keys() != rows.keys():
        raise ValueError("Review set does not match paired run")
    for item in scores:
        key = item["id"]
        apply_review(item, rows[key], reviews[key])
    m = summarize(scores, rows)
    m["examples"] = trace_examples(scores, rows)
    historical = {
        x["id"]: x
        for x in map(
            json.loads, (SOURCE / "retrieval.jsonl").read_text(encoding="utf8").splitlines()
        )
        if x["arm"] == "adaptive"
    }
    m["direct_changes"] = sum(
        historical[k]["parents"] != [c["parent"] for c in r["direct"]["refs"]]
        or historical[k]["accepted"] != r["direct"]["gate"]
        for k, r in rows.items()
    )
    m["strict_scope"] = sum(s["supported"] and not s["final"]["outside"] for s in scores)
    m["inputs"] = {"paired": digest(rows), "reviews": digest(reviews), "manifest": digest(manifest)}
    report = render(m, scores, manifest)
    write_json(out / "metrics.json", m)
    (out / "scores.jsonl").write_text(
        "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in scores), encoding="utf8"
    )
    (out / "summary_report.md").write_text(report, encoding="utf8")
    print(report.splitlines()[2], report.splitlines()[4])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--prepare-reviews", action="store_true")
    opts = parser.parse_args()
    main(opts.out, opts.prepare_reviews)
