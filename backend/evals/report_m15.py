"""Score a complete M15 paired run. Every reviewed answer is tied to its actual response."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from evals.m13_runtime import Row, digest
from evals.m15_cases import OUT
from evals.report_m14 import (
    apply_review,
    frac,
    ids,
    positive_stats,
    review_digest,
    score,
    summarize,
    validate_inputs,
    write_json,
)
from evals.run_m14_paired import SearchPolicy
from evals.run_m15 import FROZEN, M15_POLICIES, load_holdout, load_rows

LABELS = ["E0 原流程", "E1 末轮原问", "E2 首轮融合", "E3 子问覆盖", "E4 重复控制", "E5 条件核验"]


def read_json(p: Path) -> Any:
    return json.loads(p.read_text("utf8"))


def validate(cases: list[Row], rows: list[Row], manifest: Row) -> dict[str, dict[str, Row]]:
    policies = [p.name for p in M15_POLICIES]
    if manifest["policies"] != policies or {r["policy"] for r in rows} != set(policies):
        raise ValueError("Expected six policy arms")
    groups = {
        key: validate_inputs(cases, [r for r in rows if r["policy"] == key], manifest)
        for key in policies
    }
    for q in cases:
        # Ignore timings and insignificant score variation, compare gate and ordered parents.
        direct = [group[q["id"]]["direct"] for group in groups.values()]
        if (
            len(
                {
                    (
                        d["gate"],
                        tuple((c["doc"], c["parent"], c["text"], c["allowed"]) for c in d["refs"]),
                    )
                    for d in direct
                }
            )
            > 1
        ):
            raise ValueError(f"{q['id']} direct baseline changed across arms")
    return groups


def missing_patterns(q: Row, answer: str) -> list[str]:
    text = re.sub(r"[\s*_\x60]", "", answer)
    text = re.sub(r"(?<=\d)[,，](?=\d{3}(?!\d))", "", text)
    return [pattern for pattern in q["patterns"] if not re.search(pattern, text, re.I)]


def extra_score(q: Row, r: Row) -> Row:
    s = score(q, r)
    if len(r["strategy"]) != s["searches"]:
        raise ValueError("Missing policy trace")
    seen: set[tuple[str, str]] = set()
    repeated = 0
    for idx, step in enumerate(r["rounds"]):
        found = {(c["doc"], c["parent"]) for c in step["refs"]}
        new = len(found - seen)
        if r["strategy"][idx]["new_parents"] != new:
            raise ValueError("Parent count differs from trace")
        repeated += int(idx > 0 and not new)
        seen.update(found)
    s.update(
        policy=r["policy"],
        missing_patterns=missing_patterns(q, r["answer"]),
        additional=max(0, s["searches"] - 1),
        no_new=repeated,
        reused=r["reused"],
        stopped=r["stopped"],
        queries=sum(len(step["executed"]) for step in r["rounds"]),
        pairs=sum(step["evidence"].get("pairs", 0) for step in r["rounds"]),
        methods=[t["strategy"] for t in r["strategy"]],
    )
    return s


def finish_score(s: Row, r: Row, review: Row) -> None:
    apply_review(s, r, review)
    s["strict"] = bool(s["supported"] and not s["inline_unsubmitted"] and not s["final"]["outside"])


def aggregate(scores: list[Row], rows: dict[str, Row]) -> Row:
    m = summarize(scores, rows)
    m["groups"]["condition"] = positive_stats([s for s in scores if s["group"] == "condition"])
    m["strict"] = sum(s["strict"] for s in scores)
    m["failures"] = [s["id"] for s in scores if not s["supported"]]
    m["strict_failures"] = [s["id"] for s in scores if not s["strict"]]
    m["pattern_pass"] = sum(
        s["positive"] and not s["missing_patterns"] and not s["fallback"] for s in scores
    )
    m["resources"].update(
        {
            k: sum(s[k] for s in scores)
            for k in ("additional", "no_new", "reused", "stopped", "queries", "pairs")
        }
    )
    m["resources"]["hook_events"] = Counter(b for s in scores for b in s["blocks"])
    m["resources"]["methods"] = Counter(method for s in scores for method in s["methods"])
    m["resources"]["retried_cases"] = sum(bool(r["retries"]) for r in rows.values())
    m["resources"]["retried_fallbacks"] = sum(
        bool(r["retries"]) and r["fallback"] for r in rows.values()
    )
    return m


def changes(base: list[Row], other: list[Row]) -> Row:
    diffs = {}
    for metric in ["first", "union", "final", "supported", "strict"]:

        def passed(s: Row, field: str = metric) -> bool:
            return s[field]["complete"] if field in ("first", "union", "final") else s[field]

        a = {s["id"] for s in base if passed(s)}
        b = {s["id"] for s in other if passed(s)}
        diffs[metric] = dict(gains=sorted(b - a), losses=sorted(a - b), net=len(b) - len(a))
    return diffs


def key_of(r: Row) -> str:
    return f"{r['policy']}/{r['id']}"


def main(out: Path, prepare: bool = False) -> None:
    meta = read_json(out / "manifest.json")
    cases = load_holdout()
    if (
        digest(read_json(out / "cases.json")) != FROZEN
        or digest(read_json(out / "accounts.json")) != meta["accounts"]
    ):
        raise ValueError("Question or account manifest mismatch")
    rows = load_rows(out / "paired.jsonl")
    arms = validate(cases, rows, meta)
    items = {p: [extra_score(q, group[q["id"]]) for q in cases] for p, group in arms.items()}
    review_file = out / "reviews.json"
    if prepare:
        if not review_file.exists():
            write_json(
                review_file,
                {
                    key_of(r): dict(
                        digest=review_digest(r),
                        label="fallback" if r["fallback"] else "",
                        reason="",
                    )
                    for r in sorted(rows, key=key_of)
                },
            )
        write_json(out / "retrieval_scores.json", items)
        return
    reviews = read_json(review_file)
    if reviews.keys() != {key_of(r) for r in rows}:
        raise ValueError("Incomplete answer reviews")
    metrics: Row = {
        "inputs": dict(paired=digest(rows), reviews=digest(reviews), manifest=digest(meta)),
        "arms": {},
    }
    for policy, group in arms.items():
        scores = items[policy]
        for s in scores:
            finish_score(s, group[s["id"]], reviews[key_of(s)])
        metrics["arms"][policy] = aggregate(scores, group)
        metrics["arms"][policy]["vs_legacy"] = changes(items[SearchPolicy.LEGACY.name], scores)
    write_json(out / "metrics.json", metrics)
    (out / "scores.jsonl").write_text(
        "".join(
            json.dumps(s, ensure_ascii=False) + "\n" for group in items.values() for s in group
        ),
        encoding="utf8",
    )
    write_report(out, meta, metrics["arms"], items)
    for policy, m in metrics["arms"].items():
        print(
            policy,
            m["positive"]["stages"]["first"]["complete"],
            m["positive"]["stages"]["final"]["complete"],
            m["supported"],
            m["strict"],
        )


def write_report(out: Path, meta: Row, arms: dict[str, Row], items: dict[str, list[Row]]) -> None:
    total = next(iter(arms.values()))
    n = total["positive"]["n"]
    neg = total["negative"]["n"]
    direct = total["positive"]["stages"]["direct"]
    verified = arms[SearchPolicy.VERIFIED.name]
    base_cost = total["resources"]
    new_cost = verified["resources"]
    comparison = verified["vs_legacy"]
    data = list(zip(LABELS, arms.values(), strict=True))
    schedule = (
        "优先复跑 E5 上次失败的三题及其余题，接着执行 E0、E1，最后交错执行 E2 至 E4。组内按固定种子打乱，批次间的服务波动可能影响延迟。本次使用已复核过的原题，属于回归测试。"
        if meta.get("priority")
        else "六组随机交错执行。"
    )
    lines = [
        "# M15 · Studio Agent 检索、引用与回答对照",
        "",
        f"**E0 → E5**　首次检索找齐证据的可答题从 {total['positive']['stages']['first']['complete']} 增至 {verified['positive']['stages']['first']['complete']}。最终引用齐全净变化 {comparison['final']['net']:+} 题。正文与引用同时通过 {total['positive']['supported']}/{n} → {verified['positive']['supported']}/{n}，明确拒答 {total['negative']['supported']}/{neg} → {verified['negative']['supported']}/{neg}。综合通过 {total['supported']}/{total['n']} → {verified['supported']}/{verified['n']}，新增 {len(comparison['supported']['gains'])} 题，丢失 {len(comparison['supported']['losses'])} 题。",
        "",
        f"与 E0 相比，E5 的检索轮数变化 {new_cost['search_calls'] / base_cost['search_calls'] - 1:+.1%}，精排对数变化 {new_cost['pairs'] / base_cost['pairs'] - 1:+.1%}，模型调用变化 {new_cost['llm_calls'] / base_cost['llm_calls'] - 1:+.1%}，总 Token 变化 {new_cost['tokens'] / base_cost['tokens'] - 1:+.1%}。一次融合查询可能触发更多候选精排。",
        "",
        f"同一批 {n + neg} 道模拟题在六种配置下各运行一次，共 {len(arms) * (n + neg)} 个 Agent 会话。原问直检 Top 5 找齐证据 {frac(direct['complete'], n)}，每道题六次直检的有序父块与门控结果相同。下表以题为单位。",
        "",
        "## 1. 可答题的证据流转",
        "",
        "| 配置 | 首次命中任一 | 首次齐全 | 多轮齐全 | 最终引用齐全 | 正文和引用通过 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, m in data:
        pos = m["positive"]
        s = pos["stages"]
        lines.append(
            f"| {label} | {s['first']['any_hit']}/{n} | {frac(s['first']['complete'], n)} | {s['union']['complete']}/{n} | {frac(s['final']['complete'], n)} | {frac(pos['supported'], n)} |"
        )
    lines += [
        "",
        "每轮最多 5 个候选，最多 3 轮。需命中标注文档、父块原文短句以及账号、端、版本和日期范围。双问需要两个标注片段。多轮齐全只检查候选并集。最终引用仅检查结构化提交。未检索或兜底均保留在分母中。",
        "",
        "| 配置 | 单问首次 / 最终 / 通过（24） | 双问首次 / 最终 / 通过（16） | 边界首次 / 最终 / 通过（8） | 关键词通过（48） |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, m in data:
        parts = []
        for g in ("single", "compound", "condition"):
            group = m["groups"][g]
            s = group["stages"]
            parts.append(
                f"{s['first']['complete']} / {s['final']['complete']} / {group['supported']}"
            )
        lines.append(f"| {label} | {' | '.join(parts)} | {m['pattern_pass']} |")
    lines += [
        "",
        "## 2. 无答案题与整题表现",
        "",
        "| 配置 | 任一轮门控放行 | 明确拒答 | 无依据作答或偏题 | 无答案兜底 | 综合通过 | 严格通过 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, m in data:
        t = m["negative"]
        fb = t["labels"].get("fallback", 0)
        lines.append(
            f"| {label} | {t['gates']['union']}/{neg} | {t['supported']}/{neg} | {neg - t['supported'] - fb} | {fb} | {frac(m['supported'], m['n'])} | {frac(m['strict'], m['n'])} |"
        )
    lines += [
        "",
        "可答题须正文正确回应所有核心问题、结构化引用齐全。无答案题须说明所问内容无法确认，允许引用背景，系统兜底不算通过。严格口径另要求最终引用均适用，正文中出现的编号均已随结构化引用提交。单轮门控放行只代表该次查询找到相关依据。",
        "",
        "| 相较 E0 | 综合新增 | 综合丢失 | 首次齐全净增 | 最终齐全净增 | 超范围候选 / 最终 | 正文编号未提交 / 不存在 |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for label, m in data[1:]:
        delta = m["vs_legacy"]
        t = delta["supported"]
        lines.append(
            f"| {label} | {ids(t['gains'])} | {ids(t['losses'])} | {delta['first']['net']:+} | {delta['final']['net']:+} | {len(m['outside']['union'])} / {len(m['outside']['final'])} | {len(m['inline_unsubmitted'])} / {len(m['inline_unknown'])} |"
        )
    lines += [
        "",
        f"E0 超范围候选涉及 {len(total['outside']['union'])} 题，最终引用涉及 {len(total['outside']['final'])} 题。正文编号未提交 {len(total['inline_unsubmitted'])} 题，其中从未检索到 {len(total['inline_unknown'])} 题。超范围含端、版本、角色、生效日、状态任一不匹配。",
        "",
        "## 3. 检索工作量与端到端代价",
        "",
        "| 配置 | 检索轮数 | 无新增的后续轮 | 复用 / 无增益跳过 | 实际查询数 | 精排对数 | 模型调用 | 有拦截的题 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, m in data:
        t = m["resources"]
        lines.append(
            f"| {label} | {t['search_calls']} | {frac(t['no_new'], t['additional'])} | {t['reused']} / {t['stopped']} | {t['queries']} | {t['pairs']} | {t['llm_calls']} | {t['blocked']} |"
        )
    lines += [
        "",
        "| 配置 | P50 秒 | P95 秒 | 总 Token | SDK 估算美元 | 发生重试的题 / 重试次数 | 全组兜底题号 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for label, m in data:
        t = m["resources"]
        lines.append(
            f"| {label} | {t['p50_s']:.2f} | {t['p95_s']:.2f} | {t['tokens']:,} | {t['usd']:.4f} | {t['retried_cases']} / {t['retries']} | {ids(t['fallbacks'])} |"
        )
    lines += [
        "",
        f"合计 {sum(m['resources']['llm_calls'] for m in arms.values()):,} 次模型调用、{sum(m['resources']['tokens'] for m in arms.values()):,} Token、SDK 估算 {sum(m['resources']['usd'] for m in arms.values()):.4f} 美元，实际费用以服务商账单为准。检索轮数按实际进入管线的次数统计。无新增指第二轮及之后没有返回新文档父块，含空结果。实际查询数含融合子查询和管线内部重检，按查询文本计。计时、Token 和检索工作量不含单独的原问对照。",
        "",
        "## 4. 配置与局限",
        "",
        f"- 共 {sum(len(m['resources']['fallbacks']) for m in arms.values())} 个会话触发系统兜底，其中 {sum(m['resources']['retried_fallbacks'] for m in arms.values())} 个同时记录到模型重试。未剔除这些会话，无法仅凭记录确定因果。各组重试次数不同，时延和成本仅供参考。",
        "- E0 保留原有 Agent、Skills 与后端检索栈。E1 收紧未明确指定的设备与时间覆盖，若用到末轮则放开业务类目按原问检索。",
        "- E2 首轮用原问精排，改写作为附加查询参与现有 RRF。E3 增加子问拆分、覆盖提示与定向补查。子问提示只表示可能匹配。",
        "- E4 增加停止提示、同条件复用和无新增时的末轮跳过。E5 增加题设值、时间条件及引用编号核验。配置逐组累加，未改意图路由。",
        f"- 使用 {meta['device']}、Milvus {meta['milvus']}、{' 和 '.join(meta['models'])}，模型配置 {meta['model']}。使用 {meta['workers']} 个并发会话，随机种子 {meta['order_seed']}。{schedule}GPU 检索加锁。关闭检索缓存，时延含等待，未控制模型服务端缓存。",
        f"- 题集在策略实现前冻结，原问与 M14 无完全重复，共用 {meta['children']} 个知识子块和同一批模拟账号。问题级留出，模拟业务时间为 2026 年 12 月 18 日。未向模型提供标签。单次采样，题目间共享事实，每道题占综合分 1.67 个百分点。不能外推真实线上流量或泛化到作品诊断。",
        "- 证据按文档、原文与适用范围程序判定。正文由评测助手借助固定表达式定位关键句并复核，单独保存与回复摘要绑定的判定，未做独立双人盲评。正文须回答核心事实，针对同一操作给出互相矛盾的判断、放宽严格门槛或声称无依据的精确时间缺口均算错。未核验每条延伸建议。关键词命中仍可能忽略否定和矛盾。",
        "",
        "[错例与引用异常](errors.md) · [指标](metrics.json) · [逐题评分](scores.jsonl) · [正文复核](reviews.json) · [完整轨迹](paired.jsonl) · [题集](cases.json) · [运行清单](manifest.json)",
    ]
    if (out / "http.jsonl").is_file():
        events = load_audit(out / "http.jsonl")
        lines[2:2] = [
            f"[HTTP 记录](http.jsonl) 共 {events.total()} 次响应，按状态码统计为 {dict(events)}。",
            "",
        ]
    if (out / "analysis.md").is_file():
        lines[2:2] = [
            "[结果解读与局限](analysis.md)"
            + (
                " · [旧题本地回放](m14_replay/summary_report.md)"
                if (out / "m14_replay/summary_report.md").is_file()
                else ""
            ),
            "",
        ]
    (out / "summary_report.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    errors = [
        "# M15 未通过或引用异常的会话",
        "",
        "| 配置 | 题号 | 问题 | 缺失文档 | 正文复核 | 引用异常 |",
        "|---|---|---|---|---|---|",
    ]
    for label, group in zip(LABELS, items.values(), strict=True):
        for s in group:
            if not s["strict"] or s["union"]["outside"]:
                issues = []
                if s["inline_unsubmitted"]:
                    issues.append("未提交 " + ids(s["inline_unsubmitted"]))
                if s["union"]["outside"]:
                    issues.append("候选超范围 " + ids(s["union"]["outside"]))
                if s["final"]["outside"]:
                    issues.append("最终超范围 " + ids(s["final"]["outside"]))
                errors.append(
                    f"| {label} | {s['id']} | {s['query']} | {ids(s['final']['missing'])} | {s['reason']} | {'，'.join(issues) or '无'} |"
                )
    (out / "errors.md").write_text("\n".join(errors) + "\n", encoding="utf8")


def load_audit(path: Path) -> Counter[int]:
    return Counter(
        code
        for line in path.read_text("utf8").splitlines()
        for code in json.loads(line)["statuses"]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--prepare-reviews", action="store_true")
    args = parser.parse_args()
    main(args.out, args.prepare_reviews)
