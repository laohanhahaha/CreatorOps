"""Replay M6 v2 scores without model calls and export a review table."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from evals.run_holdout_v2 import OUT, SHA, SPECS, dataset, score


def report(out: Path) -> None:
    meta = json.loads((out / "meta.json").read_text(encoding="utf8"))
    if meta["sha256"] != SHA or meta["specs"] != [asdict(s) for s in SPECS]:
        raise ValueError("Mismatched configuration")
    _, _, cases = dataset()
    qmap = {q["id"]: q for q in cases}
    results: dict[str, dict[str, Any]] = {s.name[:2]: {} for s in SPECS}
    with (out / "rows.jsonl").open(encoding="utf8") as log:
        for line in log:
            r = json.loads(line)
            mode = r["mode"]
            key = r["id"]
            q = qmap[key]
            cfg = SPECS[int(mode[1])].config
            if (
                key in results[mode]
                or r["queries"][0] != q["question"]
                or r["channels"] != [cfg.enable_dense, cfg.enable_sparse, cfg.enable_rerank]
            ):
                raise ValueError(f"Invalid row {key} {mode}")
            results[mode][key] = {**r, **score(q, r)}
    if any(set(rows) != set(qmap) for rows in results.values()):
        raise ValueError("Incomplete run")
    yes = [q["id"] for q in cases if q["gold"]]
    no = [q["id"] for q in cases if not q["gold"]]
    scoped = [k for k in yes if qmap[k]["scope"]]
    multi = [k for k in yes if len(qmap[k]["gold"]) > 1]
    errata = [k for k in yes if qmap[k]["errata"]]
    lines = [
        "# CreatorOps · 独立检索复验 v2",
        "",
        f"{meta['utc']} · {meta['device']} · Milvus {meta['milvus']} · PyTorch {meta['torch']}",
        "",
        "本次按视频留出 16 期，使用 8 对相似的虚构教程，每期 9 道可答题和 3 道无答案题。旧 10 期仅作为检索干扰项。",
        f"共 {meta['videos']} 期，{meta['documents']} 篇资料，{meta['parents']} 个父块、{meta['children']} 个子块。模型为 {' 和 '.join(meta['models'])}。",
        "",
        "## 六组对照",
        "",
        "| 组别 | 首位命中 | Hit@1 | MRR@5 | 找全@5 | 可答误拦 | 无答案误放 | 找全且放行 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    summaries = {}
    for mode, byid in results.items():
        hits = sum(byid[k]["hit1"] for k in yes)
        rr = sum(byid[k]["rr5"] for k in yes) / len(yes)
        complete = sum(byid[k]["complete"] for k in yes)
        denied = sum(not byid[k]["accepted"] for k in yes)
        false = sum(byid[k]["accepted"] for k in no)
        passed = sum(byid[k]["accepted"] and byid[k]["complete"] for k in yes)
        summaries[mode] = dict(
            hit1=hits / len(yes),
            mrr5=rr,
            complete=complete,
            false_reject=denied,
            false_accept=false,
            complete_accepted=passed,
        )
        lines.append(
            f"| {mode} | {hits}/{len(yes)} | {hits / len(yes):.1%} | {rr:.4f} | {complete}/{len(yes)} | {denied}/{len(yes)} | {false}/{len(no)} | {passed}/{len(yes)} |"
        )
    lines += [
        "",
        "E0 为裸 BM25，E1 加视频与版本过滤，E2 为过滤后的向量检索，E3 用 RRF 融合两路，E4 在 E3 基础上加入精排、权威加权与门控，E5 再加入同义扩展。沿用原阈值 0.05 和 0.20，关闭缓存。",
        "",
        "Hit@1 和 MRR@5 按第一条相关父块计分，前五条无命中时倒数排名为零。找全要求前五条覆盖全部标注父块。放行以检索器的证据标志为准。仅评测检索，未运行回复生成。",
        "",
        "## 场景拆分",
        "",
        "| 配置 | 有视频范围首位命中 | 全库首位命中 | 复合题找全 | 更正题找全 | 限定范围混入其他期 | 更正题命中过期文档 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, byid in results.items():
        parts = [
            f"{sum(byid[k][field] for k in keys)}/{len(keys)}"
            for keys, field in [
                (scoped, "hit1"),
                ([k for k in yes if k not in scoped], "hit1"),
                (multi, "complete"),
                (errata, "complete"),
                (scoped, "mixed"),
                (errata, "stale"),
            ]
        ]
        lines.append("| " + mode + " | " + " | ".join(parts) + " |")
    lines += [
        "",
        "## 逐题配对比较",
        "",
        "| 组别 | 首位由错转对 | 首位由对转错 | 找全增加 | 找全减少 |",
        "|---|---:|---:|---:|---:|",
    ]
    for a, b in [("E0", "E1"), ("E1", "E4"), ("E2", "E3"), ("E3", "E4"), ("E4", "E5")]:
        changes = [
            str(sum(results[x][k][f] and not results[y][k][f] for k in yes))
            for f in ("hit1", "complete")
            for x, y in [(b, a), (a, b)]
        ]
        lines.append(f"| {a} → {b} | " + " | ".join(changes) + " |")
    expanded = [k for k, r in results["E5"].items() if len(r["queries"]) > 1]
    lines += [
        "",
        f"E5 对 {len(expanded)} 题触发扩展，其中 {sum(results['E4'][k]['parents'] != results['E5'][k]['parents'] for k in expanded)} 题的返回父块列表发生变化。",
        "",
        "## E4 需要复核的样本",
        "",
        "| 编号 | 问题 | 现象 | 标注父块 | 返回父块 |",
        "|---|---|---|---|---|",
    ]
    with (out / "detail.csv").open("w", encoding="utf-8-sig", newline="") as file:
        w = csv.writer(file)
        w.writerow(
            [
                "配置",
                "题号",
                "视频范围",
                "评论",
                "标注父块",
                "实际父块",
                "首位命中",
                "倒数排名",
                "找全",
                "放行",
                "问题",
            ]
        )
        for mode, byid in results.items():
            for k, r in byid.items():
                q = qmap[k]
                notes = []
                if q["gold"]:
                    if not r["hit1"]:
                        notes.append("首位未中")
                    if not r["complete"]:
                        notes.append("缺证据")
                    if not r["accepted"]:
                        notes.append("误拦")
                elif r["accepted"]:
                    notes.append("误放")
                if r["mixed"]:
                    notes.append("串期")
                if r["stale"]:
                    notes.append("旧文档")
                label = "、".join(notes)
                expected = ", ".join(q["gold"]) or "无答案"
                got = ", ".join(r["parents"]) or "空"
                w.writerow(
                    [
                        mode,
                        k,
                        q["scope"] or "全库",
                        q["question"],
                        expected,
                        got,
                        r["hit1"],
                        r["rr5"],
                        r["complete"],
                        r["accepted"],
                        label,
                    ]
                )
                if mode == "E4" and notes:
                    lines.append(f"| {k} | {q['question']} | {label} | {expected} | {got} |")
    lines += [
        "",
        "[逐题结果](detail.csv) · [检索记录](rows.jsonl) · [运行配置](meta.json) · [冻结题集](../../../datasets/holdout_v2.json)",
        "",
        "语料与提问均为合成，按相似主题成对设计，部分结构重复。结果限于本次离线检索，不能用于估计线上准确率。再次调参前请另留未见样本。",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    (out / "summary.json").write_text(
        json.dumps(dict(answerable=len(yes), unanswerable=len(no), metrics=summaries), indent=2),
        encoding="utf8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    report(parser.parse_args().out)
