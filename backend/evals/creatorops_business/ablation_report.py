"""Recompute paired results and an offline reader from frozen experiment and judge logs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from evals.creatorops_bench.runtime import digest, load_rows, save

from . import judge
from .ablation import ARMS, AUTO, DEST, FORKS, SKILLS
from .ablation_stats import (
    FEATURES,
    audit,
    contrasts,
    holm,
    performance,
    score_summary,
    sides,
)
from .cross_judge import agreement
from .direct_review import MODELS, OUT, RUBRIC, checked_reviews, load_inputs
from .report import NAMES, usage

MODES = tuple(MODELS)
DISPLAY = {"carbon": "Gemini Carbon Medium", "sol": "GPT-6.2 Sol"}
ARM_NAMES = {
    "full": "完整版本",
    "no_skill": "关闭业务 Skill",
    "no_auto": "关闭自主分析工具",
    "fixed": "只执行首轮分析计划",
    "no_retry": "首次核验失败即兜底",
    "window": "增加周期参数提示",
    "action": "增加验证方案提示",
    "repeat": "完整版本复测",
}


def verify_trace(answers):
    full = answers["full"]
    if any(
        c.get("replay") or a.get("shared")
        for k, a in answers.items()
        if k not in FORKS
        for c in a["requests"]
    ):
        raise ValueError("Fresh arm reused calls")
    for k, a in answers.items():
        if a.get("service_tokens", usage(a)) != usage(a):
            raise ValueError("Token accounting mismatch")
        disabled = {AUTO} if k == "no_auto" else SKILLS if k == "no_skill" else set()
        if any(tool in disabled for c in a["requests"] for tool in c.get("tools", [])):
            raise ValueError("Ablated tool was invoked")
    for arm in FORKS:
        fork = answers[arm]
        if fork.get("shared"):
            if fork != dict(full, shared="full"):
                raise ValueError("Altered shared result")
            if arm == "fixed" and any(AUTO in c.get("tools", []) for c in full["requests"]):
                raise ValueError("Missing first-plan branch")
            continue
        prefix = [c for c in fork["requests"] if c.get("replay")]
        source = [dict(c, replay=True) for c in full["requests"] if "usage" in c][: len(prefix)]
        if not prefix or prefix != source or prefix != fork["requests"][: len(prefix)]:
            raise ValueError("Mismatched model prefix")
        if arm == "fixed":
            if (
                AUTO not in prefix[-1]["tools"]
                or any(AUTO in c["tools"] for c in prefix[:-1])
                or any(p["revision"] > 1 for p in fork.get("analysis_plans", []))
            ):
                raise ValueError("Fixed plan intervention mismatch")
        elif (
            prefix[-1]["tools"] != ["submit_assistant_answer"]
            or not fork.get("used_fallback")
            or prefix != fork["requests"]
        ):
            raise ValueError("No-retry intervention mismatch")


def load_study(out, source=DEST):
    manifest, rows, refs, _, meta = load_inputs(source, out)
    labels = meta["aliases"]
    ratings = {m: checked_reviews(out, meta, m, final=True) for m in MODES}
    cases = []
    for job in manifest["jobs"]:
        jid = job["id"]
        records = {k.split("/")[1]: v for k, v in rows.items() if k.startswith(jid + "/")}
        verify_trace(records)
        answers = {}
        for arm in (*ARMS, "repeat"):
            if arm == "repeat" and not job["repeat"]:
                continue
            label = jid + "/" + arm
            a = audit(job, rows[label], refs[job["creator"]])
            a["material"] = labels[label]
            for mode in MODES:
                a[mode] = ratings[mode][labels[label]]
            answers[arm] = a
        cases.append(dict(**job, answers=answers, details=refs[job["creator"]]))
    return cases, rows, ratings


def section(cases, *, overall=False):
    results: dict[str, Any] = {}
    for arm in ARM_NAMES:
        items = [c["answers"][arm] for c in cases if arm in c["answers"]]
        result = performance(items, arm)
        result.update({mode: score_summary(items, mode) for mode in MODES})
        results[arm] = result
    tests = {}
    for mode in MODES:
        comparisons = {a: contrasts(cases, a, mode) for a in FEATURES}
        if overall:
            adjusted = holm({k: v["p"] for k, v in comparisons.items() if k != "repeat"})
            for k, p in adjusted.items():
                comparisons[k]["p_holm"] = p
        tests[mode] = comparisons
    consensus = {}
    for feature in FEATURES:
        on, off = sides(feature)
        paired = [c["answers"] for c in cases if feature in c["answers"]]
        gaps = [[a[on][m]["overall"] - a[off][m]["overall"] for m in MODES] for a in paired]
        consensus[feature] = dict(
            n=len(gaps),
            both_up=sum(min(d) > 0 for d in gaps),
            both_down=sum(max(d) < 0 for d in gaps),
            opposite=sum(min(d) < 0 < max(d) for d in gaps),
            either_tied=sum(0 in d for d in gaps),
        )
    return dict(arms=results, comparisons=tests, consensus=consensus)


def costs(rows):
    paid = [
        c
        for r in rows.values()
        if not r.get("shared")
        for c in r["requests"]
        if not c.get("replay")
    ]
    return dict(
        unique_dispatches=sum(
            not r.get("shared") and not any(c.get("replay") for c in r["requests"])
            for r in rows.values()
        ),
        branch_dispatches=sum(
            not r.get("shared") and any(c.get("replay") for c in r["requests"])
            for r in rows.values()
        ),
        shared=sum(bool(r.get("shared")) for r in rows.values()),
        upstream=len(paid),
        unmetered=sum(not c.get("usage", {}).get("total_tokens") for c in paid),
        tokens=sum(c.get("usage", {}).get("total_tokens", 0) for c in paid),
    )


def build(out, source=DEST):
    cases, rows, ratings = load_study(out, source)
    sections = {"all": section(cases, overall=True)}
    for task in NAMES:
        sections[task] = section([c for c in cases if c["task"] == task])
    records = {mode: load_rows(out / (mode + ".jsonl")) for mode in MODES}
    summary = dict(
        authors=len(cases),
        score_scale=dict(minimum=0, maximum=100, field="overall", method="direct_integer"),
        rubric=RUBRIC,
        models=MODELS,
        generation_model=json.loads((source / "manifest.json").read_text("utf8"))["model"],
        arm_names=ARM_NAMES,
        features=FEATURES,
        tasks=NAMES,
        counts=costs(rows),
        unique_reviews=len(ratings["carbon"]),
        judge_agreement=agreement(
            [(ratings["carbon"][k], ratings["sol"][k]) for k in sorted(ratings["carbon"])],
            direct=True,
        ),
        reviews={
            m: dict(
                attempts=len(records[m]),
                count=len(ratings[m]),
                distinct_overall=len({r["overall"] for r in ratings[m].values()}),
                min_overall=min(r["overall"] for r in ratings[m].values()),
                max_overall=max(r["overall"] for r in ratings[m].values()),
                successful=sum("ratings" in r for r in records[m]),
                tokens=sum(
                    r.get("tokens", 0)
                    if m == "sol"
                    else (r.get("usage") or {}).get("total_tokens", 0)
                    for r in records[m]
                ),
            )
            for m in MODES
        },
        sections=sections,
        source_hashes={
            p.name: digest(p.read_text("utf8"))
            for p in (
                source / "manifest.json",
                source / "bundles.jsonl",
                out / "direct_manifest.json",
                out / "carbon.jsonl",
                out / "sol.jsonl",
            )
        },
    )
    save(out / "summary.json", summary)
    save(out / "decisions.json", cases)
    export(out, summary, cases)
    render(out, summary, cases)
    return summary


def export(out, summary, cases):
    with (out / "scores.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "范围",
                "评委",
                "配置",
                "作者数",
                "评委直给总分的均值（0–100）",
                "判断分（百分制）",
                "解释分（百分制）",
                "行动分（百分制）",
                "边界分（百分制）",
                "必要数字齐全",
                "使用周期对比或贡献分解",
                "含合并两周窗口",
                "自主分析",
                "动态追加",
                "首次提交或后续提交被拒",
                "异常",
                "兜底",
                "平均Token",
                "P50秒",
                "P95秒",
            ]
        )
        for task, data in summary["sections"].items():
            for m in MODES:
                for k, a in data["arms"].items():
                    s = a[m]
                    writer.writerow(
                        [
                            NAMES.get(task, "总体"),
                            DISPLAY[m],
                            ARM_NAMES[k],
                            a["n"],
                            s["avg"],
                            *[s["axes"][axis] for axis in judge.AXES],
                            a["complete"],
                            a["compared"],
                            a["union"],
                            a["auto"],
                            a["revision"],
                            a["rejection"],
                            a["errors"],
                            a["fallback"],
                            a["mean_tokens"],
                            a["median_s"],
                            a["p95_s"],
                        ]
                    )
    with (out / "differences.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "范围",
                "评委",
                "策略",
                "实验组",
                "对照组",
                "配对数",
                "实验均分（百分制）",
                "对照均分（百分制）",
                "分差（分）",
                "95%下界（分）",
                "95%上界（分）",
                "胜",
                "平",
                "负",
                "p",
                "总体六项Holm校正p",
                "去技术异常配对数",
                "去技术异常差值（分）",
                "平均Token差",
            ]
        )
        for task, data in summary["sections"].items():
            for m in MODES:
                for k, d in data["comparisons"][m].items():
                    clean = d.get("clean") or {}
                    writer.writerow(
                        [
                            NAMES.get(task, "总体"),
                            DISPLAY[m],
                            FEATURES[k],
                            *[ARM_NAMES[q] for q in sides(k)],
                            d["n"],
                            d["on"],
                            d["off"],
                            d["delta"],
                            d["low"],
                            d["high"],
                            d["win"],
                            d["tie"],
                            d["loss"],
                            d["p"],
                            d.get("p_holm"),
                            clean.get("n", 0),
                            clean.get("delta"),
                            d["token_delta"],
                        ]
                    )
    with (out / "pairs.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "样本",
                "场景",
                "配置",
                "评分对应材料",
                "Carbon Medium 直给总分",
                "GPT-6.2 Sol 直给总分",
                "Token",
                "缺项",
                "报错",
                "兜底",
                "零用量",
                "自主分析",
                "追加计划",
                "合并两周证据",
            ]
        )
        for c in cases:
            for k, a in c["answers"].items():
                writer.writerow(
                    [
                        c["id"],
                        NAMES[c["task"]],
                        ARM_NAMES[k],
                        a["material"],
                        *[a[m]["overall"] for m in MODES],
                        a["tokens"],
                        " / ".join(a["missing"]),
                        a["errors"],
                        a["fallback"],
                        a["zero_usage"],
                        a["auto"],
                        a["revision"],
                        a["union"],
                    ]
                )

    with (out / "reviews.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "材料",
                "评委",
                "直给总分",
                "判断",
                "解释",
                "行动",
                "边界",
                "评判依据",
                "可核实的错误或遗漏",
            ]
        )
        for c in cases:
            for k, a in c["answers"].items():
                if a["material"] != f"{c['id']}/{k}":
                    continue
                for m in MODES:
                    r = a[m]
                    writer.writerow(
                        [
                            a["material"],
                            DISPLAY[m],
                            r["overall"],
                            *[r[q] for q in judge.AXES],
                            *[csv_text(r[q]) for q in ("reason", "conflict")],
                        ]
                    )


def csv_text(value):
    # Judge free text is untrusted when opened by a spreadsheet.
    return "'" + value if value.lstrip().startswith(("=", "@", "-", "+")) else value


def render(out, summary, cases):
    template = Path(__file__).with_name("ablation.html").read_text("utf8")
    embedded = json.dumps([summary, cases], ensure_ascii=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    (out / "index.html").write_text(template.replace("/*DATA*/null", embedded), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEST)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    s = build(args.out, args.source)
    print("creator pairs", s["authors"], s["counts"], s["unique_reviews"], "reviews per judge")
