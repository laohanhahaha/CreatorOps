"""Paired, creator-level statistics. Keep raw error outcomes in the primary estimates."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from statistics import mean
from typing import Any

import numpy as np

from .ablation import AUTO, FORKS
from .judge import AXES
from .report import missing, usage

# For every row, a positive contrast favors the named feature, regardless of arm order.
FEATURES = {
    "no_skill": "业务 Skill",
    "no_auto": "自主分析工具",
    "fixed": "动态追加分析",
    "no_retry": "核验失败后重试",
    "window": "明确周期参数",
    "action": "补充验证方案要求",
    "repeat": "完整版本复测",
}
ADDED = ("window", "action", "repeat")


def sides(arm):
    return (arm, "full") if arm in ADDED else ("full", arm)


def randomization(diffs):
    """Exact two-sided sign-flip test using each judge's integer overall differences."""
    weights = [v for v in diffs if v]
    threshold = abs(sum(weights))
    if not threshold:
        return 1.0
    counts = {0: 1}
    for w in weights:
        updated = defaultdict(int)
        for value, n in counts.items():
            updated[value + w] += n
            updated[value - w] += n
        counts = updated
    return sum(n for value, n in counts.items() if abs(value) >= threshold) / 2 ** len(weights)


def holm(pvalues):
    ordered = sorted(pvalues, key=pvalues.get)
    result = {}
    maximum = 0.0
    for i, key in enumerate(ordered):
        maximum = max(maximum, pvalues[key] * (len(ordered) - i))
        result[key] = min(maximum, 1.0)
    return result


def interval(diffs, tasks, draws=10000):
    """Resample authors together with all their conditions, holding task counts fixed."""
    if not diffs or len(diffs) != len(tasks):
        raise ValueError("Missing paired observations")
    groups = defaultdict(list)
    for value, task in zip(diffs, tasks, strict=True):
        groups[task].append(value)
    dist = np.zeros(draws)
    rng = np.random.default_rng(62041)
    for task in sorted(groups):
        values = groups[task]
        dist += rng.choice(values, size=(draws, len(values))).sum(axis=1)
    low, high = np.quantile(dist / len(diffs), [0.025, 0.975])
    return dict(low=float(low), high=float(high), draws=draws)


def compare(pairs, *, primary=False):
    if not pairs:
        return None
    a = [lhs["overall"] for _, lhs, _ in pairs]
    b = [rhs["overall"] for _, _, rhs in pairs]
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    result: dict[str, Any] = dict(
        n=len(a),
        on=mean(a),
        off=mean(b),
        delta=mean(diffs),
        mad=mean(map(abs, diffs)),
        win=sum(v > 0 for v in diffs),
        tie=diffs.count(0),
        loss=sum(v < 0 for v in diffs),
        axes={k: mean(lhs[k] - rhs[k] for _, lhs, rhs in pairs) for k in AXES},
    )
    if primary:
        result.update(**interval(diffs, [task for task, _, _ in pairs]), p=randomization(diffs))
    return result


def score_summary(items, mode) -> dict[str, Any]:
    ratings = [a[mode] for a in items]
    return dict(
        n=len(items),
        avg=mean(r["overall"] for r in ratings),
        axes={k: mean(v[k] for v in ratings) for k in AXES},
    )


def identify(text, refs):
    """First explicitly named in-sample video. Flag ambiguous/missing for manual inspection."""
    plain = text.replace("*", "").replace(chr(96), "")
    ids = {v["video_id"] for v in refs}
    # A ranking table can precede further mentions in prose.
    plain = re.sub(r"(?m)^\s*\|\s*(?:1\s*\|\s*)?(\d+)\s*\|", r" ID \1 |", plain)
    pattern = r"(?:视频|作品|ID|#|优先复盘|先看|首查|冠军|播放(?:量)?第一(?:的)?)\s*(?:为|是|编号|号|ID|id|[:：#\s])*?(\d+)(?![\d.]|,\d{3})"
    for m in re.finditer(pattern, plain, re.I):
        if int(m[1]) in ids:
            return int(m[1])
    return None


def audit(job, r, refs) -> dict[str, Any]:
    text = "" if r.get("error") else r.get("answer_markdown", "")
    requests = r["requests"]
    tools = [t for c in requests for t in c.get("tools", [])]
    events = r.get("tool_events", [])
    target = {"loss": "最大播放损失视频ID", "exclude": "本周最高播放视频ID"}.get(job["task"])
    chosen = identify(text, refs) if target and not r.get("used_fallback") else None
    windows = Counter()
    for ev in r.get("evidence", []):
        if ev["operator"] in ("analyze_contribution", "compare_periods"):
            tr = ev["time_range"] or {}
            windows[(tr.get("start_date"), tr.get("end_date"))] += 1
    return dict(
        answer=text,
        missing=missing(job, text),
        expected=job["truth"][target] if target else None,
        named=chosen,
        tokens=usage(r),
        calls=len(requests),
        elapsed_s=r["elapsed_s"],
        errors=r.get("error"),
        fallback=bool(r.get("used_fallback")),
        zero_usage=any(c.get("usage", {}).get("total_tokens") == 0 for c in requests),
        upstream_error=any(c.get("error") for c in requests),
        tool_errors=sum(bool(e.get("is_error")) for e in events),
        query_error=any(e.get("is_error") and e["tool"] == "query_metrics" for e in events),
        skills="skill_load" in tools,
        auto=AUTO in tools,
        revision=any(p.get("revision", 0) > 1 for p in r.get("analysis_plans", [])),
        rejection=any(e["tool"] == "submit_assistant_answer" and e["is_error"] for e in events),
        blocks=r.get("blocks", []),
        shared=bool(r.get("shared")),
        replayed=sum(bool(c.get("replay")) for c in requests),
        tools=tools,
        compared=bool(windows),
        aligned=bool(windows[("2020-08-30", "2020-09-05")]),
        union=bool(windows[("2020-08-23", "2020-09-05")]),
        windows=[dict(start=s, end=e, count=n) for (s, e), n in windows.items()],
    )


def performance(items, arm) -> dict[str, Any]:
    times = sorted(a["elapsed_s"] for a in items)
    selected = [a for a in items if a["expected"] is not None]
    counts = {
        k: sum(bool(a[k]) for a in items)
        for k in (
            "errors",
            "fallback",
            "zero_usage",
            "upstream_error",
            "query_error",
            "skills",
            "auto",
            "revision",
            "rejection",
            "compared",
            "aligned",
            "union",
            "shared",
            "replayed",
        )
    }
    return dict(
        n=len(items),
        mean_tokens=mean(a["tokens"] for a in items),
        calls=mean(a["calls"] for a in items),
        complete=sum(not a["missing"] for a in items),
        identified=len(selected),
        correct_named=sum(a["named"] == a["expected"] for a in selected),
        wrong_named=sum(a["named"] is not None and a["named"] != a["expected"] for a in selected),
        unnamed=sum(a["named"] is None for a in selected),
        median_s=None if arm in FORKS else float(np.median(times)),
        p95_s=None if arm in FORKS else times[math.ceil(0.95 * len(times)) - 1],
        **counts,
    )


def contrasts(cases, arm, mode):
    on, off = sides(arm)
    matched = [c for c in cases if arm in c["answers"]]

    def score(group, primary=False):
        return compare(
            [(c["task"], c["answers"][on][mode], c["answers"][off][mode]) for c in group],
            primary=primary,
        )

    primary = score(matched, True)
    if not primary:
        raise ValueError("Missing arm")

    def clean(c):
        return all(
            not (a["zero_usage"] or a["errors"] or a["upstream_error"])
            for a in [c["answers"][on], c["answers"][off]]
        )

    diffs = [c["answers"][on]["tokens"] - c["answers"][off]["tokens"] for c in matched]
    clean_pairs = [c for c in matched if clean(c)]
    diagnostics = {}
    for name, evaluate in {
        "numbers_present": lambda a: not a["missing"],
        "combined_window": lambda a: a["union"],
        "query_error": lambda a: a["query_error"],
    }.items():
        changes = [
            int(evaluate(c["answers"][on])) - int(evaluate(c["answers"][off])) for c in matched
        ]
        diagnostics[name] = dict(
            gained=changes.count(1),
            lost=changes.count(-1),
            delta=mean(changes),
            **interval(changes, [c["task"] for c in matched]),
        )
    clean_token_diffs = [
        c["answers"][on]["tokens"] - c["answers"][off]["tokens"] for c in clean_pairs
    ]
    primary.update(
        on_arm=on,
        off_arm=off,
        token_delta=mean(diffs),
        token_interval=interval(diffs, [c["task"] for c in matched]),
        diagnostics=diagnostics,
        clean=score(clean_pairs, True),
        clean_token_interval=interval(clean_token_diffs, [c["task"] for c in clean_pairs])
        if clean_pairs
        else None,
        clean_token_means={
            k: mean(c["answers"][k]["tokens"] for c in clean_pairs) for k in (on, off)
        }
        if clean_pairs
        else {},
        complete=score(
            [c for c in matched if all(not c["answers"][k]["missing"] for k in (on, off))]
        ),
        changed=score(
            [c for c in matched if c["answers"][on]["material"] != c["answers"][off]["material"]]
        ),
        switched=score([c for c in matched if not c["answers"][arm]["shared"]])
        if arm in FORKS
        else None,
    )
    return primary
