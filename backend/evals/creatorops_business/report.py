"""Aggregate one paired study. Check plan, SQL facts, usage accounting and anonymous input hashes."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import mean, median

from evals.creatorops_bench.runtime import digest, load_rows, save

from .cohort import plan
from .judge import AXES, RUBRIC, card, prepare
from .live import OUT

NAMES = {"weekly": "周复盘", "loss": "掉播选片", "exclude": "剔除头部作品"}
REQUIRED = {
    "weekly": ["上周播放", "本周播放", "上周千播新增关注", "本周千播新增关注"],
    "loss": ["最大播放损失视频ID", "该作品上周播放", "该作品本周播放", "该作品减少次数"],
    "exclude": ["本周最高播放视频ID", "本周千播新增关注", "剔除后本周千播新增关注"],
}


def missing(job, answer):
    """Only assess presence. Do not confuse this with checking every claim or its binding."""
    text = re.sub(r"\[E\d+\]", "", answer.replace("**", ""))
    text = re.sub(r"(?:2020[-/.年])?0?[789][-/.月]\d{1,2}(?![\d.])", " ", text)
    text = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", text)
    tokens = [
        float(m[0]) for m in re.finditer(r"(?<![\d.])\d+(?:\.\d+)?(?!\d|\.\d|[%％万亿])", text)
    ]
    absent = []
    for k in REQUIRED[job["task"]]:
        ref = job["truth"][k]
        tol = 0.000501 if "千播" in k else 0
        match = next((x for x in tokens if abs(x - ref) <= tol), None)
        if match is None:
            absent.append(k)
        else:
            tokens.remove(match)
    return absent


def audit_loss(response, refs):
    """Recheck the chosen work and any explicit statement of net loss share separately."""
    text = response.get("answer_markdown", "").replace("*", "").replace(chr(96), "")
    match = re.search(r"视频\s*(?:ID\s*)?[：:#号\s]*(\d+)", text, re.I)
    chosen = int(match[1]) if match else None
    declines = {v["video_id"]: v["p0"] - v["p1"] for v in refs}
    expected = max(declines, key=lambda v: declines[v])
    # Net decline differs from summed losses if other videos gained plays.
    net = sum(declines.values())
    ratio = 100 * declines[chosen] / net if chosen in declines and net > 0 else None
    claim = re.search(r"(?:贡献|占)[^。；！？%\n]{0,46}?(\d+(?:\.\d+)?)\s*%", text)
    correct_share = None
    if claim and ratio is not None:
        places = len(claim[1].partition(".")[2])
        correct_share = abs(float(claim[1]) - ratio) <= 0.5 * 10 ** (-places) + 1e-8
    windows = []
    for ev in response.get("evidence", []):
        if ev["operator"] == "analyze_contribution":
            win = ev["time_range"]
            windows.append([win.get("start_date"), win.get("end_date")])
    return dict(
        chosen=chosen,
        expected=expected,
        correct_id=chosen == expected,
        stated_share=claim[1] if claim else None,
        share_for_chosen_pct=ratio,
        correct_share=correct_share,
        contribution_windows=windows,
    )


def audit_weekly(response, refs):
    """Inspect explicit single-video contributions to net play change in the weekly reports.

    This deliberately excludes shares of volume, traffic growth and non-numeric statements.
    Resolve a quoted title only when the tool evidence identifies exactly one video.
    """
    text = response.get("answer_markdown", "").replace("*", "").replace(chr(96), "")
    pattern = r"(?:贡献了?(?:整体|本周总|总|两周)?播放(?:降幅|变化|增量)的|播放增量的(?=[\d.]+%来自《))\s*([\d.]+)\s*%"
    claims = []
    for match in re.finditer(pattern, text):
        amount = match[1]
        title = re.match("来自《([^》]+)》", text[match.end() :])
        ids = re.findall(r"#(\d+)", text[: match.start()])
        candidates = []
        for ev in response.get("evidence", []):
            if ev["operator"] != "analyze_contribution":
                continue
            result = ev["summary"].get("contribution_analysis", {})
            for v in result.get("top_contributors", []):
                key = re.match(r"^(?:视频)?#(\d+)(?:\s|$)", v["group"])
                if key and (title[1] in v["group"] if title else ids and ids[-1] == key[1]):
                    candidates.append(
                        (int(key[1]), ev["time_range"], v.get("contribution_pct_of_total_change"))
                    )
        choices = {v[0] for v in candidates} if title else {int(ids[-1])} if ids else set()
        net = sum(v["p1"] - v["p0"] for v in refs)
        videos = [v for v in refs if v["video_id"] in choices]
        if len(videos) != 1 or not net:
            claims.append(dict(stated_share=amount, correct_share=None))
            continue
        v = videos[0]
        change = v["p1"] - v["p0"]
        pct = 100 * change / net
        tol = 0.5 * 10 ** (-len(amount.partition(".")[2])) + 1e-8
        claims.append(
            dict(
                video=v["video_id"],
                change=change,
                net_change=net,
                stated_share=amount,
                calculated_pct=pct,
                correct_share=abs(pct - float(amount)) <= tol,
                evidence=[
                    dict(start=win.get("start_date"), end=win.get("end_date"), tool_share=val)
                    for _, win, val in candidates
                ],
            )
        )
    return claims


def usage(r, k="total_tokens"):
    return sum(c.get("usage", {}).get(k, 0) for c in r["requests"])


def perf(rows, wall=None):
    times = sorted(r["elapsed_s"] for r in rows)
    calls = [c for r in rows for c in r["requests"]]
    failed = [r for r in rows if r.get("error") or not r.get("answer_markdown")]
    fallback = [r for r in rows if r.get("used_fallback")]
    delivered = sum(
        bool(r.get("answer_markdown")) and not (r.get("error") or r.get("used_fallback"))
        for r in rows
    )
    result = dict(
        n=len(rows),
        errors=len(failed),
        fallbacks=len(fallback),
        delivered=delivered,
        fallbacks_time=sum(r["elapsed_s"] for r in fallback),
        fallbacks_tokens=sum(usage(r) for r in fallback),
        median_s=median(times),
        p95_s=times[math.ceil(0.95 * len(times)) - 1],
        calls=len(calls),
        calls_no_usage=sum(not c.get("usage", {}).get("total_tokens") for c in calls),
        in_tokens=sum(usage(r, "input_tokens") for r in rows),
        out_tokens=sum(usage(r, "output_tokens") for r in rows),
        hit_tokens=sum(usage(r, "cache_read_tokens") for r in rows),
        total_tokens=sum(map(usage, rows)),
        mean_tokens=mean(map(usage, rows)),
        median_tokens=median(map(usage, rows)),
        mean_calls=len(calls) / len(rows),
        provider_share=sum(c["elapsed_s"] for c in calls) / sum(times),
        service_meter_mismatches=sum(
            usage(r) != r["service_tokens"] for r in rows if "service_tokens" in r
        ),
        tool_calls=dict(Counter(t for c in calls for t in c.get("tools", []))),
        blocks=dict(Counter(b for r in rows for b in r.get("blocks", []))),
        failed_tools=dict(
            Counter(e["tool"] for r in rows for e in r.get("tool_events", []) if e.get("is_error"))
        ),
    )
    if wall:
        result.update(
            elapsed_s=wall,
            completed_per_min=60 * (len(rows) - len(failed)) / wall,
            delivered_per_min=60 * delivered / wall,
        )
    return result


def axis_avg(rating):
    return mean(rating[k] for k in AXES)


def scores(items):
    values = [i["rating"] for i in items]
    return dict(
        n=len(items),
        avg=mean(axis_avg(v) for v in values),
        **{k: mean(v[k] for v in values) for k in AXES},
        all_ge3=sum(min(v[k] for k in AXES) >= 3 for v in values),
        missing=sum(bool(i["missing"]) for i in items),
        flags=sum(bool(v["conflict"].strip()) for v in values),
        low_actions=sum(v["action"] < 3 for v in values),
    )


def compare(cases):
    # Both concurrency runs contribute half of each author's estimate. No best-of-two selection.
    agent = [r for c in cases for r in c["arms"][:2]]
    fixed = [c["arms"][2] for c in cases]
    diffs = [
        mean(axis_avg(r["rating"]) for r in c["arms"][:2]) - axis_avg(c["arms"][2]["rating"])
        for c in cases
    ]
    return dict(
        authors=len(cases),
        agent=scores(agent),
        fixed=scores(fixed),
        delta=mean(diffs),
        wins=sum(x > 0 for x in diffs),
        ties=diffs.count(0),
        losses=sum(x < 0 for x in diffs),
    )


def aggregate(out):
    m = json.loads((out / "manifest.json").read_text("utf8"))
    if any(m[k] != v for k, v in plan().items()):
        raise ValueError("Cohort changed")
    rows = load_rows(out / "runs.jsonl")
    blocks = load_rows(out / "blocks.jsonl")
    if len(blocks) != len(m["blocks"]):
        raise ValueError("Missing performance block")
    for n, (spec, b) in enumerate(zip(m["blocks"], blocks, strict=True), 1):
        block_rows = [r for r in rows if r["block"] == n]
        if (
            b["block"] != n
            or b["workers"] != spec["workers"]
            or b["count"] != len(block_rows)
            or sorted(spec["ids"]) != sorted(r["id"] for r in block_rows)
            or any(
                r["workers"] != b["workers"]
                or r["elapsed_s"] + r["offset_s"] > b["elapsed_s"] + 0.01
                for r in block_rows
            )
        ):
            raise ValueError("Performance records inconsistent")
    by_c = {
        str(w): perf(
            [r for r in rows if r["workers"] == w],
            sum(b["elapsed_s"] for b in blocks if b["workers"] == w),
        )
        for w in (3, 6)
    }
    by_task = {k: perf([r for r in rows if r["id"].startswith(k + "-")]) for k in NAMES}
    by_query_error = {
        name: perf(subset)
        for name, failed in (("with_error", True), ("without_error", False))
        if (
            subset := [
                r
                for r in rows
                if any(
                    e["tool"] == "query_metrics" and e["is_error"] for e in r.get("tool_events", [])
                )
                == failed
            ]
        )
    }
    submitted = prepare(m, rows)
    meta = json.loads((out / "judge_manifest.json").read_text("utf8"))
    entries = load_rows(out / "judgments.jsonl")
    reviews = {e["label"]: e["ratings"] for e in entries if "ratings" in e}
    if (
        meta["rubric"] != RUBRIC
        or set(reviews) != set(submitted)
        or len(reviews) != sum("ratings" in e for e in entries)
        or any(digest(submitted[e["label"]]) != e["input_hash"] for e in entries)
    ):
        raise ValueError("Judge inputs, ratings or rubric changed")
    idx = {(r["id"], r["workers"]): r for r in rows}
    cases = []
    repeats = []
    for j in m["jobs"]:
        jid = j["id"]
        arms = []
        for w in (3, 6, 0):
            arm = f"c{w}" if w else "card"
            rate = reviews[jid + "/" + arm]
            response = idx.get((jid, w), {})
            text = response.get("answer_markdown", "") if w else card(j)
            arms.append(
                dict(
                    arm=arm,
                    text=text,
                    missing=missing(j, text),
                    loss_audit=audit_loss(response, submitted[jid + "/card"]["逐作明细"])
                    if w and j["task"] == "loss"
                    else None,
                    weekly_audit=audit_weekly(response, submitted[jid + "/card"]["逐作明细"])
                    if w and j["task"] == "weekly"
                    else [],
                    rating=rate,
                    elapsed=response.get("elapsed_s"),
                    tokens=usage(response) if w else None,
                    fallback=bool(response.get("used_fallback")),
                    error=response.get("error"),
                    tools=[t for c in response.get("requests", []) for t in c.get("tools", [])],
                    blocks=response.get("blocks", []),
                )
            )
            if response.get("block") in (1, 3) and jid + "/repeat" in reviews:
                if submitted[jid + "/repeat"] != submitted[jid + "/" + arm]:
                    raise ValueError("Repeat mismatch")
                repeats.append([abs(rate[k] - reviews[jid + "/repeat"][k]) for k in AXES])
        cases.append(dict(**j, arms=arms, ref=submitted[jid + "/card"]["逐作明细"]))
    errors = [x for arr in repeats for x in arr]
    loss_checks = [arm["loss_audit"] for case in cases for arm in case["arms"] if arm["loss_audit"]]
    save(
        out / "loss_audit.json",
        {
            case["id"] + "/" + a["arm"]: a["loss_audit"]
            for case in cases
            for a in case["arms"]
            if a["loss_audit"]
        },
    )
    weekly = {
        c["id"] + "/" + a["arm"]: a["weekly_audit"]
        for c in cases
        for a in c["arms"]
        if a["weekly_audit"]
    }
    save(out / "weekly_audit.json", weekly)
    claims = [item for group in weekly.values() for item in group]
    summary = dict(
        weekly_contributions=dict(
            answers=len(weekly),
            claims=len(claims),
            unresolved=sum(v["correct_share"] is None for v in claims),
            wrong=sum(v["correct_share"] is False for v in claims),
        ),
        selection=dict(
            n=len(loss_checks),
            correct=sum(a["correct_id"] for a in loss_checks),
            unidentified=sum(a["chosen"] is None for a in loss_checks),
            shares=sum(a["correct_share"] is not None for a in loss_checks),
            wrong_shares=sum(a["correct_share"] is False for a in loss_checks),
        ),
        all=perf(rows),
        by_concurrency=by_c,
        by_query_error=by_query_error,
        by_task=by_task,
        comparison=compare(cases),
        by_decision={k: compare([c for c in cases if c["task"] == k]) for k in NAMES},
        repeated=dict(
            n=len(repeats),
            exact_axes=errors.count(0),
            axes=len(errors),
            mad=mean(errors),
            identical=sum(not any(a) for a in repeats),
            max_delta=max(errors),
        ),
        judges=dict(
            calls=len(entries), valid=len(reviews), tokens=sum(e.get("tokens", 0) for e in entries)
        ),
        impact=json.loads((out / "impact.json").read_text("utf8")),
    )
    save(out / "summary.json", summary)
    save(out / "decisions.json", cases)
    return summary, cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    stats, _ = aggregate(args.out)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
