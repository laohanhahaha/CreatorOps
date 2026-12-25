"""Offline cross-check of two judges. Repeats measure stability and never enter averages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

from evals.creatorops_bench.runtime import load_rows, save

from .carbon import MODEL as CARBON
from .carbon import load_checked, materials, protocol
from .judge import AXES
from .live import MODEL, OUT
from .report import NAMES, axis_avg, compare


def agreement(pairs, *, direct=False) -> dict[str, Any]:
    """Return per-item and per-axis disagreement separately, keeping signs for calibration."""
    gaps = [{k: b[k] - a[k] for k in AXES} for a, b in pairs]
    errors = [abs(v) for row in gaps for v in row.values()]
    return dict(
        n=len(gaps),
        axes=len(errors),
        exact_axes=errors.count(0),
        mad=mean(errors),
        max_delta=max(errors),
        identical=sum(not any(g.values()) for g in gaps),
        mean_absolute_score_gap=mean(abs(b["overall"] - a["overall"]) for a, b in pairs)
        if direct
        else mean(abs(axis_avg(g)) for g in gaps),
        by_axis={
            k: dict(
                exact=sum(g[k] == 0 for g in gaps),
                mad=mean(abs(g[k]) for g in gaps),
                change=mean(g[k] for g in gaps),
            )
            for k in AXES
        },
    )


def score_delta(c, ratings, fixed):
    jid = c["id"]
    agent = mean(axis_avg(ratings[jid + "/" + arm]) for arm in ("c3", "c6"))
    return agent - axis_avg(ratings[jid + "/" + fixed])


def paired_interval(cases, ratings, fixed, draws=10000):
    """Within-task bootstrap. Keep both responses and the template for one creator together."""
    rng = np.random.default_rng(62041)
    sampled = []
    differences = []
    for task in sorted({c["task"] for c in cases}):
        group = [score_delta(c, ratings, fixed) for c in cases if c["task"] == task]
        sampled.append(rng.choice(group, size=(draws, len(group)), replace=True))
        differences.extend(group)
    resampled = np.concatenate(sampled, axis=1).mean(axis=1)
    low, high = np.quantile(resampled, [0.025, 0.975])
    return dict(
        authors=len(cases), delta=mean(differences), draws=draws, low=float(low), high=float(high)
    )


def verdict(c, ratings, fixed):
    delta = score_delta(c, ratings, fixed)
    return (delta > 0) - (delta < 0)


def rank_agreement(cases, first, second, fixed):
    votes = [(verdict(c, first, fixed), verdict(c, second, fixed)) for c in cases]
    return dict(
        n=len(votes),
        both_agent=votes.count((1, 1)),
        both_fixed=votes.count((-1, -1)),
        both_tie=votes.count((0, 0)),
        opposite=sum(a * b < 0 for a, b in votes),
        tie_by_one=sum((a == 0) != (b == 0) for a, b in votes),
    )


def scored(cases, ratings, fixed):
    data = []
    for c in cases:
        arms = [
            dict(
                rating=ratings[c["id"] + "/" + arm],
                missing=original["missing"] if arm != "enhanced" else [],
            )
            for arm, original in zip(("c3", "c6", fixed), c["arms"], strict=True)
        ]
        data.append(dict(arms=arms, task=c["task"]))
    return dict(
        overall=compare(data),
        by_task={k: compare([c for c in data if c["task"] == k]) for k in NAMES},
    )


def repeated(rows, inputs, ratings):
    pairs = []
    for r in rows:
        label = r["id"] + "/repeat"
        if label in inputs and r["block"] in (1, 3):
            original = r["id"] + f"/c{r['workers']}"
            if inputs[label] != inputs[original]:
                raise ValueError("Repeat mismatch")
            pairs.append((ratings[original], ratings[label]))
    if len(pairs) != sum(k.endswith("/repeat") for k in inputs):
        raise ValueError("Missing repeat")
    return agreement(pairs)


def summarize(out):
    inputs = materials(out)
    meta = protocol(inputs)
    if meta != json.loads((out / "carbon_manifest.json").read_text("utf8")):
        raise ValueError("Changed Carbon inputs or review protocol")
    second, records = load_checked(out, meta)
    first = {r["label"]: r["ratings"] for r in load_rows(out / "judgments.jsonl") if "ratings" in r}
    first.update(
        {
            r["id"] + "/enhanced": r["rating"]
            for r in load_rows(out / "sensitivity.jsonl")
            if "rating" in r
        }
    )
    if set(inputs) != set(first) or set(inputs) != set(second):
        raise ValueError("Incomplete review. Do not summarize partial coverage.")
    rows = load_rows(out / "runs.jsonl")
    cases = json.loads((out / "decisions.json").read_text("utf8"))
    agents = [r["id"] + f"/c{r['workers']}" for r in rows]
    if {c["id"] for c in cases} != {r["id"] for r in rows} or len(cases) * 2 != len(agents):
        raise ValueError("Decision log mismatch")
    bad_choice = {}
    for c in cases:
        for a in c["arms"]:
            key = c["id"] + "/" + a["arm"]
            if a["rating"] != first[key]:
                raise ValueError("First judge changed. Rebuild decisions.json")
            if a["loss_audit"] and not a["loss_audit"]["correct_id"]:
                bad_choice[key] = dict(
                    fallback=a["fallback"],
                    first=first[key]["decision"],
                    carbon=second[key]["decision"],
                )
    comparisons = {name: scored(cases, second, name) for name in ("card", "enhanced")}
    groups = {
        "agent": agents,
        **{k: [n for n in agents if n.startswith(k + "-")] for k in NAMES},
        **{k: [n for n in inputs if n.endswith("/" + k)] for k in comparisons},
    }
    result = dict(
        first=MODEL,
        carbon=CARBON,
        successful_batches=sum("ratings" in r for r in records),
        attempts=len(records),
        reported_tokens=sum(r.get("usage", {}).get("total_tokens", 0) for r in records),
        comparisons=comparisons,
        agreement={
            k: agreement([(first[n], second[n]) for n in labels]) for k, labels in groups.items()
        },
        ranking={k: rank_agreement(cases, first, second, k) for k in comparisons},
        paired_intervals={
            name: {k: paired_interval(cases, ratings, k) for k in comparisons}
            for name, ratings in (("first", first), ("carbon", second))
        },
        repeat={k: repeated(rows, inputs, r) for k, r in (("first", first), ("carbon", second))},
        incorrect_or_missing_selection=bad_choice,
    )
    save(out / "cross_judge.json", result)
    print(json.dumps({k: v["overall"] for k, v in comparisons.items()}, ensure_ascii=False))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    summarize(parser.parse_args().out)
