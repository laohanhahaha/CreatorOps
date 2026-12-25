"""Rebuild the audit from frozen retrieval and answer logs without calling either judge."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from statistics import mean

import numpy as np

from evals.creatorops_bench.runtime import Row, digest, load_rows, readonly, save
from evals.creatorops_business.ablation_stats import holm, randomization
from evals.report_m14 import review_digest
from evals.report_m15 import LABELS
from evals.run_m15 import M15_POLICIES

from . import judge, metrics, video
from .retrieve import ARMS, M13, M15, OUT, read

POLICIES = [p.name for p in M15_POLICIES]
PAIRS = [(i, i + 1) for i in range(5)] + [(0, 5)]


def export(path: Path, rows: list[Row]):
    def cell(x):
        if isinstance(x, (dict, list, tuple)):
            return json.dumps(x, ensure_ascii=False, separators=(",", ":"))
        if isinstance(x, str) and x.startswith(("=", "+", "-", "@")):
            return "'" + x
        return x

    path.parent.mkdir(exist_ok=True, parents=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: cell(v) for k, v in r.items()} for r in rows)


def paired(a, b, clusters=None, *, test=False, draws=10000) -> Row:
    """Difference is b minus a. Resample whole primary fact families in the paraphrase set."""
    if not a or len(a) != len(b) or (clusters is not None and len(clusters) != len(a)):
        raise ValueError("Unpaired values")
    d = [float(y) - float(x) for x, y in zip(a, b, strict=True)]
    grouped = defaultdict(list)
    for key, value in zip(clusters if clusters is not None else range(len(d)), d, strict=True):
        grouped[key].append(value)
    sums = np.array([sum(v) for v in grouped.values()])
    counts = np.array([len(v) for v in grouped.values()])
    rng = np.random.default_rng(620245)
    samples = []
    for i in range(0, draws, 500):
        ids = rng.integers(len(grouped), size=(min(draws - i, 500), len(grouped)))
        samples.extend(sums[ids].sum(axis=1) / counts[ids].sum(axis=1))
    lo, hi = np.quantile(samples, [0.025, 0.975])
    result = dict(
        n=len(d),
        clusters=len(grouped),
        before=mean(a),
        after=mean(b),
        delta=mean(d),
        low=float(lo),
        high=float(hi),
        up=sum(v > 0 for v in d),
        tie=d.count(0),
        down=sum(v < 0 for v in d),
    )
    if test:
        if not all(v.is_integer() for v in d) or len(grouped) != len(d):
            raise ValueError("Use only for per-question integer differences")
        result["p"] = randomization([int(v) for v in d])
    return result


def latencies(rows, field):
    values = np.array([r[field] for r in rows], dtype=float)
    if not values.size or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Missing or invalid duration")
    p50, p95 = np.percentile(values, [50, 95], method="linear")
    return dict(mean_ms=float(values.mean()), p50_ms=float(p50), p95_ms=float(p95))


def latency_impact(before: list[Row], after: list[Row], draws=10000):
    """Keep both observations of a question together when resampling quantiles."""
    if not before or [r["id"] for r in before] != [r["id"] for r in after]:
        raise ValueError("Unpaired latency samples")
    groups = ("all", "single", "compound", "condition", "unknown", "no_fallback", "no_retry")
    for group in groups:
        pairs = [
            (x["latency_ms"], y["latency_ms"])
            for x, y in zip(before, after, strict=True)
            if group in ("all", x["group"])
            or (group == "no_fallback" and not (x["fallback"] or y["fallback"]))
            or (group == "no_retry" and not (x["retries"] or y["retries"]))
        ]
        if not pairs:
            continue
        a, b = np.asarray(pairs, dtype=float).T
        n = len(a)
        ids = np.random.default_rng(620245).integers(n, size=(draws, n))
        for stat in ("mean", "p50", "p95") if group == "all" else ("mean",):

            def measure(v, stat=stat):
                if stat == "mean":
                    return np.mean(v, axis=-1)
                return np.percentile(v, int(stat[1:]), axis=-1, method="linear")

            x, y = float(measure(a)), float(measure(b))
            lo, hi = np.percentile(measure(b[ids]) - measure(a[ids]), [2.5, 97.5])
            yield dict(
                before_arm=LABELS[0],
                after_arm=LABELS[-1],
                scope=group,
                statistic=stat,
                n=n,
                before_ms=x,
                after_ms=y,
                delta_ms=y - x,
                change_pct=100 * (y / x - 1) if x else None,
                low_ms=float(lo),
                high_ms=float(hi),
                faster=int((b < a).sum()),
                tied=int((b == a).sum()),
                slower=int((b > a).sum()),
            )


def rank_summary(pos):
    return dict(
        answerable=len(pos),
        hit1=sum(r["hit1"] for r in pos),
        hit3=sum(r["hit3"] for r in pos),
        hit5=sum(r["hit5"] for r in pos),
        mrr5=mean(r["rr5"] for r in pos),
        recall5=mean(r["recall5"] for r in pos),
        ndcg5=mean(r["ndcg5"] for r in pos),
        all5=sum(r["all5"] for r in pos),
        compound_all=sum(r["all5"] for r in pos if len(r["gold"]) > 1),
        compound_n=sum(len(r["gold"]) > 1 for r in pos),
        gold_hits=sum(r["hits"] for r in pos),
        gold_total=sum(len(r["gold"]) for r in pos),
    )


def retrieval_summary(rows):
    pos = [r for r in rows if r["gold"]]
    neg = [r for r in rows if not r["gold"]]
    returned = sum(len(r["parents"]) for r in pos)
    return dict(
        n=len(rows),
        **rank_summary(pos),
        returned_on_answerable=returned,
        labeled_share=sum(r["hits"] for r in pos) / returned if returned else None,
        complete_gate=sum(r["complete_and_gate"] for r in pos),
        blocked_answerable=sum(not r["gate"] for r in pos),
        blocked_complete=sum(r["all5"] and not r["gate"] for r in pos),
        unanswerable=len(neg),
        false_accept=sum(r["gate"] for r in neg),
        outside=sum(bool(r["outside"]) for r in rows),
        outside_first=sum(bool(r["parents"]) and r["parents"][0] in r["outside"] for r in rows),
        mean_pairs=mean(r["pairs"] for r in rows),
        mean_returned=mean(len(r["parents"]) for r in rows),
        expanded=sum(r["expanded"] for r in rows),
        retried=sum(r["retried"] for r in rows),
        **latencies(rows, "ms"),
    )


def retrieval_diffs(rows):
    by_arm = {arm: {r["id"]: r for r in rows if r["arm"] == arm} for arm in ARMS}
    for a, b in [
        ("bm25", "dense"),
        ("bm25", "rrf"),
        ("dense", "rrf"),
        ("rrf_unscoped", "rrf"),
        ("rrf", "rank30"),
        ("rank30", "fixed30"),
        ("fixed30", "fixed8"),
        ("fixed8", "expand"),
        ("expand", "full"),
        ("fixed30", "full"),
        ("bm25", "full"),
    ]:
        for metric in (
            "hit1",
            "rr5",
            "recall5",
            "ndcg5",
            "all5",
            "complete_and_gate",
            "false_accept",
            "outside",
        ):
            keys = sorted(
                k
                for k, r in by_arm[a].items()
                if metric == "outside" or bool(r["gold"]) != (metric == "false_accept")
            )

            def get(arm, keys=keys, metric=metric):
                rs = [by_arm[arm][k] for k in keys]
                if metric == "outside":
                    return [bool(r["outside"]) for r in rs]
                return [r["gate" if metric == "false_accept" else metric] for r in rs]

            x, y = get(a), get(b)
            yield dict(
                before_arm=a,
                after_arm=b,
                metric=metric,
                **paired(x, y, [by_arm[a][k]["family"] for k in keys]),
                gained_ids=[k for k, u, v in zip(keys, x, y, strict=True) if v > u],
                lost_ids=[k for k, u, v in zip(keys, x, y, strict=True) if v < u],
            )


def agent_summary(rows):
    pos = [r for r in rows if r["gold"]]
    neg = [r for r in rows if not r["gold"]]
    tests = [r for r in pos if r["auto_pass"] is not None]
    submitted = sum(r["final_count"] for r in pos)
    checks = [eq for r in tests for eq in r["equations"]]
    return dict(
        n=len(rows),
        **rank_summary(pos),
        union_all=sum(r["union_all"] for r in pos),
        final_all=sum(r["final_all"] for r in pos),
        final_hits=sum(r["final_hits"] for r in pos),
        submitted_parents=submitted,
        labeled_share=sum(r["final_hits"] for r in pos) / submitted if submitted else None,
        final_lost_after_union=sum(r["union_all"] and not r["final_all"] for r in pos),
        final_missing_after_first=sum(r["all5"] and not r["final_all"] for r in pos),
        final_recovered=sum(not r["all5"] and r["final_all"] for r in pos),
        auto_pass=sum(r["auto_pass"] for r in tests) if tests else None,
        pattern_pass=sum(not r["patterns_missing"] and not r["fallback"] for r in tests)
        if tests
        else None,
        conditions=sum(bool(r["condition"]) for r in tests),
        condition_flags=sum(bool(r["condition"] and r["condition"]["error"]) for r in tests),
        explicit_equations=len(checks),
        equation_errors=sum(not eq["ok"] for eq in checks),
        unanswerable=len(neg),
        negative_gate_any=sum(r["gate_any"] for r in neg),
        negative_refusal_marker=sum(r["refusal"]["marker"] for r in neg),
        negative_field_flags=sum(bool(r["refusal"]["field_warning"]) for r in neg),
        negative_fallback=sum(r["fallback"] for r in neg),
        fallbacks=sum(r["fallback"] for r in rows),
        inline_rows=sum(bool(r["inline"]) for r in rows),
        inline_not_submitted=sum(bool(r["unsubmitted"]) for r in rows),
        inline_unresolved=sum(bool(r["unresolved"]) for r in rows),
        outside=sum(bool(r["outside"]) for r in rows),
        **{
            k: sum(r[k] for r in rows)
            for k in ["searches", "pairs", "tokens", "requests", "retries"]
        },
        **latencies(rows, "latency_ms"),
    )


def reference_check(items):
    """Compare automatic checks with archived reviews only after producing predictions."""
    refs = read(M15 / "reviews.json")
    raw = {(r["policy"], r["id"]): r for r in load_rows(M15 / "paired.jsonl")}
    counters = defaultdict(Counter)
    deviations = []
    for r in items:
        key = r["policy"] + "/" + r["id"]
        obs = raw[r["policy"], r["id"]]
        rev = refs[key]
        if rev["digest"] != review_digest(obs):
            raise ValueError("Different reviewed answer")
        if r["gold"]:
            # Compare the same coverage + inline scope requirements on both sides.
            ok = (
                rev["label"] == "answered"
                and r["final_all"]
                and not r["unsubmitted"]
                and not r["outside"]
            )
            checks = [("body_and_citation", r["auto_pass"], ok)]
            if r["condition"]:
                checks.append(
                    ("condition", not r["condition"]["error"], rev["label"] == "answered")
                )
        else:
            checks = [("refusal_marker", r["refusal"]["marker"], rev["label"] == "abstained")]
        for name, predicted, label in checks:
            counters[name][f"auto_{int(predicted)}_review_{int(label)}"] += 1
            if predicted != label:
                deviations.append(
                    dict(
                        task=key,
                        metric=name,
                        predicted=predicted,
                        label=label,
                        reason=rev["reason"],
                    )
                )
    return dict(counts=dict(counters), mismatches=deviations)


def automated(out):
    with closing(readonly(0)) as db:
        lookup, rules = metrics.catalog(db)
        traces = list(metrics.trace_scores(out, lookup))
        agent = metrics.agents(lookup, rules)
    retrieval = []
    changes = []
    for split in ("m13", "m15"):
        selected = [r for r in traces if r["split"] == split]
        for a in ARMS:
            retrieval.append(
                dict(
                    split=split, arm=a, **retrieval_summary([r for r in selected if r["arm"] == a])
                )
            )
        changes.extend(dict(split=split, **s) for s in retrieval_diffs(selected))
    arms = [r for r in agent if r["split"] == "m15"]
    initial = [r for r in agent if r["split"] == "m14"]
    by_policy = {p: [r for r in arms if r["policy"] == p] for p in POLICIES}
    timing = list(latency_impact(by_policy[POLICIES[0]], by_policy[POLICIES[-1]]))
    answers = [dict(split="m14", arm="M14", **agent_summary(initial))]
    answers.extend(
        dict(split="m15", arm=label, **agent_summary(by_policy[p]))
        for label, p in zip(LABELS, POLICIES, strict=True)
    )
    comparisons = []
    for i, j in PAIRS:
        a, b = by_policy[POLICIES[i]], by_policy[POLICIES[j]]
        if [r["id"] for r in a] != [r["id"] for r in b]:
            raise ValueError("Unpaired policy rows")
        for k in ["all5", "final_all", "auto_pass", "searches", "pairs", "tokens", "gate_any"]:
            pairs = [
                (x, y)
                for x, y in zip(a, b, strict=True)
                if x[k] is not None and (k != "gate_any" or not x["gold"])
            ]
            comparisons.append(
                dict(
                    before_arm=LABELS[i],
                    after_arm=LABELS[j],
                    metric=k,
                    **paired([x[k] for x, y in pairs], [y[k] for x, y in pairs]),
                    gained_ids=[x["id"] for x, y in pairs if y[k] > x[k]],
                    lost_ids=[x["id"] for x, y in pairs if y[k] < x[k]],
                )
            )
    legacy = {(r["id"], r["arm"]): r for r in load_rows(M13 / "retrieval.jsonl")}
    if len(legacy) != 600:
        raise ValueError("Incomplete historic Milvus run")
    comparison = {}
    for name, old in [("fixed30", "fixed30"), ("full", "adaptive")]:
        same = [r for r in traces if r["arm"] == name and r["split"] == "m13"]
        comparison[name] = [
            r["id"]
            for r in same
            if (r["parents"], r["gate"])
            != (legacy[r["id"], old]["parents"], legacy[r["id"], old]["accepted"])
        ]
    for name, data in [
        ("retrieval_checks", traces),
        ("retrieval_summary", retrieval),
        ("retrieval_pairs", changes),
        ("agent_checks", agent),
        ("agent_summary", answers),
        ("latency_pairs", timing),
        ("agent_pairs", comparisons),
    ]:
        export(out / (name + ".csv"), data)
    report = dict(
        retrieval=retrieval,
        agent=answers,
        latency=timing,
        milvus_order_or_gate_mismatch=comparison,
        reviewed=reference_check(arms),
        sources={"retrieval": digest(traces), "agent": digest(agent)},
    )
    save(out / "automatic.json", report)
    return arms


def joint_reviews(out, items):
    directory = out / "blind"
    docs = judge.materials()
    meta = judge.protocol(docs)
    if meta != read(directory / "judge_manifest.json"):
        raise ValueError("Unmatched blind inputs")
    sol = judge.checked(directory, "sol", meta, docs)
    carbon = judge.checked(directory, "carbon", meta, docs, complete=False)
    joined = []
    for r in items:
        k = r["id"] + "/" + r["policy"]
        joined.append(
            dict(
                **r,
                answer=docs[k]["匿名回答"],
                scope=docs[k]["范围"],
                gold_docs=docs[k]["标准依据"],
                first_ids=docs[k]["首轮材料"],
                refs=docs[k]["文段"],
                submitted_ids=docs[k]["最终提交的引用"],
                sol=sol[k],
                carbon=carbon.get(k),
            )
        )
    if len(joined) != len(docs) or len({(r["id"], r["policy"]) for r in joined}) != len(docs):
        raise ValueError("Bad review pairing")
    summaries = []
    by_task = []
    for i, p in enumerate(POLICIES):
        for scope in ("all", "answerable", "single", "compound", "condition", "unknown"):
            selected = [
                r
                for r in joined
                if r["policy"] == p
                and (scope == "all" or (scope == "answerable" and r["gold"]) or r["group"] == scope)
            ]
            if scope not in ("all", "answerable"):
                pos = scope != "unknown"
                by_task.append(
                    dict(
                        arm=LABELS[i],
                        group=scope,
                        n=len(selected),
                        first_all=sum(r["all5"] for r in selected) if pos else None,
                        final_all=sum(r["final_all"] for r in selected) if pos else None,
                        auto_pass=sum(r["auto_pass"] for r in selected) if pos else None,
                        gate_any=sum(r["gate_any"] for r in selected) if not pos else None,
                        refusal_marker=sum(r["refusal"]["marker"] for r in selected)
                        if not pos
                        else None,
                        sol_overall=mean(r["sol"]["overall"] for r in selected),
                        **latencies(selected, "latency_ms"),
                    )
                )
            for k in judge.AXES:
                v = [r["sol"][k] for r in selected if r["sol"][k] is not None]
                summaries.append(
                    dict(
                        arm=LABELS[i], scope=scope, axis=k, n=len(v), average=mean(v) if v else None
                    )
                )
    diffs = []
    for i, j in PAIRS:
        ids = sorted({k.split("/")[0] for k in sol})
        for k in judge.AXES:
            scores = [(sol[q + "/" + POLICIES[i]][k], sol[q + "/" + POLICIES[j]][k]) for q in ids]
            a, b = zip(*[(x, y) for x, y in scores if x is not None and y is not None], strict=True)
            diffs.append(
                dict(before_arm=LABELS[i], after_arm=LABELS[j], metric=k, **paired(a, b, test=True))
            )
    for keys in [("overall",), judge.AXES[1:]]:
        indices = [i for i, r in enumerate(diffs) if r["metric"] in keys]
        corrected = holm({i: diffs[i]["p"] for i in indices})
        for i in indices:
            diffs[i]["holm"] = corrected[i]
    cross = []
    for k in judge.AXES:
        common = [
            (v[k], sol[label][k])
            for label, v in carbon.items()
            if v[k] is not None and sol[label][k] is not None
        ]
        if not common:
            continue
        x, y = zip(*common, strict=True)
        cross.append(
            dict(
                axis=k,
                n=len(common),
                carbon=mean(x),
                sol=mean(y),
                mad=mean(abs(a - b) for a, b in common),
                pearson=float(np.corrcoef(x, y)[0, 1])
                if len(set(x)) > 1 and len(set(y)) > 1
                else None,
                within_10=sum(abs(a - b) <= 10 for a, b in common),
            )
        )
    flattened = []
    for r in joined:
        c = r["carbon"] or {}
        flattened.append(
            dict(
                id=r["id"],
                group=r["group"],
                arm=LABELS[POLICIES.index(r["policy"])],
                question=r["query"],
                latency_ms=r["latency_ms"],
                tokens=r["tokens"],
                auto_pass=r["auto_pass"],
                first_all=r["all5"],
                final_all=r["final_all"],
                missing=r["final_missing"],
                absent_ids=r["unsubmitted"],
                pattern_missing=r["patterns_missing"],
                condition=r["condition"],
                arithmetic=r["equations"],
                refusal=r["refusal"],
                fallback=r["fallback"],
                **{"sol_" + k: v for k, v in r["sol"].items()},
                **{"carbon_" + k: v for k, v in c.items()},
                judge_gap=abs(r["sol"]["overall"] - c["overall"]) if c else None,
            )
        )
    for name, rows in [
        ("by_task", by_task),
        ("sol_summary", summaries),
        ("sol_pairs", diffs),
        ("cross", cross),
        ("combined", flattened),
    ]:
        export(directory / (name + ".csv"), rows)
    stats = dict(
        sol=len(sol),
        carbon=len(carbon),
        carbon_questions=len({k.split("/")[0] for k in carbon}),
        carbon_by_policy=Counter(k.split("/")[1] for k in carbon),
        summary=summaries,
        by_task=by_task,
        diffs=diffs,
        cross=cross,
        retries=[
            r["batch"]
            for r in load_rows(directory / "sol.jsonl")
            if "ratings" in r and "format_reminder" in r
        ],
    )
    save(directory / "summary.json", stats)
    return joined, stats


def video_checks(directory):
    """Validate the archived rankings and return per-query results without writing files."""
    texts, fields, queries, eligible = video.corpus()
    meta = read(directory / "manifest.json")
    if (
        meta["corpus"] != digest([texts, fields])
        or meta["queries"] != digest(queries)
        or (meta["documents"], meta["eligible"], meta["n"]) != (len(texts), eligible, len(queries))
        or meta["arms"] != list(video.ARMS)
        or (meta["rrf_k"], meta["recall_k"], meta["rerank_k"]) != (60, 50, 20)
        or len(queries) != len({q["author"] for q in queries})
        or len(queries) != len({q["id"] for q in queries})
    ):
        raise ValueError("Changed video corpus or author sample")
    scores = []
    for q, c, r in zip(
        queries,
        read(directory / "candidates.json"),
        load_rows(directory / "rerank.jsonl"),
        strict=True,
    ):
        if (
            q["id"] != c["id"]
            or q["id"] != r["id"]
            or len(c["dense"]) != min(50, len(texts))
            or max(len(c["bm25"]), len(c["bigram"])) > 50
            or sorted(r["rerank"]) != sorted(c["rrf"][:20])
            or len(r["scores"]) != len(r["rerank"])
            or not all(np.isfinite(v) for v in r["scores"])
            or r["scores"] != sorted(r["scores"], reverse=True)
        ):
            raise ValueError("Unpaired rerank candidates")
        if (
            video.fuse(c["dense"], c["bm25"]) != c["rrf"]
            or video.fuse(c["dense"], c["bigram"]) != c["rrf_bigram"]
        ):
            raise ValueError("Changed RRF ranking")
        for arm in video.ARMS:
            ranked = r[arm] if arm == "rerank" else c[arm]
            if len(set(ranked)) != len(ranked) or any(i not in texts for i in ranked):
                raise ValueError("Invalid video id")
            rank = ranked.index(q["id"]) + 1 if q["id"] in ranked else 0
            scores.append(
                dict(
                    id=q["id"],
                    author=q["author"],
                    overlap=q["overlap"],
                    arm=arm,
                    rank=rank or None,
                    candidates=len(ranked),
                    hit1=rank == 1,
                    hit5=0 < rank <= 5,
                    hit10=0 < rank <= 10,
                    hit20=0 < rank <= 20,
                    rr10=1 / rank if 0 < rank <= 10 else 0,
                )
            )
    return scores, len(queries), len(texts)


def video_scores(directory):
    scores, n, corpus_size = video_checks(directory)
    data = {a: [r for r in scores if r["arm"] == a] for a in video.ARMS}
    summary = []
    for subset in ("all", "shared_term", "no_shared_term"):
        for arm, rows in data.items():
            group = [
                r for r in rows if subset == "all" or r["overlap"] == (subset == "shared_term")
            ]
            summary.append(
                dict(
                    subset=subset,
                    arm=arm,
                    n=len(group),
                    empty=sum(not r["candidates"] for r in group),
                    **{k: sum(r[k] for r in group) for k in ["hit1", "hit5", "hit10", "hit20"]},
                    mrr10=mean(r["rr10"] for r in group),
                )
            )
    differences = []
    for a, b in [
        ("bm25", "bigram"),
        ("bm25", "dense"),
        ("dense", "rrf"),
        ("rrf", "rrf_bigram"),
        ("dense", "rrf_bigram"),
        ("rrf", "rerank"),
    ]:
        differences.append(
            dict(
                before_arm=a,
                after_arm=b,
                metric="hit10",
                **paired([r["hit10"] for r in data[a]], [r["hit10"] for r in data[b]], test=True),
            )
        )
    p = holm({i: r["p"] for i, r in enumerate(differences)})
    for i, r in enumerate(differences):
        r["holm"] = p[i]
    for name, rows in [("checks", scores), ("summary", summary), ("pairs", differences)]:
        export(directory / (name + ".csv"), rows)
    result = dict(summary=summary, pairs=differences, n=n, corpus=corpus_size)
    save(directory / "metrics.json", result)
    return result


def explorer(out: Path, joined, stats, videos):
    """Embed only the audit data in one offline page. Answers are untrusted text."""
    data = dict(
        labels=LABELS,
        policies=POLICIES,
        records=joined,
        auto=read(out / "automatic.json"),
        stats=stats,
        videos=videos,
    )
    template = Path(__file__).with_name("explorer.html").read_text(encoding="utf8")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    (out / "index.html").write_text(
        template.replace("__REPORT_DATA__", payload.replace("<", r"\u003c")), encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--automatic-only", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    items = automated(args.out)
    print("M15 automatic", len(items), "answers")
    v = None
    if not args.no_video:
        v = video_scores(args.out / "video")
        print("Video", v["n"], "authors")
    if not args.automatic_only:
        joined, stats = joint_reviews(args.out, items)
        print("Sol", stats["sol"], "Carbon", stats["carbon"])
        explorer(args.out, joined, stats, v)
