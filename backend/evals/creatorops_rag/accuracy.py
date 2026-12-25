"""Recompute paired accuracy diagnostics from local, frozen runs. No model calls."""

from __future__ import annotations

from collections import Counter
from contextlib import closing

from evals import report_m15
from evals.creatorops_bench import challenge
from evals.creatorops_bench.challenge_set import ROOT
from evals.creatorops_bench.runtime import Row, load_rows, readonly
from evals.creatorops_business import ablation, direct_review
from evals.creatorops_business.ablation_stats import audit, interval

from . import metrics, report
from .retrieve import ARMS, M15, OUT, read


def classification(source, arm, positive, tp, fp, tn, fn):
    """A decision made without a positive prediction has undefined precision."""

    def ratio(k, n):
        return k / n if n else None

    n = tp + tn + fp + fn
    return dict(
        source=source,
        arm=arm,
        positive=positive,
        n=n,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        accuracy=ratio(tp + tn, n),
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, tp + fn),
        specificity=ratio(tn, tn + fp),
        f1=ratio(2 * tp, 2 * tp + fp + fn),
    )


def contrast(source, before, after, rows, metric, *, stratify=False, cluster=False) -> Row:
    """Rows are indexed within each arm. Only a shared missing value means inapplicable."""
    left, right = rows[before], rows[after]
    if left.keys() != right.keys():
        raise ValueError("Unpaired case IDs")
    ids, x, y, groups = [], [], [], []
    for key, a in left.items():
        b = right[key]
        if a.get("group") != b.get("group"):
            raise ValueError("Different group for the same question")
        if a[metric] is None and b[metric] is None:
            continue
        if not isinstance(a[metric], bool) or not isinstance(b[metric], bool):
            raise ValueError("Expected two boolean outcomes")
        ids.append(key)
        x.append(a[metric])
        y.append(b[metric])
        groups.append(a.get("group"))
    stats = report.paired(x, y, groups if cluster else None)
    if stratify:
        stats.update(interval([v - u for u, v in zip(x, y, strict=True)], groups))
    return dict(
        source=source,
        before_arm=before,
        after_arm=after,
        metric=metric,
        before_count=sum(x),
        after_count=sum(y),
        **stats,
        gained_ids=[k for k, u, v in zip(ids, x, y, strict=True) if v and not u],
        lost_ids=[k for k, u, v in zip(ids, x, y, strict=True) if u and not v],
    )


def platform(lookup, rules):
    cases = read(M15 / "cases.json")
    groups = report_m15.validate(
        cases, load_rows(M15 / "paired.jsonl"), read(M15 / "manifest.json")
    )
    reviews = read(M15 / "reviews.json")
    rows = {}
    for i, policy in enumerate(report.POLICIES):
        arm = rows[f"E{i}"] = {}
        for q in cases:
            r = groups[policy][q["id"]]
            auto = metrics.agent_score(q, r, lookup, rules)
            old = report_m15.extra_score(q, r)
            report_m15.finish_score(old, r, reviews[report_m15.key_of(r)])
            arm[q["id"]] = dict(
                group=q["group"],
                first_complete=auto["all5"],
                final_complete=auto["final_all"],
                auto_pass=auto["auto_pass"],
                reviewed_strict=old["strict"],
                reviewed_correct=old["label"] == "answered" if old["positive"] else None,
                reviewed_abstain=None if old["positive"] else old["label"] == "abstained",
            )
    for i, j in report.PAIRS:
        for name in (
            "first_complete",
            "final_complete",
            "auto_pass",
            "reviewed_correct",
            "reviewed_abstain",
            "reviewed_strict",
        ):
            yield contrast("platform", f"E{i}", f"E{j}", rows, name)


def gates(lookup, matrices):
    traces = list(metrics.trace_scores(OUT, lookup))
    for split in ("m13", "m15"):
        rows = {}
        for arm in ARMS:
            items = [r for r in traces if r["arm"] == arm and r["split"] == split]
            counts = Counter((bool(r["gold"]), r["gate"]) for r in items)
            matrices.append(
                classification(
                    split,
                    arm,
                    "answerable",
                    tp=counts[True, True],
                    fp=counts[False, True],
                    tn=counts[False, False],
                    fn=counts[True, False],
                )
            )
            rows[arm] = {
                r["id"]: dict(group=r["family"], gate_correct=bool(r["gold"]) == r["gate"])
                for r in sorted(items, key=lambda r: r["id"])
            }
        yield contrast(split, "fixed30", "full", rows, "gate_correct", cluster=split == "m13")


def verification(matrices):
    runs = {arm: read(ROOT / f"{arm}.json") for arm in ("before", "after")}
    if runs["before"]["fixture"] != challenge.read_pairs()["fingerprint"]:
        raise ValueError("Changed verifier examples")
    results = challenge.paired(runs["before"], runs["after"], "holdout")
    rows = {}
    for arm, run in runs.items():
        s = results[arm]
        n, fp, fn = s["pairs"], s["false_block"], s["missed"]
        matrices.append(classification("verifier", arm, "invalid_draft", n - fn, fp, n - fp, fn))
        rows[arm] = {}
        for r in run["results"]:
            if r["split"] == "holdout":
                ok = r["valid"]["outcome"] == "approved"
                blocked = r["invalid"]["outcome"] == "revise"
                rows[arm][r["id"]] = dict(
                    allow_valid=ok, block_invalid=blocked, both=ok and blocked
                )
    for k in ("allow_valid", "block_invalid", "both"):
        yield contrast("verifier", "before", "after", rows, k)


def business():
    manifest, raw, refs, _, _ = direct_review.load_inputs(ablation.DEST, direct_review.OUT)
    rows = {arm: {} for arm in ablation.ARMS}
    for job in manifest["jobs"]:
        key = job["id"]
        for arm in ablation.ARMS:
            a = audit(job, raw[f"{key}/{arm}"], refs[job["creator"]])
            rows[arm][key] = dict(
                group=job["task"],
                numbers_present=not a["missing"],
                target_id=a["named"] == a["expected"] if a["expected"] is not None else None,
                delivered=not (a["errors"] or a["fallback"]),
                clean=not (a["zero_usage"] or a["errors"] or a["upstream_error"]),
            )
    for arm in ablation.ARMS[1:]:
        for metric in ("numbers_present", "target_id", "delivered"):
            yield contrast("business", "full", arm, rows, metric, stratify=True)
    clean = [k for k in rows["full"] if rows["full"][k]["clean"] and rows["window"][k]["clean"]]
    subset = {arm: {k: rows[arm][k] for k in clean} for arm in ("full", "window")}
    for metric in ("numbers_present", "target_id", "delivered"):
        yield contrast("business_clean", "full", "window", subset, metric, stratify=True)


def videos():
    scores, _, _ = report.video_checks(OUT / "video")
    rows = {arm: {r["id"]: r for r in scores if r["arm"] == arm} for arm in ("rrf", "rrf_bigram")}
    for k in ("hit1", "hit5", "hit10"):
        yield contrast("video", "rrf", "rrf_bigram", rows, k)


if __name__ == "__main__":
    with closing(readonly(0)) as db:
        lookup, rules = metrics.catalog(db)
    matrices: list[Row] = []
    comparisons = [
        *platform(lookup, rules),
        *gates(lookup, matrices),
        *verification(matrices),
        *business(),
        *videos(),
    ]
    report.export(OUT / "accuracy_pairs.csv", comparisons)
    report.export(OUT / "classification.csv", matrices)
    print(len(comparisons), "paired comparisons,", len(matrices), "confusion matrices")
