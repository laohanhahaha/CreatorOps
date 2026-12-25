"""Study what changes when a creator can review only one work. No LLM calls."""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from statistics import mean, median
from typing import Any

from creator_ops.analytics import AnalyticsOperatorEngine
from creator_ops.data_sources import DataSourceRouter, KuaiRecRepository
from creator_ops.metrics import SafeQueryBuilder
from creator_ops.platform import PlatformRepository
from evals.creatorops_bench.runtime import readonly, save

from .cohort import SQL, cohort
from .live import OUT

WEEK = dict(type="absolute", start_date="2020-08-30", end_date="2020-09-05")


class FrozenDates(KuaiRecRepository):
    """Reuse the snapshot's date bounds only. The operator outputs are not cached here."""

    def __init__(self, conn):
        super().__init__(conn)
        self.window = super().get_date_bounds()

    def get_date_bounds(self, *, author_id=None):
        return self.window if author_id is None else super().get_date_bounds(author_id=author_id)


def summarize(audits) -> dict[str, Any]:
    def capture(key):
        shares = [row[key] / row["gross_loss"] for row in audits]
        return dict(
            macro_pct=100 * mean(shares),
            median_pct=100 * median(shares),
            volume_pct=100 * sum(r[key] for r in audits) / sum(r["gross_loss"] for r in audits),
        )

    return dict(
        authors=len(audits),
        different_current=sum(r["chosen"] != r["current_id"] for r in audits),
        different_previous=sum(r["chosen"] != r["previous_id"] for r in audits),
        no_current_loss=sum(r["current_loss"] == 0 for r in audits),
        current=capture("current_loss"),
        previous=capture("previous_loss"),
        contribution=capture("selected_loss"),
        incomplete_or_mismatch=sum(not r["verified"] for r in audits),
    )


def run(out):
    eligible, stats = cohort()
    stats.update(
        decline=sum(r["less"] > 0 for r in eligible),
        growth=sum(r["less"] < 0 for r in eligible),
        growth_falling_efficiency=sum(r["less"] < 0 and r["rate0"] > r["rate1"] for r in eligible),
        fall_rising_efficiency=sum(r["less"] > 0 and r["rate0"] < r["rate1"] for r in eligible),
    )
    videos = defaultdict(list)
    audits = []
    exclusions = []
    with closing(readonly(0)) as p, closing(readonly(1)) as db:
        for v in db.execute(SQL):
            videos[v["author_id"]].append(dict(v))
        router = DataSourceRouter(PlatformRepository(p), FrozenDates(db))
        eng = AnalyticsOperatorEngine(SafeQueryBuilder(router))
        for r in eligible:
            author = r["author"]
            ctx = router.resolve_creator(f"kr_author_{author}")
            group = videos[author]
            if r["unique_top"] and r["remaining"] >= 1000:
                payload, _, _ = eng.calculate_what_if(
                    dict(
                        scenario_type="exclude_outlier_impact",
                        time_range=WEEK,
                        metrics=["plays", "new_follows", "follows_per_1000_plays"],
                    ),
                    ctx,
                )
                info = payload["metric_comparison"]["follows_per_1000_plays"]
                before, after = info["with_all"], info["after_exclusion"]
                valid = (
                    int(payload["auto_selected_top_video"]) == r["top"]["video_id"]
                    and before == round(r["rate1"], 6)
                    and after == round(r["after"], 6)
                )
                # Reference uses integer cross-products, avoiding false reversals near zero.
                gap1 = r["p0"] * r["f1"] - r["p1"] * r["f0"]
                gap2 = r["p0"] * (r["f1"] - r["top"]["f1"]) - r["remaining"] * r["f0"]
                exclusions.append(
                    dict(
                        author=author,
                        video=r["top"]["video_id"],
                        previous=r["rate0"],
                        current=before,
                        after=after,
                        remaining_plays=r["remaining"],
                        min_follows=min(r["f0"], r["f1"] - r["top"]["f1"]),
                        reversal=gap1 * gap2 < 0,
                        verified=valid,
                    )
                )
            # All works must have every day, so launches and missing observations cannot look like declines.
            if not (
                r["less"] > 0
                and r["unique_loss"]
                and r["unique_top"]
                and all(v["days"] == 14 for v in group)
            ):
                continue
            first, second = sorted(group, key=lambda x: -x["p0"])[:2]
            if first["p0"] == second["p0"]:
                continue
            payload, _, _ = eng.analyze_contribution(
                dict(time_range=WEEK, metric="plays", dimension="video"), ctx
            )
            ca = payload["contribution_analysis"]
            selected = min(ca["top_contributors"], key=lambda x: x["delta"])
            # Untitled videos are rendered as 视频#123, titled videos as #123 <caption>.
            match = re.match(r"^(?:视频)?#(\d+)(?:\s|$)", selected["group"])
            chosen = int(match[1]) if match else None
            losses = {v["video_id"]: max(0, v["p0"] - v["p1"]) for v in group}
            current = r["top"]["video_id"]
            previous = first["video_id"]
            valid = (
                chosen == r["loss"]["video_id"]
                and -selected["delta"] == r["lost"]
                and ca["total_previous"] == r["p0"]
                and ca["total_current"] == r["p1"]
            )
            audits.append(
                dict(
                    author=author,
                    n=len(group),
                    gross_loss=sum(losses.values()),
                    chosen=chosen,
                    current_id=current,
                    previous_id=previous,
                    selected_loss=losses.get(chosen, 0),
                    current_loss=losses[current],
                    previous_loss=losses[previous],
                    verified=valid,
                )
            )
    subset = [r for r in exclusions if r["min_follows"] >= 10]
    result = dict(
        sample=stats,
        review=summarize(audits),
        head_removal=dict(
            authors=len(exclusions),
            reversal=sum(r["reversal"] for r in exclusions),
            min10_authors=len(subset),
            min10_reversal=sum(r["reversal"] for r in subset),
            mismatch=sum(not r["verified"] for r in exclusions),
        ),
    )
    save(out / "impact.json", result)
    save(out / "impact_detail.json", dict(reviews=audits, exclusions=exclusions))
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out)
