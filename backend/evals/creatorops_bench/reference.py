"""Independent references. No use of the agent query builder, analytics engine or guards."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import date, timedelta

from evals.creatorops_bench.runtime import OUT, Row, cases, readonly, save

# Only these predeclared expressions can become SQL. No output from the model is SQL input.
EXPRESSIONS = {
    "plays": "SUM(play_cnt)",
    "new_follows": "SUM(follow_cnt)",
    "likes": "SUM(like_cnt)",
    "valid_plays": "SUM(valid_play_cnt)",
    "comments": "SUM(comment_cnt)",
    "shares": "SUM(share_cnt)",
    "shows": "SUM(show_cnt)",
    "collects": "SUM(collect_cnt)",
    "cancel_follows": "SUM(cancel_follow_cnt)",
    "net_follows": "SUM(follow_cnt)-SUM(cancel_follow_cnt)",
    "follows_per_1000_plays": "1000.0*SUM(follow_cnt)/NULLIF(SUM(play_cnt),0)",
    "completion_rate": "1.0*SUM(complete_play_cnt)/NULLIF(SUM(play_cnt),0)",
    "like_rate": "1.0*SUM(like_cnt)/NULLIF(SUM(play_cnt),0)",
}


def analytics(db: sqlite3.Connection, creator: str, turn: Row) -> Row:
    author = int(creator.removeprefix("kr_author_"))
    start = date.fromisoformat(turn["start"])
    end = date.fromisoformat(turn["end"])
    excluded = list(map(int, turn.get("exclude", [])))
    where = " WHERE d.author_id=? AND d.metric_date BETWEEN ? AND ?"
    if excluded:
        where += " AND d.video_id NOT IN (" + ",".join("?" for _ in excluded) + ")"
    expr = EXPRESSIONS[turn["metric"]]

    def period(a: date, b: date) -> Row:
        params = [author, a.isoformat(), b.isoformat(), *excluded]
        value, n = db.execute(
            f"SELECT {expr},COUNT(DISTINCT d.video_id) FROM kr_video_daily_metrics d" + where,
            params,
        ).fetchone()
        if value is None or not n:
            raise ValueError(f"No data for {creator} {a} {b}")
        return dict(start_date=a.isoformat(), end_date=b.isoformat(), value=value, videos=n)

    current = period(start, end)
    result: Row = {"current": current}
    if not turn.get("compare"):
        return result
    previous_start = start - (end - start) - timedelta(days=1)
    previous = period(previous_start, start - timedelta(days=1))
    result.update(previous=previous, delta_pct=100 * (current["value"] / previous["value"] - 1))
    if turn.get("decompose"):
        # Kitagawa midpoint decomposition, explicitly center mix for entry/exit.
        def groups(window: Row) -> dict[str, tuple[float, float]]:
            rows = db.execute(
                """SELECT v.first_level_category_name, SUM(d.play_cnt) AS plays,
                            SUM(d.follow_cnt) AS follows FROM kr_video_daily_metrics d
                            JOIN kr_videos v ON d.video_id=v.video_id """
                + where
                + """
                            GROUP BY v.first_level_category_name HAVING SUM(d.play_cnt)>0""",
                [author, window["start_date"], window["end_date"], *excluded],
            ).fetchall()
            volume = sum(r[1] for r in rows)
            return {r[0]: (r[1] / volume, r[2] * 1000 / r[1]) for r in rows}

        before, after = groups(previous), groups(current)
        midpoint = (current["value"] + previous["value"]) / 2
        within = mix = other = 0.0
        for key in sorted(before.keys() | after.keys()):
            w0, r0 = before.get(key, (0.0, midpoint))
            w1, r1 = after.get(key, (0.0, midpoint))
            if w0 and w1:
                within += (w0 + w1) * (r1 - r0) / 2
                mix += (w1 - w0) * ((r0 + r1) / 2 - midpoint)
            else:
                other += w1 * (r1 - midpoint) - w0 * (r0 - midpoint)
        if abs(within + mix + other - current["value"] + previous["value"]) > 1e-8:
            raise ValueError("Decomposition does not reconcile")
        result.update(within=within, mix=mix, entry_exit=other)
    return result


def eligibility(db: sqlite3.Connection, creator: str, anchor: str, rule: str) -> Row:
    follower, verified = db.execute(
        "SELECT follower_count,is_real_name_verified FROM creators WHERE creator_id=?", [creator]
    ).fetchone()
    views, expiry = db.execute(
        """SELECT COALESCE(SUM(views),0),
        COALESCE(SUM(views) FILTER (WHERE metric_date<=date(?,'-27 days')),0)
        FROM video_daily_metrics JOIN platform_videos USING(video_id,creator_id)
        WHERE creator_id=? AND is_original=1 AND visibility='public'
        AND metric_date BETWEEN date(?,'-29 days') AND ?""",
        [anchor, creator, anchor, anchor],
    ).fetchone()
    uploads = db.execute(
        """SELECT COUNT(*) FROM platform_videos WHERE creator_id=? AND is_original=1
        AND visibility='public' AND publish_status='published' AND published_date BETWEEN date(?,'-29 days') AND ?""",
        [creator, anchor, anchor],
    ).fetchone()[0]
    violations = db.execute(
        """SELECT COUNT(*) FROM creator_account_events WHERE creator_id=?
        AND status='active' AND severity='high' AND event_type='violation_strike'
        AND date(occurred_at) BETWEEN date(?,'-89 days') AND ? AND (expires_at IS NULL OR expires_at>=?)""",
        [creator, anchor, anchor, anchor],
    ).fetchone()[0]
    values = dict(
        follower_count=follower,
        is_real_name_verified=bool(verified),
        rolling_30d_valid_views=views,
        rolling_30d_original_uploads=uploads,
        active_high_violations_90d=violations,
    )
    raw = db.execute(
        """SELECT criteria_json FROM platform_eligibility_rules WHERE rule_id=? AND status='current'
                   AND effective_from<=? AND (effective_to IS NULL OR effective_to>=?)""",
        [rule, anchor, anchor],
    ).fetchone()
    criteria = {}
    for criterion in json.loads(raw[0]):
        metric = criterion["metric"]
        actual = values[metric]
        threshold = criterion["threshold"]
        op = criterion["op"]
        if op not in {">=", "=="}:
            raise ValueError(f"Unsupported operator {op}")
        ok = actual >= threshold if op == ">=" else actual == threshold
        gap = abs(threshold - actual) if not ok and type(actual) is int else None
        criteria[metric] = dict(actual=actual, threshold=threshold, passed=ok, gap=gap)
    return dict(
        eligible=all(c["passed"] for c in criteria.values()), criteria=criteria, expiry=expiry
    )


def gold() -> dict[str, list[Row]]:
    tasks = {}
    with closing(readonly(0)) as p, closing(readonly(1)) as k:
        for case in cases():
            refs = []
            for t in case["turns"]:
                if "metric" in t:
                    ref = analytics(k, case["creator"], t)
                elif "rule" in t:
                    ref = eligibility(p, case["creator"], case["as_of"], t["rule"])
                else:
                    ref = {}
                refs.append(ref)
            tasks[case["id"]] = refs
    return tasks


if __name__ == "__main__":
    refs = gold()
    save(OUT.parent / "creatorops_bench_local" / "reference.json", refs)
    print(
        len(refs),
        "cases,",
        sum(bool(ref) for group in refs.values() for ref in group),
        "SQL checks",
    )
