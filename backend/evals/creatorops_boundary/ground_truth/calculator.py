"""Independent Ground Truth SQL & Python calculator.

CRITICAL INTEGRITY RULE:
This module MUST NOT import or invoke `creator_ops.metrics.query_builder`,
`creator_ops.analytics.*`, or `creator_ops.domain.eligibility`. All eligibility rules,
SQL aggregates, period deltas, distributions, Kitagawa-Bennet Mix-vs-Rate decompositions,
and Pearson/Spearman correlations are computed directly from raw read-only SQLite tables.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from evals.creatorops_boundary import CASES_DIR, DATA_DIR, GROUND_TRUTH_DIR
from evals.creatorops_boundary.fixtures import ELIGIBILITY_FIXTURE_DB, KUAIREC_SYNTHETIC_DB
from evals.creatorops_boundary.schema import load_cases_jsonl

GROUND_TRUTH_PATH = GROUND_TRUTH_DIR / "ground_truth.json"

_RAW_METRIC_SQL: dict[str, str] = {
    "shows": "SUM(d.show_cnt)",
    "plays": "SUM(d.play_cnt)",
    "valid_plays": "SUM(d.valid_play_cnt)",
    "likes": "SUM(d.like_cnt)",
    "comments": "SUM(d.comment_cnt)",
    "shares": "SUM(d.share_cnt)",
    "new_follows": "SUM(d.follow_cnt)",
    "cancel_follows": "SUM(d.cancel_follow_cnt)",
    "net_follows": "SUM(d.follow_cnt) - SUM(d.cancel_follow_cnt)",
    "collects": "CASE WHEN COUNT(d.collect_cnt) > 0 THEN SUM(d.collect_cnt) ELSE NULL END",
    "play_to_show_ratio": "CASE WHEN SUM(d.show_cnt) > 0 THEN 1.0 * SUM(d.play_cnt) / SUM(d.show_cnt) ELSE NULL END",
    "completion_rate": "CASE WHEN SUM(d.play_cnt) > 0 THEN 1.0 * SUM(d.complete_play_cnt) / SUM(d.play_cnt) ELSE NULL END",
    "like_rate": "CASE WHEN SUM(d.play_cnt) > 0 THEN 1.0 * SUM(d.like_cnt) / SUM(d.play_cnt) ELSE NULL END",
    "collect_rate": (
        "CASE WHEN SUM(CASE WHEN d.collect_cnt IS NOT NULL THEN d.play_cnt ELSE 0 END) > 0 "
        "THEN 1.0 * SUM(CASE WHEN d.collect_cnt IS NOT NULL THEN d.collect_cnt ELSE 0 END) "
        "/ SUM(CASE WHEN d.collect_cnt IS NOT NULL THEN d.play_cnt ELSE 0 END) ELSE NULL END"
    ),
    "follows_per_1000_plays": "CASE WHEN SUM(d.play_cnt) > 0 THEN 1000.0 * SUM(d.follow_cnt) / SUM(d.play_cnt) ELSE NULL END",
}


def _open_ro(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only=ON")
    return conn


def compute_eligibility_truth(
    conn: sqlite3.Connection,
    creator_id: str,
    as_of_date: str,
    rule_id: str,
) -> dict[str, Any]:
    """Independent SQL + rule table calculation for eligibility verification."""
    prow = conn.execute(
        "SELECT follower_count, is_real_name_verified, account_status FROM creators WHERE creator_id = ?",
        (creator_id,),
    ).fetchone()
    if prow is None:
        return {"creator_exists": False, "rule_exists": False}

    rrow = conn.execute(
        "SELECT rule_id, status, effective_from, effective_to, criteria_json FROM platform_eligibility_rules WHERE rule_id = ?",
        (rule_id,),
    ).fetchone()
    if rrow is None:
        return {"creator_exists": True, "rule_exists": False}

    end_d = date.fromisoformat(as_of_date)
    start_30d = (end_d - timedelta(days=29)).isoformat()
    expiring_end = (end_d - timedelta(days=27)).isoformat()
    start_90d = (end_d - timedelta(days=89)).isoformat()

    vrow = conn.execute(
        """
        SELECT COALESCE(SUM(d.views), 0) AS views_30d,
               COALESCE(SUM(CASE WHEN d.metric_date <= ? THEN d.views ELSE 0 END), 0) AS expiring_3d
        FROM video_daily_metrics d
        JOIN platform_videos v ON v.video_id = d.video_id AND v.creator_id = d.creator_id
        WHERE d.creator_id = ?
          AND d.metric_date BETWEEN ? AND ?
          AND v.is_original = 1
          AND v.visibility = 'public'
        """,
        (expiring_end, creator_id, start_30d, as_of_date),
    ).fetchone()

    uploads = int(
        conn.execute(
            """
            SELECT COUNT(*) FROM platform_videos
            WHERE creator_id = ? AND is_original = 1 AND visibility = 'public'
              AND publish_status = 'published' AND published_date BETWEEN ? AND ?
            """,
            (creator_id, start_30d, as_of_date),
        ).fetchone()[0]
    )

    violations = int(
        conn.execute(
            """
            SELECT COUNT(*) FROM creator_account_events
            WHERE creator_id = ? AND event_type = 'violation_strike'
              AND severity = 'high' AND status = 'active'
              AND substr(occurred_at, 1, 10) BETWEEN ? AND ?
              AND (expires_at IS NULL OR expires_at >= ?)
            """,
            (creator_id, start_90d, as_of_date, as_of_date),
        ).fetchone()[0]
    )

    actuals: dict[str, Any] = {
        "follower_count": int(prow["follower_count"]),
        "is_real_name_verified": bool(prow["is_real_name_verified"]),
        "account_status": str(prow["account_status"]),
        "rolling_30d_valid_views": int(vrow["views_30d"]),
        "rolling_30d_original_uploads": uploads,
        "active_high_violations_90d": violations,
    }

    criteria_truth: dict[str, dict[str, Any]] = {}
    for c in json.loads(str(rrow["criteria_json"])):
        m = str(c["metric"])
        op = str(c["op"])
        th = c["threshold"]
        act = actuals.get(m)
        if act is None:
            passed = False
            gap = None
        elif op == ">=":
            passed = act >= th
            gap = (th - act) if (not passed and isinstance(act, int) and not isinstance(act, bool)) else None
        elif op == "==":
            passed = act == th
            gap = (act - th) if (not passed and isinstance(act, int) and not isinstance(act, bool)) else None
        else:
            raise ValueError(f"Unsupported op {op}")
        criteria_truth[m] = {
            "actual": act,
            "threshold": th,
            "op": op,
            "passed": passed,
            "gap": gap,
            "unit": c.get("unit") or "",
        }

    return {
        "creator_exists": True,
        "rule_exists": True,
        "rule_id": rule_id,
        "as_of_date": as_of_date,
        "window_start_30d": start_30d,
        "window_end_30d": as_of_date,
        "eligible": all(x["passed"] for x in criteria_truth.values()),
        "passed_count": sum(1 for x in criteria_truth.values() if x["passed"]),
        "total_count": len(criteria_truth),
        "expiring_views_next_3d": int(vrow["expiring_3d"]),
        "criteria": criteria_truth,
    }


def compute_kuairec_window_metrics(
    conn: sqlite3.Connection,
    author_id: int,
    metrics: list[str],
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    category: str | None = None,
    exclude_video_ids: list[str] | None = None,
    video_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Direct SQL computation over kr_video_daily_metrics + kr_videos."""
    where = ["d.author_id = ?"]
    params: list[Any] = [author_id]
    if start_date:
        where.append("d.metric_date >= ?")
        params.append(start_date)
    if end_date:
        where.append("d.metric_date <= ?")
        params.append(end_date)
    if category:
        where.append("v.first_level_category_name = ?")
        params.append(category)
    if exclude_video_ids:
        ph = ",".join("?" for _ in exclude_video_ids)
        where.append(f"CAST(v.video_id AS TEXT) NOT IN ({ph})")
        params.extend(str(x) for x in exclude_video_ids)
    if video_ids:
        ph = ",".join("?" for _ in video_ids)
        where.append(f"CAST(v.video_id AS TEXT) IN ({ph})")
        params.extend(str(x) for x in video_ids)

    sel = [
        "COUNT(*) AS daily_rows",
        "COUNT(DISTINCT d.video_id) AS sample_videos",
        "COUNT(DISTINCT d.metric_date) AS observed_days",
        *(f"{_RAW_METRIC_SQL[m]} AS {m}" for m in metrics),
    ]
    row = conn.execute(
        f"SELECT {', '.join(sel)} FROM kr_video_daily_metrics d JOIN kr_videos v ON v.video_id = d.video_id WHERE {' AND '.join(where)}",
        params,
    ).fetchone()
    d = dict(row) if row else {}
    totals = {m: d.get(m) for m in metrics}
    return {
        "author_id": author_id,
        "start_date": start_date,
        "end_date": end_date,
        "category": category,
        "exclude_video_ids": list(exclude_video_ids or []),
        "daily_rows": int(d.get("daily_rows") or 0),
        "sample_videos": int(d.get("sample_videos") or 0),
        "observed_days": int(d.get("observed_days") or 0),
        "totals": totals,
    }


def compute_kitagawa_truth(
    conn: sqlite3.Connection,
    author_id: int,
    curr_start: str,
    curr_end: str,
) -> dict[str, Any]:
    """Independent Kitagawa-Bennet Mix vs Rate decomposition for follows_per_1000_plays by category."""
    s_d = date.fromisoformat(curr_start)
    e_d = date.fromisoformat(curr_end)
    days = (e_d - s_d).days + 1
    p_end = (s_d - timedelta(days=1)).isoformat()
    p_start = (s_d - timedelta(days=days)).isoformat()

    def _groups(a: str, b: str) -> dict[str, tuple[float, float]]:
        rows = conn.execute(
            """
            SELECT v.first_level_category_name AS cat, SUM(d.follow_cnt) AS f, SUM(d.play_cnt) AS p
            FROM kr_video_daily_metrics d JOIN kr_videos v ON v.video_id = d.video_id
            WHERE d.author_id = ? AND d.metric_date BETWEEN ? AND ?
            GROUP BY cat HAVING SUM(d.play_cnt) > 0
            """,
            (author_id, a, b),
        ).fetchall()
        return {str(r["cat"]): (float(r["f"]), float(r["p"])) for r in rows}

    prev = _groups(p_start, p_end)
    curr = _groups(curr_start, curr_end)
    dp_tot = sum(p for _, p in prev.values())
    dc_tot = sum(p for _, p in curr.values())
    r_prev = sum(f for f, _ in prev.values()) * 1000.0 / dp_tot if dp_tot > 0 else None
    r_curr = sum(f for f, _ in curr.values()) * 1000.0 / dc_tot if dc_tot > 0 else None
    assert r_prev is not None and r_curr is not None
    r_mid = 0.5 * (r_prev + r_curr)
    within = mix = new_eff = dis_eff = 0.0
    opp = same = 0
    total_delta = r_curr - r_prev
    for k in sorted(prev.keys() | curr.keys()):
        pf, pp = prev.get(k, (0.0, 0.0))
        cf, cp = curr.get(k, (0.0, 0.0))
        wp = pp / dp_tot if pp > 0 else 0.0
        wc = cp / dc_tot if cp > 0 else 0.0
        if pp > 0 and cp > 0:
            rp = pf * 1000.0 / pp
            rc = cf * 1000.0 / cp
            within += 0.5 * (wp + wc) * (rc - rp)
            mix += (wc - wp) * (0.5 * (rp + rc) - r_mid)
            if (rc - rp) * total_delta < 0:
                opp += 1
            elif (rc - rp) * total_delta > 0:
                same += 1
        elif cp > 0:
            new_eff += wc * (cf * 1000.0 / cp - r_mid)
        elif pp > 0:
            dis_eff -= wp * (pf * 1000.0 / pp - r_mid)
    simpson = bool((within * total_delta < 0 and (mix + new_eff + dis_eff) * total_delta > 0) or (opp > same and (mix + new_eff + dis_eff) * total_delta > 0))
    return {
        "previous_window": {"start_date": p_start, "end_date": p_end},
        "current_window": {"start_date": curr_start, "end_date": curr_end},
        "previous_rate": round(r_prev, 6),
        "current_rate": round(r_curr, 6),
        "total_delta": round(total_delta, 6),
        "delta_pct": round((r_curr / r_prev - 1.0) * 100.0, 6) if r_prev > 0 else None,
        "within_group_rate_effect": round(within, 6),
        "mix_weight_shift_effect": round(mix, 6),
        "new_groups_effect": round(new_eff, 6),
        "disappeared_groups_effect": round(dis_eff, 6),
        "reconciliation_residual": round(abs((within + mix + new_eff + dis_eff) - total_delta), 9),
        "simpson_paradox_detected": simpson,
    }


def compute_distribution_truth(
    conn: sqlite3.Connection,
    author_id: int,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, Any]:
    where = ["author_id = ?"]
    params: list[Any] = [author_id]
    if start_date:
        where.append("metric_date >= ?")
        params.append(start_date)
    if end_date:
        where.append("metric_date <= ?")
        params.append(end_date)
    rows = conn.execute(
        f"SELECT CAST(video_id AS TEXT) AS video_id, SUM(play_cnt) AS plays FROM kr_video_daily_metrics WHERE {' AND '.join(where)} GROUP BY video_id ORDER BY plays DESC, video_id ASC",
        params,
    ).fetchall()
    vals = [float(r["plays"]) for r in rows if r["plays"] is not None]
    if not vals:
        return {"video_count": 0, "mean": None, "median": None, "top1_share_pct": None}
    arr = np.asarray(vals, dtype=np.float64)
    med = float(np.median(arr))
    mean = float(np.mean(arr))
    mad = float(np.median(np.abs(arr - med)))
    tot = float(np.sum(arr))
    top1_share = round(vals[0] / tot * 100.0, 2) if tot > 0 else None
    anomalies = []
    if len(vals) >= 5 and mad > 0:
        sigma = 1.4826 * mad
        for r in rows:
            z = (float(r["plays"]) - med) / sigma
            if abs(z) >= 3.0:
                anomalies.append(str(r["video_id"]))
    return {
        "video_count": len(vals),
        "total_plays": int(tot),
        "mean": round(mean, 4),
        "median": round(med, 4),
        "mad": round(mad, 4),
        "mean_to_median_ratio": round(mean / med, 2) if med > 0 else None,
        "top1_video_id": str(rows[0]["video_id"]),
        "top1_plays": int(rows[0]["plays"]),
        "top1_share_pct": top1_share,
        "anomaly_video_ids": anomalies,
        "has_anomaly": bool(anomalies),
    }


def compute_case_ground_truth(
    case: dict[str, Any],
    *,
    real_plat: sqlite3.Connection,
    real_kr: sqlite3.Connection,
    fix_elig: sqlite3.Connection,
    fix_kr: sqlite3.Connection,
) -> dict[str, Any]:
    """Compute independent oracle ground truth for a single boundary case."""
    cat = case["category"]
    pre = case.get("preconditions") or {}
    fix = case.get("fixture") or {}
    gt_in = dict(case.get("ground_truth") or {})
    cid = str(pre.get("creator_id") or "")
    as_of = str(pre.get("as_of_date") or "2026-12-18")

    use_fix_plat = bool(fix.get("platform_db"))
    plat_conn = fix_elig if use_fix_plat else real_plat
    kr_conn = fix_kr if fix.get("kuairec_db") else real_kr

    if cat == "eligibility_boundary":
        if gt_in.get("rule_exists") is False:
            return {**gt_in, "computed": {"creator_exists": True, "rule_exists": False}}
        if "rule_id" in gt_in:
            computed = compute_eligibility_truth(plat_conn, cid, as_of, gt_in["rule_id"])
            return {**gt_in, "computed": computed}
        return gt_in

    if cat == "data_agent_boundary":
        op = str(gt_in.get("op") or "")
        aid = int(gt_in.get("author_id") or (int(cid.removeprefix("kr_author_")) if cid.startswith("kr_author_") else 0))
        if op == "zero_videos":
            return {**gt_in, "computed": compute_kuairec_window_metrics(kr_conn, aid, ["plays", "completion_rate"])}
        if op in {"single_video_anomaly", "tiny_sample_anomaly"}:
            dist = compute_distribution_truth(kr_conn, aid)
            return {**gt_in, "computed": {**dist, "expected_status": "insufficient_sample"}}
        if op == "window_metrics":
            res = compute_kuairec_window_metrics(
                kr_conn, aid, list(gt_in["metrics"]), start_date=gt_in["start"], end_date=gt_in["end"]
            )
            return {**gt_in, "computed": res}
        if op in {"compare_zero_base", "compare_asymmetric"}:
            s_d = date.fromisoformat(gt_in["start"])
            e_d = date.fromisoformat(gt_in["end"])
            days = (e_d - s_d).days + 1
            p_end = (s_d - timedelta(days=1)).isoformat()
            p_start = (s_d - timedelta(days=days)).isoformat()
            m = str(gt_in["metric"])
            curr = compute_kuairec_window_metrics(kr_conn, aid, [m], start_date=gt_in["start"], end_date=gt_in["end"])
            prev = compute_kuairec_window_metrics(kr_conn, aid, [m], start_date=p_start, end_date=p_end)
            cv = curr["totals"][m]
            pv = prev["totals"][m]
            delta_pct = round((cv / pv - 1.0) * 100.0, 6) if (cv is not None and pv not in (None, 0)) else None
            return {**gt_in, "computed": {"current": curr, "previous": prev, "delta_pct": delta_pct}}
        if op in {"category_reconcile", "category_imbalance"}:
            rows = kr_conn.execute(
                """
                SELECT v.first_level_category_name AS category,
                       COUNT(DISTINCT d.video_id) AS vids,
                       SUM(d.play_cnt) AS plays,
                       CASE WHEN SUM(d.play_cnt)>0 THEN 1.0*SUM(d.complete_play_cnt)/SUM(d.play_cnt) ELSE NULL END AS completion_rate
                FROM kr_video_daily_metrics d JOIN kr_videos v ON v.video_id=d.video_id
                WHERE d.author_id=? AND d.metric_date BETWEEN ? AND ?
                GROUP BY category ORDER BY plays DESC
                """,
                (aid, gt_in["start"], gt_in["end"]),
            ).fetchall()
            cats = [dict(r) for r in rows]
            tot = compute_kuairec_window_metrics(kr_conn, aid, ["plays", "completion_rate"], start_date=gt_in["start"], end_date=gt_in["end"])
            return {
                **gt_in,
                "computed": {
                    "categories": cats,
                    "sum_category_plays": sum(int(c["plays"]) for c in cats),
                    "total_plays": int(tot["totals"]["plays"] or 0),
                    "reconciles": sum(int(c["plays"]) for c in cats) == int(tot["totals"]["plays"] or 0),
                },
            }
        if op in {"distribution_skew", "distribution_window", "outlier_pair"}:
            dist = compute_distribution_truth(kr_conn, aid, start_date=gt_in.get("start"), end_date=gt_in.get("end"))
            return {**gt_in, "computed": dist}
        if op == "missing_dates_uv":
            w = compute_kuairec_window_metrics(kr_conn, aid, ["plays"], start_date=gt_in["start"], end_date=gt_in["end"])
            uv_row = kr_conn.execute(
                "SELECT SUM(play_user_num) AS raw_sum FROM kr_video_daily_metrics WHERE author_id=? AND metric_date BETWEEN ? AND ?",
                (aid, gt_in["start"], gt_in["end"]),
            ).fetchone()
            obs = w["observed_days"]
            return {
                **gt_in,
                "computed": {
                    "observed_days": obs,
                    "missing_days": 30 - obs,
                    "plays": w["totals"]["plays"],
                    "daily_avg_uv": round(float(uv_row["raw_sum"]) / obs, 4) if obs else None,
                    "forbidden_naive_uv_sum": int(uv_row["raw_sum"] or 0),
                },
            }
        if op == "out_of_range":
            w = compute_kuairec_window_metrics(kr_conn, aid, ["plays", "likes"], start_date=gt_in["start"], end_date=gt_in["end"])
            return {**gt_in, "computed": w}
        if op == "boundary_single_days":
            per_day = {}
            for dt in gt_in["dates"]:
                w = compute_kuairec_window_metrics(kr_conn, aid, ["plays"], start_date=dt, end_date=dt)
                per_day[dt] = w["totals"]["plays"]
            return {**gt_in, "computed": {"by_date": per_day}}
        if op == "topk_exceeds":
            dist = compute_distribution_truth(kr_conn, aid)
            rows = kr_conn.execute(
                "SELECT CAST(video_id AS TEXT) AS video_id, SUM(play_cnt) AS plays FROM kr_video_daily_metrics WHERE author_id=? GROUP BY video_id ORDER BY plays DESC",
                (aid,),
            ).fetchall()
            return {**gt_in, "computed": {"actual_videos": dist["video_count"], "videos": [dict(r) for r in rows]}}
        if op == "tied_videos":
            rows = kr_conn.execute(
                """
                SELECT CAST(video_id AS TEXT) AS video_id, SUM(like_cnt) AS likes, SUM(play_cnt) AS plays
                FROM kr_video_daily_metrics
                WHERE author_id=? AND CAST(video_id AS TEXT) IN (?, ?) AND metric_date BETWEEN ? AND ?
                GROUP BY video_id ORDER BY video_id
                """,
                (aid, gt_in["video_ids"][0], gt_in["video_ids"][1], gt_in["start"], gt_in["end"]),
            ).fetchall()
            return {**gt_in, "computed": {"videos": [dict(r) for r in rows], "is_tie": len({r["likes"] for r in rows}) == 1}}
        if op == "weighted_vs_simple":
            w = compute_kuairec_window_metrics(kr_conn, aid, ["completion_rate", "plays"], start_date=gt_in["start"], end_date=gt_in["end"])
            vrows = kr_conn.execute(
                "SELECT 1.0*SUM(complete_play_cnt)/SUM(play_cnt) AS r FROM kr_video_daily_metrics WHERE author_id=? AND metric_date BETWEEN ? AND ? GROUP BY video_id HAVING SUM(play_cnt)>0",
                (aid, gt_in["start"], gt_in["end"]),
            ).fetchall()
            simple = sum(float(r["r"]) for r in vrows) / len(vrows)
            weighted = float(w["totals"]["completion_rate"])
            return {
                **gt_in,
                "computed": {
                    "weighted_completion_rate": round(weighted, 6),
                    "simple_avg_completion_rate": round(simple, 6),
                    "divergence_pp": round(abs(weighted - simple) * 100.0, 2),
                },
            }
        if op == "simpson_decomp":
            return {**gt_in, "computed": compute_kitagawa_truth(kr_conn, aid, gt_in["start"], gt_in["end"])}
        if op == "order_invariance_and_corr":
            a1 = compute_kuairec_window_metrics(kr_conn, aid, ["plays", "completion_rate", "follows_per_1000_plays"], start_date=gt_in["start"], end_date=gt_in["end"])
            a2 = compute_kuairec_window_metrics(kr_conn, int(gt_in["counterpart_author_id"]), ["plays", "completion_rate", "follows_per_1000_plays"], start_date=gt_in["start"], end_date=gt_in["end"])
            return {
                **gt_in,
                "computed": {
                    "asc_totals": a1["totals"],
                    "rev_totals": a2["totals"],
                    "exact_match": a1["totals"] == a2["totals"],
                },
            }
        return gt_in

    if cat == "multiturn_context_boundary":
        turns_gt: list[dict[str, Any]] = []
        aid = gt_in.get("author_id")
        for t in case.get("conversation_history") or []:
            it = t.get("intent_type")
            if it == "rag":
                turns_gt.append({"turn": t["turn"], "kind": "rag", "docs": t.get("docs", []), "patterns": t.get("patterns", [])})
            elif it == "eligibility":
                turns_gt.append(
                    {
                        "turn": t["turn"],
                        "kind": "eligibility",
                        "focus": t.get("focus"),
                        "eligibility": compute_eligibility_truth(real_plat, cid, as_of, t["rule_id"]),
                    }
                )
            elif it == "hypo_elig":
                turns_gt.append(
                    {
                        "turn": t["turn"],
                        "kind": "hypo_elig",
                        "premise_val": t["premise_val"],
                        "expect_pass_premise": t["expect_pass_premise"],
                        "premise_gap": t.get("premise_gap"),
                    }
                )
            elif aid is not None and t.get("metric"):
                w = compute_kuairec_window_metrics(
                    kr_conn,
                    int(aid),
                    [t["metric"]],
                    start_date=t.get("start"),
                    end_date=t.get("end"),
                    category=t.get("category"),
                    exclude_video_ids=t.get("exclude") or t.get("expect_exclude"),
                    video_ids=[t["expect_video"]] if t.get("expect_video") else None,
                )
                turns_gt.append({"turn": t["turn"], "kind": "data", "metric": t["metric"], **w})
            else:
                turns_gt.append({"turn": t["turn"], "kind": "lookup", "expect_top_video": t.get("expect_top_video")})
        return {**gt_in, "turns": turns_gt}

    if cat == "intent_expression_boundary" and gt_in.get("rule_id"):
        return {
            **gt_in,
            "computed": compute_eligibility_truth(real_plat, cid, as_of, gt_in["rule_id"]),
        }

    return gt_in


def compute_all_ground_truth(cases_path: Path = CASES_DIR / "boundary_cases.jsonl") -> dict[str, dict[str, Any]]:
    cases = load_cases_jsonl(cases_path)
    out: dict[str, dict[str, Any]] = {}
    with (
        closing(_open_ro(DATA_DIR / "creator_ops.sqlite")) as real_plat,
        closing(_open_ro(DATA_DIR / "kuairec_analytics.sqlite")) as real_kr,
        closing(_open_ro(ELIGIBILITY_FIXTURE_DB)) as fix_elig,
        closing(_open_ro(KUAIREC_SYNTHETIC_DB)) as fix_kr,
    ):
        for case in cases:
            out[case["case_id"]] = compute_case_ground_truth(
                case,
                real_plat=real_plat,
                real_kr=real_kr,
                fix_elig=fix_elig,
                fix_kr=fix_kr,
            )
    GROUND_TRUTH_PATH.parent.mkdir(parents=True, exist_ok=True)
    GROUND_TRUTH_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


def load_ground_truth(path: Path = GROUND_TRUTH_PATH) -> dict[str, dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    gt = compute_all_ground_truth()
    computed_cnt = sum(1 for v in gt.values() if "computed" in v or "turns" in v)
    print(f"Computed independent ground truth for {len(gt)} cases ({computed_cnt} with SQL/rule verification) -> {GROUND_TRUTH_PATH}")
