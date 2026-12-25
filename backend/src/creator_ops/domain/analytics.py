"""Deterministic multi-dimensional video diagnosis, follower trend, and content analytics (M10)."""

from __future__ import annotations

from collections import defaultdict
from datetime import date, timedelta
from typing import Any

from creator_ops.platform import PlatformRepository, TenantAccessError


def _pct_delta(curr: float, base: float) -> float | None:
    if base == 0:
        return None
    return round((curr - base) / base * 100.0, 2)


def _fmt_pct(rate: float) -> str:
    return f"{rate * 100.0:.2f}%"


def _fmt_delta_pct(delta: float | None) -> str:
    if delta is None:
        return "n/a"
    sign = "+" if delta > 0 else ""
    return f"{sign}{delta:.1f}%"


def _require_video_row(repo: PlatformRepository, creator_id: str, video_id: str) -> dict[str, Any]:
    row = repo.conn.execute(
        "SELECT * FROM platform_videos WHERE video_id = ?",
        (video_id,),
    ).fetchone()
    if row is None:
        raise KeyError(f"Video '{video_id}' not found.")
    if str(row["creator_id"]) != creator_id:
        raise TenantAccessError(
            f"Creator '{creator_id}' is not authorized to access video '{video_id}'."
        )
    return dict(row)


def _peer_video_ids(
    repo: PlatformRepository,
    creator_id: str,
    video_id: str,
    category: str,
    published_at: str,
    *,
    limit: int = 10,
) -> list[str]:
    rows = repo.conn.execute(
        """
        SELECT v.video_id
        FROM platform_videos v
        WHERE v.creator_id = ?
          AND v.category = ?
          AND v.video_id != ?
          AND v.published_at < ?
          AND v.is_original = 1
          AND v.visibility = 'public'
        ORDER BY v.published_at DESC
        LIMIT ?
        """,
        (creator_id, category, video_id, published_at, max(1, min(limit, 30))),
    ).fetchall()
    return [str(r["video_id"]) for r in rows]


def compute_video_metrics(
    repo: PlatformRepository,
    creator_id: str,
    video_id: str,
) -> dict[str, Any]:
    """Return metadata, standardized first_24h metrics, derived rates, and 90d rollup."""
    video = _require_video_row(repo, creator_id, video_id)
    snap = repo.get_video_snapshot_24h(video_id, creator_id=creator_id)
    daily = repo.get_video_daily_series(video_id, creator_id=creator_id)
    t90 = repo.get_video_traffic_sources(video_id, window_type="total_90d", creator_id=creator_id)
    search_90 = next((r for r in t90 if r["source_channel"] == "search"), None)

    total_90d_views = sum(int(r["views"]) for r in daily)
    total_90d_imps = sum(int(r["impressions"]) for r in daily)
    return {
        "video": {
            "video_id": str(video["video_id"]),
            "creator_id": str(video["creator_id"]),
            "title": str(video["title"]),
            "category": str(video["category"]),
            "topic_cluster": str(video["topic_cluster"]),
            "series_name": str(video["series_name"]),
            "duration_sec": int(video["duration_sec"]),
            "published_at": str(video["published_at"]),
            "published_date": str(video["published_date"]),
            "publish_hour": int(video["publish_hour"]),
            "publish_weekday": int(video["publish_weekday"]),
            "cover_style": str(video["cover_style"]),
            "title_length": int(video["title_length"]),
            "title_has_scenario": bool(video["title_has_scenario"]),
            "title_has_number": bool(video["title_has_number"]),
            "is_original": bool(video["is_original"]),
        },
        "snapshot_24h": snap,
        "lifetime_90d": {
            "days_tracked": len(daily),
            "impressions": total_90d_imps,
            "views": total_90d_views,
            "ctr": round(total_90d_views / total_90d_imps, 6) if total_90d_imps > 0 else 0.0,
            "likes": sum(int(r["likes"]) for r in daily),
            "favorites": sum(int(r["favorites"]) for r in daily),
            "comments": sum(int(r["comments"]) for r in daily),
            "shares": sum(int(r["shares"]) for r in daily),
            "new_followers": sum(int(r["new_followers"]) for r in daily),
            "unfollows": sum(int(r["unfollows"]) for r in daily),
            "search_view_share": float(search_90["view_share"]) if search_90 else 0.0,
        },
    }


def compute_traffic_sources(
    repo: PlatformRepository,
    creator_id: str,
    video_id: str,
    *,
    window_type: str = "first_24h",
) -> dict[str, Any]:
    """Traffic channel breakdown + audience splits + baseline channel shares."""
    video = _require_video_row(repo, creator_id, video_id)
    wt = "total_90d" if window_type == "total_90d" else "first_24h"
    channels = repo.get_video_traffic_sources(video_id, window_type=wt, creator_id=creator_id)
    audience = repo.get_video_audience_segments(video_id, creator_id=creator_id)

    peer_ids = _peer_video_ids(
        repo, creator_id, video_id, str(video["category"]), str(video["published_at"]), limit=10
    )
    baseline_channels: dict[str, dict[str, float]] = {}
    baseline_rec_split: dict[str, float] = {}
    if peer_ids:
        ph = ",".join("?" for _ in peer_ids)
        rows = repo.conn.execute(
            f"""
            SELECT source_channel,
                   AVG(impressions) AS avg_imp,
                   AVG(views) AS avg_views,
                   AVG(CASE WHEN impressions > 0 THEN CAST(clicks AS REAL) / impressions ELSE 0.0 END) AS avg_ctr
            FROM video_traffic_sources
            WHERE video_id IN ({ph}) AND window_type = ?
            GROUP BY source_channel
            """,
            [*peer_ids, wt],
        ).fetchall()
        for r in rows:
            baseline_channels[str(r["source_channel"])] = {
                "avg_impressions": round(float(r["avg_imp"] or 0.0), 1),
                "avg_views": round(float(r["avg_views"] or 0.0), 1),
                "avg_ctr": round(float(r["avg_ctr"] or 0.0), 6),
            }
        rec_rows = repo.conn.execute(
            f"""
            SELECT segment_value,
                   AVG(CASE WHEN impressions > 0 THEN CAST(clicks AS REAL) / impressions ELSE 0.0 END) AS avg_ctr
            FROM video_audience_segments
            WHERE video_id IN ({ph}) AND segment_dim = 'recommend_follower_split'
            GROUP BY segment_value
            """,
            peer_ids,
        ).fetchall()
        baseline_rec_split = {
            str(r["segment_value"]): round(float(r["avg_ctr"] or 0.0), 6) for r in rec_rows
        }

    rec_split = [a for a in audience if a["segment_dim"] == "recommend_follower_split"]
    for row in rec_split:
        b_ctr = baseline_rec_split.get(str(row["segment_value"]))
        row["baseline_ctr"] = b_ctr
        row["ctr_delta_pct"] = _pct_delta(float(row["ctr"]), b_ctr) if b_ctr is not None else None

    chart_spec = {
        "chart_id": f"traffic_{video_id}_{wt}",
        "type": "bar",
        "title": f"流量来源对比（{'24小时快照' if wt == 'first_24h' else '90天累计'}）",
        "x_axis": [c["source_channel"] for c in channels],
        "series": [
            {"name": "当前曝光", "data": [c["impressions"] for c in channels]},
            {
                "name": "同类均值曝光",
                "data": [
                    baseline_channels.get(str(c["source_channel"]), {}).get("avg_impressions", 0.0)
                    for c in channels
                ],
            },
        ],
    }
    return {
        "video_id": video_id,
        "window_type": wt,
        "peer_sample_size": len(peer_ids),
        "channels": [
            {
                **c,
                "baseline": baseline_channels.get(str(c["source_channel"])),
                "impression_delta_pct": _pct_delta(
                    float(c["impressions"]),
                    float(baseline_channels[str(c["source_channel"])]["avg_impressions"]),
                )
                if str(c["source_channel"]) in baseline_channels
                else None,
            }
            for c in channels
        ],
        "follower_status": [a for a in audience if a["segment_dim"] == "follower_status"],
        "recommend_follower_split": rec_split,
        "interest_match": [a for a in audience if a["segment_dim"] == "interest_match"],
        "chart_spec": chart_spec,
    }


def compute_audience_retention(
    repo: PlatformRepository,
    creator_id: str,
    video_id: str,
) -> dict[str, Any]:
    """Retention curve (sec + pct) compared against prior 10 same-category peer videos."""
    video = _require_video_row(repo, creator_id, video_id)
    points = repo.get_video_retention_curve(video_id, creator_id=creator_id)
    peer_ids = _peer_video_ids(
        repo, creator_id, video_id, str(video["category"]), str(video["published_at"]), limit=10
    )

    baseline_map: dict[tuple[str, int], float] = {}
    if peer_ids:
        ph = ",".join("?" for _ in peer_ids)
        rows = repo.conn.execute(
            f"""
            SELECT checkpoint_type, checkpoint_value, AVG(retention_rate) AS avg_ret
            FROM video_retention_curves
            WHERE video_id IN ({ph})
            GROUP BY checkpoint_type, checkpoint_value
            """,
            peer_ids,
        ).fetchall()
        baseline_map = {
            (str(r["checkpoint_type"]), int(r["checkpoint_value"])): round(float(r["avg_ret"]), 4)
            for r in rows
        }

    sec_curve: list[dict[str, Any]] = []
    pct_curve: list[dict[str, Any]] = []
    for p in points:
        key = (str(p["checkpoint_type"]), int(p["checkpoint_value"]))
        base_val = baseline_map.get(key)
        entry = {
            **p,
            "baseline_retention_rate": base_val,
            "delta_pp": round((float(p["retention_rate"]) - base_val) * 100.0, 2)
            if base_val is not None
            else None,
        }
        if key[0] == "sec":
            sec_curve.append(entry)
        else:
            pct_curve.append(entry)

    # Find steepest 20-percentage-point drop inside the body (10%..90%)
    steepest_drop: dict[str, Any] | None = None
    pct_by_val = {int(p["checkpoint_value"]): float(p["retention_rate"]) for p in pct_curve}
    base_pct_by_val = {
        int(p["checkpoint_value"]): float(p["baseline_retention_rate"])
        for p in pct_curve
        if p["baseline_retention_rate"] is not None
    }
    for start_pct in (10, 20, 30, 40, 50, 60, 70):
        end_pct = start_pct + 20
        if start_pct in pct_by_val and end_pct in pct_by_val:
            drop = pct_by_val[start_pct] - pct_by_val[end_pct]
            base_drop = (
                base_pct_by_val[start_pct] - base_pct_by_val[end_pct]
                if start_pct in base_pct_by_val and end_pct in base_pct_by_val
                else None
            )
            excess = (drop - base_drop) if base_drop is not None else drop
            cand = {
                "segment": f"{start_pct}%-{end_pct}%",
                "start_pct": start_pct,
                "end_pct": end_pct,
                "start_retention": round(pct_by_val[start_pct], 4),
                "end_retention": round(pct_by_val[end_pct], 4),
                "drop_pp": round(drop * 100.0, 2),
                "baseline_drop_pp": round(base_drop * 100.0, 2) if base_drop is not None else None,
                "excess_drop_pp": round(excess * 100.0, 2),
            }
            if steepest_drop is None or cand["excess_drop_pp"] > steepest_drop["excess_drop_pp"]:
                steepest_drop = cand

    hook_5s = next((p for p in sec_curve if p["checkpoint_value"] == 5), None)
    chart_spec = {
        "chart_id": f"retention_{video_id}",
        "type": "line",
        "title": "观众留存曲线 vs 同类历史均值",
        "x_axis": [p["label"] for p in pct_curve],
        "series": [
            {"name": "当前视频留存率", "data": [round(float(p["retention_rate"]) * 100.0, 2) for p in pct_curve]},
            {
                "name": "同类均值留存率",
                "data": [
                    round(float(p["baseline_retention_rate"]) * 100.0, 2)
                    if p["baseline_retention_rate"] is not None
                    else None
                    for p in pct_curve
                ],
            },
        ],
    }
    return {
        "video_id": video_id,
        "peer_sample_size": len(peer_ids),
        "hook_5s": hook_5s,
        "steepest_body_drop": steepest_drop,
        "sec_curve": sec_curve,
        "pct_curve": pct_curve,
        "chart_spec": chart_spec,
    }


def compute_similar_videos_comparison(
    repo: PlatformRepository,
    creator_id: str,
    video_id: str,
    *,
    limit: int = 10,
) -> dict[str, Any]:
    """Fair first_24h comparison table against prior same-category videos + what-if math."""
    _require_video_row(repo, creator_id, video_id)
    snap = repo.get_video_snapshot_24h(video_id, creator_id=creator_id)
    base = repo.get_similar_videos_baseline(video_id, creator_id=creator_id, limit=limit)
    if snap is None or base is None or base["sample_size"] == 0:
        return {
            "video_id": video_id,
            "peer_sample_size": 0,
            "peer_video_ids": [],
            "rows": [],
            "markdown_table": "（暂无足够同类历史视频进行基线对比）",
            "what_if_ctr_recovery": None,
        }

    means: dict[str, float] = base["means"]
    specs = (
        ("impressions", "曝光量", "int"),
        ("ctr", "点击率", "pct"),
        ("views", "播放量", "int"),
        ("completion_rate", "完播率", "pct"),
        ("retention_5s", "前5秒留存", "pct"),
        ("like_rate", "点赞率", "pct"),
        ("favorite_rate", "收藏率", "pct"),
        ("comment_rate", "评论率", "pct"),
        ("share_rate", "分享率", "pct"),
    )
    rows: list[dict[str, Any]] = []
    md_lines = [
        f"| 指标 | 当前视频(24h) | 近{base['sample_size']}期同类均值 | 变化 |",
        "|---|---:|---:|---:|",
    ]
    for key, label, kind in specs:
        curr_v = float(snap.get(key, 0.0))
        base_v = float(means.get(key, 0.0))
        delta_pct = _pct_delta(curr_v, base_v)
        rows.append(
            {
                "metric": key,
                "label": label,
                "current": round(curr_v, 6) if kind == "pct" else round(curr_v),
                "baseline": round(base_v, 6) if kind == "pct" else round(base_v, 1),
                "delta_abs": round(curr_v - base_v, 6) if kind == "pct" else round(curr_v - base_v, 1),
                "delta_pct": delta_pct,
            }
        )
        c_str = _fmt_pct(curr_v) if kind == "pct" else f"{round(curr_v):,}"
        b_str = _fmt_pct(base_v) if kind == "pct" else f"{base_v:,.1f}"
        md_lines.append(f"| {label} | {c_str} | {b_str} | {_fmt_delta_pct(delta_pct)} |")

    # Deterministic what-if sensitivity when CTR is significantly below baseline
    what_if: dict[str, Any] | None = None
    curr_imp = int(snap["impressions"])
    curr_clicks = int(snap["clicks"])
    curr_ctr = float(snap["ctr"])
    base_ctr = float(means["ctr"])
    if curr_imp > 0 and curr_ctr < base_ctr * 0.85:
        target_ctr = 0.05 if (curr_ctr < 0.045 and base_ctr >= 0.055) else round(base_ctr * 0.85, 4)
        if target_ctr > curr_ctr:
            expected_clicks = round(curr_imp * target_ctr)
            what_if = {
                "assumption_impressions": curr_imp,
                "current_ctr": curr_ctr,
                "target_ctr": target_ctr,
                "expected_clicks": expected_clicks,
                "additional_clicks": expected_clicks - curr_clicks,
            }

    return {
        "video_id": video_id,
        "peer_sample_size": base["sample_size"],
        "peer_video_ids": base["peer_video_ids"],
        "rows": rows,
        "markdown_table": "\n".join(md_lines),
        "what_if_ctr_recovery": what_if,
    }


def compute_conversion_funnel(
    repo: PlatformRepository,
    creator_id: str,
    video_id: str,
    *,
    baseline_limit: int = 10,
) -> dict[str, Any]:
    """Full multi-dimensional funnel diagnosis strictly separating facts, causes & hypotheses."""
    metrics = compute_video_metrics(repo, creator_id, video_id)
    video = metrics["video"]
    snap = metrics["snapshot_24h"]
    comp = compute_similar_videos_comparison(repo, creator_id, video_id, limit=baseline_limit)
    traffic = compute_traffic_sources(repo, creator_id, video_id, window_type="first_24h")
    retention = compute_audience_retention(repo, creator_id, video_id)
    if snap is None:
        raise ValueError(f"Video '{video_id}' has no 24h snapshot.")

    row_map = {r["metric"]: r for r in comp["rows"]}
    imp_delta = row_map.get("impressions", {}).get("delta_pct")
    ctr_delta = row_map.get("ctr", {}).get("delta_pct")
    views_delta = row_map.get("views", {}).get("delta_pct")
    comp_delta = row_map.get("completion_rate", {}).get("delta_pct")
    r5_delta = row_map.get("retention_5s", {}).get("delta_pct")
    like_delta = row_map.get("like_rate", {}).get("delta_pct")
    fav_delta = row_map.get("favorite_rate", {}).get("delta_pct")
    share_delta = row_map.get("share_rate", {}).get("delta_pct")

    rec_ch = next((c for c in traffic["channels"] if c["source_channel"] == "recommend"), None)
    t90_search_share = float(metrics["lifetime_90d"]["search_view_share"])
    rec_split = {r["segment_value"]: r for r in traffic["recommend_follower_split"]}
    new_rec = rec_split.get("new_viewer")
    ret_rec = rec_split.get("returning_follower")
    steepest = retention["steepest_body_drop"]

    signals: list[str] = []
    facts: list[str] = []
    possible_causes: list[str] = []
    hypotheses: list[str] = []

    if views_delta is not None:
        facts.append(
            f"发布后24小时曝光 {int(snap['impressions']):,}（{_fmt_delta_pct(imp_delta)}），"
            f"点击率 {_fmt_pct(float(snap['ctr']))}（{_fmt_delta_pct(ctr_delta)}），"
            f"播放量 {int(snap['views']):,}（{_fmt_delta_pct(views_delta)}）。"
        )
    if comp_delta is not None:
        facts.append(
            f"完播率 {_fmt_pct(float(snap['completion_rate']))}（{_fmt_delta_pct(comp_delta)}），"
            f"前5秒留存 {_fmt_pct(float(snap['retention_5s']))}（{_fmt_delta_pct(r5_delta)}），"
            f"点赞率 {_fmt_pct(float(snap['like_rate']))}（{_fmt_delta_pct(like_delta)}），"
            f"收藏率 {_fmt_pct(float(snap['favorite_rate']))}（{_fmt_delta_pct(fav_delta)}）。"
        )

    # Factual signal detection
    if views_delta is not None and views_delta >= 150.0:
        signals.append("viral_breakout")
        possible_causes.append("曝光、点击率与分享转化同步走高，触发更高级别推荐池放量。")
        hypotheses.append("需对比同系列标题结构与前5秒钩子，确认爆量要素是否可复制到后续选题。")

    if ctr_delta is not None and ctr_delta <= -25.0:
        signals.append("low_ctr")
        if comp_delta is not None and comp_delta > -15.0 and (fav_delta is None or fav_delta >= 10.0):
            signals.append("high_engagement_despite_low_ctr")
            facts.append("完播率基本稳定且收藏率提升，进入播放页的观众对内容仍有明显认可。")
        if new_rec and ret_rec and float(ret_rec["ctr"]) > 0 and float(new_rec["ctr"]) < float(ret_rec["ctr"]) * 0.5:
            facts.append(
                f"推荐流内新访客 CTR 为 {_fmt_pct(float(new_rec['ctr']))}，"
                f"显著低于老粉丝 CTR（{_fmt_pct(float(ret_rec['ctr']))}）。"
            )
            possible_causes.append("封面/标题在泛推荐新受众场景下的信息传达或吸引力偏弱。")
            possible_causes.append("推荐流量向更宽泛兴趣桶探索，导致受众匹配度暂时偏低。")
        else:
            possible_causes.append("点击入口吸引力偏弱或受众兴趣匹配度偏差。")
        if video["cover_style"] == "text_heavy":
            facts.append("该稿件封面风格为 `text_heavy`（文字堆叠型）。")
            hypotheses.append("待验证假设：通过封面 A/B 测试对比实机演示截图封面，观察新访客 CTR 是否回升。")
        if not video["title_has_scenario"]:
            facts.append("该稿件标题未包含具体应用场景描述（title_has_scenario=false）。")
            hypotheses.append("待验证假设：在标题中补齐目标用户易理解的应用场景或实测收益。")
        hypotheses.append("待验证假设：结合兴趣匹配分层数据核实泛探索人群占比是否上升。")

    if imp_delta is not None and imp_delta <= -35.0:
        signals.append("low_impressions")
        if rec_ch and rec_ch.get("impression_delta_pct") is not None:
            facts.append(
                f"推荐流曝光 {int(rec_ch['impressions']):,}（{_fmt_delta_pct(rec_ch['impression_delta_pct'])}）。"
            )
        if int(video["publish_hour"]) <= 5 or int(video["publish_hour"]) >= 23:
            signals.append("offpeak_publish_hour")
            facts.append(f"该稿件发布时间为 {int(video['publish_hour']):02d} 时（非高峰错峰时段）。")
            possible_causes.append("凌晨/夜间错峰发布可能错过了初始活跃推荐池窗口。")
            hypotheses.append("待验证假设：下次同类稿件在晚间 18:00–21:00 发布对比首日曝光。")
        else:
            possible_causes.append("初始推荐分发池规模收缩，可能与话题热度波动、竞争加剧或冷启动权重有关。")
            hypotheses.append("待验证假设：排查近期是否存在频繁改标题、内容同质化或账号限流事件。")

    if r5_delta is not None and r5_delta <= -22.0:
        signals.append("early_5s_retention_drop")
        possible_causes.append("开头前 5 秒未能快速兑现标题/封面预期，或铺垫过长导致用户划走。")
        hypotheses.append("待验证假设：回看前 5 秒画面与开场口播，测试前置核心结论或实机效果。")

    if steepest and float(steepest["excess_drop_pp"]) >= 12.0 and not (
        r5_delta is not None and r5_delta <= -22.0
    ):
        signals.append("mid_video_retention_cliff")
        facts.append(
            f"留存曲线在 {steepest['segment']} 区间下跌 {steepest['drop_pp']:.1f} 个百分点"
            f"（同类均值仅跌 {steepest['baseline_drop_pp']:.1f} 个百分点）。"
        )
        possible_causes.append(f"视频 {steepest['segment']} 进度段可能存在节奏拖沓、信息密度骤降或插入打断。")
        hypotheses.append(f"待验证假设：复查 {steepest['segment']} 对应内容章节及评论反馈，确认流失节点。")

    if t90_search_share >= 0.50:
        signals.append("search_evergreen_tail")
        facts.append(f"90 天累计流量中搜索渠道占比达 {_fmt_pct(t90_search_share)}，具备明显长尾属性。")
        possible_causes.append("选题命中高频搜索需求，后续持续通过搜索带来稳定观看。")

    if not signals:
        signals.append("healthy_within_baseline")
        possible_causes.append("各项核心漏斗指标均处于该账号历史同类波动区间内。")
        hypotheses.append("若想进一步突破基线，可尝试优化封面对比或切入高收藏率系列选题。")

    if share_delta is not None and share_delta >= 80.0:
        facts.append(f"分享率 {_fmt_pct(float(snap['share_rate']))}（{_fmt_delta_pct(share_delta)}）。")

    funnel_stages = [
        {
            "stage": "impressions",
            "label": "曝光量",
            "value": int(snap["impressions"]),
            "conversion_from_prev": 1.0,
        },
        {
            "stage": "views",
            "label": "点击/播放",
            "value": int(snap["views"]),
            "conversion_from_prev": round(float(snap["ctr"]), 4),
        },
        {
            "stage": "retained_5s",
            "label": "前5秒留存",
            "value": round(int(snap["views"]) * float(snap["retention_5s"])),
            "conversion_from_prev": round(float(snap["retention_5s"]), 4),
        },
        {
            "stage": "completed",
            "label": "完播",
            "value": round(int(snap["views"]) * float(snap["completion_rate"])),
            "conversion_from_prev": round(float(snap["completion_rate"]), 4),
        },
        {
            "stage": "likes_or_favs",
            "label": "点赞/收藏互动",
            "value": int(snap["likes"]) + int(snap["favorites"]),
            "conversion_from_prev": round(
                (int(snap["likes"]) + int(snap["favorites"])) / max(1, int(snap["views"])), 4
            ),
        },
    ]

    primary_issue = signals[0]
    chart_funnel = {
        "chart_id": f"funnel_{video_id}",
        "type": "funnel",
        "title": f"{video['title'][:20]} · 24h转化漏斗",
        "stages": funnel_stages,
    }
    return {
        "video": video,
        "baseline_limit": baseline_limit,
        "peer_sample_size": comp["peer_sample_size"],
        "peer_video_ids": comp["peer_video_ids"],
        "primary_signal": primary_issue,
        "signals": signals,
        "comparison_table": comp["markdown_table"],
        "comparison_rows": comp["rows"],
        "what_if_ctr_recovery": comp["what_if_ctr_recovery"],
        "funnel_stages": funnel_stages,
        "data_facts": facts,
        "possible_causes": possible_causes,
        "hypotheses_to_verify": hypotheses,
        "charts": [chart_funnel, traffic["chart_spec"], retention["chart_spec"]],
    }


def compute_follower_trends(
    repo: PlatformRepository,
    creator_id: str,
    *,
    days: int = 30,
) -> dict[str, Any]:
    """Follower net change trend, recent 10d vs prior window comparison, and correlated events."""
    profile = repo.get_creator_profile(creator_id)
    if profile is None:
        raise KeyError(f"Creator '{creator_id}' not found.")
    span = max(14, min(days, 90))
    series = repo.get_creator_daily_series(creator_id, days=span)
    if not series:
        return {"creator_id": creator_id, "series": [], "signals": [], "charts": []}

    recent_slice = series[-10:]
    prior_slice = series[:-10] or series[:1]
    rec_net = sum(int(r["net_follower_change"]) for r in recent_slice)
    rec_new = sum(int(r["new_followers"]) for r in recent_slice)
    rec_unfol = sum(int(r["unfollows"]) for r in recent_slice)
    prior_days = max(1, len(prior_slice))
    prior_avg_net = sum(int(r["net_follower_change"]) for r in prior_slice) / prior_days
    prior_avg_unfol = sum(int(r["unfollows"]) for r in prior_slice) / prior_days
    rec_avg_net = rec_net / max(1, len(recent_slice))
    rec_avg_unfol = rec_unfol / max(1, len(recent_slice))

    worst_days = sorted(series, key=lambda r: int(r["net_follower_change"]))[:3]
    start_iso = str(series[0]["metric_date"])
    end_iso = str(series[-1]["metric_date"])
    events = [
        e
        for e in repo.get_creator_account_events(creator_id, limit=30)
        if start_iso <= str(e["occurred_at"])[:10] <= end_iso
    ]

    signals: list[str] = []
    if rec_net < 0 and rec_avg_unfol > max(5.0, prior_avg_unfol * 1.8):
        signals.append("follower_churn_spike")
    elif rec_net < 0:
        signals.append("net_follower_decline")
    else:
        signals.append("healthy_growth")

    chart_spec = {
        "chart_id": f"followers_{creator_id}_{span}d",
        "type": "line",
        "title": f"近{span}天粉丝净增 / 新增 / 取关趋势",
        "x_axis": [str(r["metric_date"]) for r in series],
        "series": [
            {"name": "新增关注", "data": [int(r["new_followers"]) for r in series]},
            {"name": "取关数", "data": [int(r["unfollows"]) for r in series]},
            {"name": "净变化", "data": [int(r["net_follower_change"]) for r in series]},
        ],
    }
    return {
        "creator_id": creator_id,
        "window_start": start_iso,
        "window_end": end_iso,
        "current_followers": int(profile["follower_count"]),
        "signals": signals,
        "recent_10d": {
            "new_followers": rec_new,
            "unfollows": rec_unfol,
            "net_change": rec_net,
            "avg_daily_net": round(rec_avg_net, 2),
            "avg_daily_unfollows": round(rec_avg_unfol, 2),
        },
        "prior_window": {
            "days": len(prior_slice),
            "avg_daily_net": round(prior_avg_net, 2),
            "avg_daily_unfollows": round(prior_avg_unfol, 2),
        },
        "worst_days": [
            {
                "metric_date": str(r["metric_date"]),
                "new_followers": int(r["new_followers"]),
                "unfollows": int(r["unfollows"]),
                "net_follower_change": int(r["net_follower_change"]),
                "views": int(r["views"]),
            }
            for r in worst_days
        ],
        "correlated_events": events,
        "charts": [chart_spec],
    }


def compute_content_strategy_insights(
    repo: PlatformRepository,
    creator_id: str,
    *,
    days: int = 90,
) -> dict[str, Any]:
    """Observed topic, series, cover-style, title-structure & publish-hour correlations."""
    profile = repo.get_creator_profile(creator_id)
    if profile is None:
        raise KeyError(f"Creator '{creator_id}' not found.")
    end_iso = repo.get_anchor_date()
    start_iso = (date.fromisoformat(end_iso) - timedelta(days=max(30, min(days, 180)) - 1)).isoformat()

    rows = repo.conn.execute(
        """
        SELECT v.video_id, v.title, v.series_name, v.topic_cluster, v.cover_style,
               v.publish_hour, v.title_has_scenario, v.published_date,
               s.impressions, s.views, s.ctr, s.completion_rate, s.retention_5s,
               s.likes, s.favorites, s.shares
        FROM platform_videos v
        JOIN video_snapshots_24h s ON s.video_id = v.video_id
        WHERE v.creator_id = ?
          AND v.published_date BETWEEN ? AND ?
          AND v.is_original = 1
          AND v.visibility = 'public'
        ORDER BY v.published_date DESC
        """,
        (creator_id, start_iso, end_iso),
    ).fetchall()

    if not rows:
        return {"creator_id": creator_id, "sample_videos": 0, "charts": []}

    def _agg(group_fn: Any) -> list[dict[str, Any]]:
        buckets: dict[str, list[Any]] = defaultdict(list)
        for r in rows:
            buckets[str(group_fn(r))].append(r)
        out: list[dict[str, Any]] = []
        for key, items in buckets.items():
            n = len(items)
            out.append(
                {
                    "key": key,
                    "video_count": n,
                    "avg_views_24h": round(sum(float(x["views"]) for x in items) / n, 1),
                    "avg_ctr_24h": round(sum(float(x["ctr"]) for x in items) / n, 4),
                    "avg_completion_24h": round(sum(float(x["completion_rate"]) for x in items) / n, 4),
                    "avg_fav_rate_24h": round(
                        sum(float(x["favorites"]) / max(1.0, float(x["views"])) for x in items) / n,
                        4,
                    ),
                }
            )
        out.sort(key=lambda x: -float(x["avg_views_24h"]))
        return out

    by_topic = _agg(lambda r: r["topic_cluster"])
    by_cover = _agg(lambda r: r["cover_style"])
    by_title = _agg(lambda r: "has_scenario" if r["title_has_scenario"] else "abstract_no_scenario")
    by_hour = _agg(
        lambda r: "evening_peak(17-21)"
        if 17 <= int(r["publish_hour"]) <= 21
        else ("daytime(08-16)" if 8 <= int(r["publish_hour"]) <= 16 else "offpeak(22-07)")
    )
    top_videos = sorted(rows, key=lambda r: -int(r["views"]))[:3]
    bottom_videos = sorted(rows, key=lambda r: int(r["views"]))[:3]

    chart_topic = {
        "chart_id": f"strategy_topic_{creator_id}",
        "type": "bar",
        "title": "各题材历史 24h 平均播放量",
        "x_axis": [t["key"] for t in by_topic],
        "series": [{"name": "24h平均播放", "data": [t["avg_views_24h"] for t in by_topic]}],
    }
    return {
        "creator_id": creator_id,
        "window_start": start_iso,
        "window_end": end_iso,
        "sample_videos": len(rows),
        "by_topic": by_topic,
        "by_cover_style": by_cover,
        "by_title_structure": by_title,
        "by_publish_window": by_hour,
        "top_videos": [
            {
                "video_id": str(r["video_id"]),
                "title": str(r["title"]),
                "topic_cluster": str(r["topic_cluster"]),
                "views_24h": int(r["views"]),
                "ctr_24h": round(float(r["ctr"]), 4),
            }
            for r in top_videos
        ],
        "bottom_videos": [
            {
                "video_id": str(r["video_id"]),
                "title": str(r["title"]),
                "topic_cluster": str(r["topic_cluster"]),
                "views_24h": int(r["views"]),
                "ctr_24h": round(float(r["ctr"]), 4),
            }
            for r in bottom_videos
        ],
        "caveat": "以上均为历史观测相关性统计，不等同于严格因果结论，建议通过封面/标题 A/B 测试验证。",
        "charts": [chart_topic],
    }
