"""Tenant-scoped SQLite query repository for CreatorOps platform data (M7)."""

from __future__ import annotations

import json
import sqlite3
from datetime import date, timedelta
from typing import Any

from .models import WindowType
from .seed import verify_reconciliation


class TenantAccessError(PermissionError):
    """Raised when a query attempts to access another creator's video data."""


class PlatformRepository:
    """Read-only analytical data access layer over CreatorOps simulated platform tables."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def get_seed_meta(self) -> dict[str, str]:
        rows = self.conn.execute("SELECT key, value FROM platform_seed_meta").fetchall()
        return {str(r["key"]): str(r["value"]) for r in rows}

    def get_anchor_date(self) -> str:
        meta = self.get_seed_meta()
        if "anchor_date" in meta:
            return meta["anchor_date"]
        row = self.conn.execute("SELECT MAX(metric_date) AS d FROM creator_daily_metrics").fetchone()
        return str(row["d"]) if row and row["d"] else date.today().isoformat()

    def get_platform_summary(self, *, include_reconciliation: bool = False) -> dict[str, Any]:
        meta = self.get_seed_meta()
        counts = self.conn.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM creators) AS creators,
                (SELECT COUNT(*) FROM platform_videos) AS videos,
                (SELECT COUNT(*) FROM video_snapshots_24h) AS snapshots_24h,
                (SELECT COUNT(*) FROM video_daily_metrics) AS video_daily_rows,
                (SELECT COUNT(*) FROM creator_daily_metrics) AS creator_daily_rows,
                (SELECT COUNT(*) FROM video_traffic_sources) AS traffic_source_rows,
                (SELECT COUNT(*) FROM video_retention_curves) AS retention_rows,
                (SELECT COUNT(*) FROM video_audience_segments) AS audience_segment_rows,
                (SELECT COUNT(*) FROM creator_account_events) AS account_event_rows,
                (SELECT COUNT(*) FROM platform_eligibility_rules) AS rule_rows,
                (SELECT COUNT(*) FROM platform_scenarios) AS scenario_rows
            """
        ).fetchone()
        date_range = self.conn.execute(
            "SELECT MIN(metric_date) AS start_date, MAX(metric_date) AS end_date FROM creator_daily_metrics"
        ).fetchone()
        by_cat = {
            str(r["primary_category"]): int(r["cnt"])
            for r in self.conn.execute(
                "SELECT primary_category, COUNT(*) AS cnt FROM creators GROUP BY primary_category ORDER BY primary_category"
            ).fetchall()
        }
        by_tier = {
            str(r["tier"]): int(r["cnt"])
            for r in self.conn.execute(
                "SELECT tier, COUNT(*) AS cnt FROM creators GROUP BY tier ORDER BY tier"
            ).fetchall()
        }
        by_scn = {
            str(r["scenario_type"]): int(r["cnt"])
            for r in self.conn.execute(
                "SELECT scenario_type, COUNT(*) AS cnt FROM platform_scenarios GROUP BY scenario_type ORDER BY scenario_type"
            ).fetchall()
        }
        summary: dict[str, Any] = {
            "seeded": bool(meta.get("seed_version")),
            "meta": meta,
            "date_range": {
                "start_date": str(date_range["start_date"]) if date_range and date_range["start_date"] else None,
                "end_date": str(date_range["end_date"]) if date_range and date_range["end_date"] else None,
            },
            "counts": {k: int(v) for k, v in dict(counts).items()} if counts else {},
            "creators_by_category": by_cat,
            "creators_by_tier": by_tier,
            "scenarios_by_type": by_scn,
        }
        if include_reconciliation:
            summary["reconciliation"] = verify_reconciliation(self.conn).to_dict()
        return summary

    def list_creators(
        self,
        *,
        category: str | None = None,
        tier: str | None = None,
        search: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        sql = (
            "SELECT creator_id, handle, display_name, primary_category, tier, "
            "follower_count, is_real_name_verified, is_incentive_enabled, "
            "client_platform, client_version, account_status, joined_at, "
            "baseline_ctr, baseline_completion_rate, bio, "
            "(SELECT COUNT(*) FROM platform_videos pv WHERE pv.creator_id = creators.creator_id) AS video_count "
            "FROM creators WHERE 1=1 "
        )
        params: list[object] = []
        if category:
            sql += "AND primary_category = ? "
            params.append(category)
        if tier:
            sql += "AND tier = ? "
            params.append(tier)
        if search:
            like = f"%{search.strip()}%"
            sql += "AND (creator_id LIKE ? OR handle LIKE ? OR display_name LIKE ?) "
            params.extend([like, like, like])
        sql += "ORDER BY creator_id ASC LIMIT ? OFFSET ?"
        params.extend([max(1, min(limit, 200)), max(0, offset)])
        rows = self.conn.execute(sql, params).fetchall()
        return [self._normalize_creator_row(r) for r in rows]

    @staticmethod
    def _normalize_creator_row(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        item["is_real_name_verified"] = bool(item["is_real_name_verified"])
        item["is_incentive_enabled"] = bool(item["is_incentive_enabled"])
        return item

    def get_creator_profile(self, creator_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT creator_id, handle, display_name, primary_category, tier, "
            "initial_followers_before_window, follower_count, is_real_name_verified, "
            "real_name_verified_at, is_incentive_enabled, incentive_enabled_at, "
            "client_platform, client_version, account_status, joined_at, "
            "avg_upload_interval_days, baseline_ctr, baseline_completion_rate, bio, "
            "(SELECT COUNT(*) FROM platform_videos pv WHERE pv.creator_id = creators.creator_id) AS video_count "
            "FROM creators WHERE creator_id = ?",
            (creator_id,),
        ).fetchone()
        if row is None:
            return None
        profile = self._normalize_creator_row(row)
        profile["rolling_30d"] = self.get_creator_rolling_stats(creator_id, window_days=30)
        profile["recent_events"] = self.get_creator_account_events(creator_id, limit=10)
        return profile

    def get_creator_account_events(self, creator_id: str, *, limit: int = 20) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT event_id, creator_id, event_type, severity, occurred_at, expires_at, "
            "status, related_video_id, summary "
            "FROM creator_account_events WHERE creator_id = ? "
            "ORDER BY occurred_at DESC LIMIT ?",
            (creator_id, max(1, min(limit, 100))),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_creator_rolling_stats(
        self,
        creator_id: str,
        *,
        window_days: int = 30,
        as_of_date: str | None = None,
    ) -> dict[str, Any]:
        end_iso = as_of_date or self.get_anchor_date()
        end_d = date.fromisoformat(end_iso)
        start_d = end_d - timedelta(days=window_days - 1)
        start_iso = start_d.isoformat()
        start_7d_iso = (end_d - timedelta(days=6)).isoformat()
        expiring_end_iso = (start_d + timedelta(days=2)).isoformat()
        start_90d_iso = (end_d - timedelta(days=89)).isoformat()

        valid_views_row = self.conn.execute(
            """
            SELECT COALESCE(SUM(d.views), 0) AS valid_views,
                   COALESCE(SUM(d.impressions), 0) AS valid_impressions,
                   COALESCE(SUM(d.watch_time_sec), 0.0) AS valid_watch_time_sec,
                   COALESCE(SUM(CASE WHEN d.metric_date >= ? THEN d.views ELSE 0 END), 0) AS views_last_7d,
                   COALESCE(SUM(CASE WHEN d.metric_date <= ? THEN d.views ELSE 0 END), 0) AS expiring_views_next_3d
            FROM video_daily_metrics d
            JOIN platform_videos v ON v.video_id = d.video_id
            WHERE d.creator_id = ?
              AND d.metric_date BETWEEN ? AND ?
              AND v.is_original = 1
              AND v.visibility = 'public'
            """,
            (start_7d_iso, expiring_end_iso, creator_id, start_iso, end_iso),
        ).fetchone()

        uploads_row = self.conn.execute(
            """
            SELECT
                COUNT(*) AS total_uploads,
                COALESCE(SUM(is_original), 0) AS original_uploads
            FROM platform_videos
            WHERE creator_id = ?
              AND published_date BETWEEN ? AND ?
              AND visibility = 'public'
              AND publish_status = 'published'
            """,
            (creator_id, start_iso, end_iso),
        ).fetchone()

        fol_row = self.conn.execute(
            """
            SELECT
                COALESCE(SUM(new_followers), 0) AS new_followers,
                COALESCE(SUM(unfollows), 0) AS unfollows,
                COALESCE(SUM(net_follower_change), 0) AS net_follower_change,
                COALESCE(SUM(revenue_cents), 0) AS revenue_cents
            FROM creator_daily_metrics
            WHERE creator_id = ? AND metric_date BETWEEN ? AND ?
            """,
            (creator_id, start_iso, end_iso),
        ).fetchone()

        viol_row = self.conn.execute(
            """
            SELECT COUNT(*) AS active_high_violations
            FROM creator_account_events
            WHERE creator_id = ?
              AND event_type = 'violation_strike'
              AND severity = 'high'
              AND status = 'active'
              AND substr(occurred_at, 1, 10) BETWEEN ? AND ?
              AND (expires_at IS NULL OR expires_at >= ?)
            """,
            (creator_id, start_90d_iso, end_iso, end_iso),
        ).fetchone()

        valid_views = int(valid_views_row["valid_views"]) if valid_views_row else 0
        valid_imps = int(valid_views_row["valid_impressions"]) if valid_views_row else 0
        return {
            "window_days": window_days,
            "window_start": start_iso,
            "window_end": end_iso,
            "rolling_valid_views": valid_views,
            "rolling_valid_impressions": valid_imps,
            "rolling_ctr": round(valid_views / valid_imps, 6) if valid_imps > 0 else 0.0,
            "rolling_watch_time_sec": round(float(valid_views_row["valid_watch_time_sec"]), 2) if valid_views_row else 0.0,
            "views_last_7d": int(valid_views_row["views_last_7d"]) if valid_views_row else 0,
            "expiring_views_next_3d": int(valid_views_row["expiring_views_next_3d"]) if valid_views_row else 0,
            "original_uploads": int(uploads_row["original_uploads"]) if uploads_row else 0,
            "total_uploads": int(uploads_row["total_uploads"]) if uploads_row else 0,
            "new_followers": int(fol_row["new_followers"]) if fol_row else 0,
            "unfollows": int(fol_row["unfollows"]) if fol_row else 0,
            "net_follower_change": int(fol_row["net_follower_change"]) if fol_row else 0,
            "revenue_cents": int(fol_row["revenue_cents"]) if fol_row else 0,
            "active_high_violations_90d": int(viol_row["active_high_violations"]) if viol_row else 0,
        }

    def list_creator_videos(
        self,
        creator_id: str,
        *,
        limit: int = 30,
        offset: int = 0,
        topic_cluster: str | None = None,
    ) -> list[dict[str, Any]]:
        sql = (
            "SELECT v.video_id, v.creator_id, v.title, v.category, v.topic_cluster, "
            "v.series_name, v.duration_sec, v.is_original, v.visibility, v.publish_status, "
            "v.published_at, v.published_date, v.publish_hour, v.cover_style, "
            "v.title_has_scenario, v.title_has_number, v.tags_json, "
            "s.impressions AS imp_24h, s.clicks AS clicks_24h, s.views AS views_24h, "
            "s.ctr AS ctr_24h, s.completion_rate AS completion_24h, s.retention_5s, "
            "s.likes AS likes_24h, s.favorites AS favorites_24h, s.comments AS comments_24h, "
            "s.shares AS shares_24h "
            "FROM platform_videos v "
            "LEFT JOIN video_snapshots_24h s ON s.video_id = v.video_id "
            "WHERE v.creator_id = ? "
        )
        params: list[object] = [creator_id]
        if topic_cluster:
            sql += "AND v.topic_cluster = ? "
            params.append(topic_cluster)
        sql += "ORDER BY v.published_at DESC, v.video_id DESC LIMIT ? OFFSET ?"
        params.extend([max(1, min(limit, 200)), max(0, offset)])
        rows = self.conn.execute(sql, params).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["is_original"] = bool(item["is_original"])
            item["title_has_scenario"] = bool(item["title_has_scenario"])
            item["title_has_number"] = bool(item["title_has_number"])
            item["tags"] = json.loads(item.pop("tags_json") or "[]")
            out.append(item)
        return out

    def get_creator_daily_series(
        self,
        creator_id: str,
        *,
        days: int = 90,
        end_date: str | None = None,
    ) -> list[dict[str, Any]]:
        end_iso = end_date or self.get_anchor_date()
        start_iso = (date.fromisoformat(end_iso) - timedelta(days=max(1, days) - 1)).isoformat()
        rows = self.conn.execute(
            "SELECT * FROM creator_daily_metrics "
            "WHERE creator_id = ? AND metric_date BETWEEN ? AND ? "
            "ORDER BY metric_date ASC",
            (creator_id, start_iso, end_iso),
        ).fetchall()
        return [dict(r) for r in rows]

    def _check_video_access(self, video_id: str, creator_id: str | None) -> sqlite3.Row | None:
        row = self.conn.execute(
            "SELECT * FROM platform_videos WHERE video_id = ?",
            (video_id,),
        ).fetchone()
        if row is None:
            return None
        if creator_id is not None and str(row["creator_id"]) != creator_id:
            raise TenantAccessError(
                f"Creator '{creator_id}' is not authorized to access video '{video_id}'."
            )
        return row

    def get_video_snapshot_24h(
        self,
        video_id: str,
        *,
        creator_id: str | None = None,
    ) -> dict[str, Any] | None:
        if self._check_video_access(video_id, creator_id) is None:
            return None
        row = self.conn.execute(
            "SELECT * FROM video_snapshots_24h WHERE video_id = ?",
            (video_id,),
        ).fetchone()
        if row is None:
            return None
        d = dict(row)
        views = max(1, int(d["views"]))
        d["like_rate"] = round(int(d["likes"]) / views, 6)
        d["favorite_rate"] = round(int(d["favorites"]) / views, 6)
        d["comment_rate"] = round(int(d["comments"]) / views, 6)
        d["share_rate"] = round(int(d["shares"]) / views, 6)
        return d

    def get_video_traffic_sources(
        self,
        video_id: str,
        *,
        window_type: WindowType = "first_24h",
        creator_id: str | None = None,
    ) -> list[dict[str, Any]]:
        if self._check_video_access(video_id, creator_id) is None:
            return []
        rows = self.conn.execute(
            "SELECT source_channel, impressions, clicks, views, watch_time_sec, "
            "avg_watch_sec, completion_rate, new_followers "
            "FROM video_traffic_sources "
            "WHERE video_id = ? AND window_type = ? "
            "ORDER BY impressions DESC",
            (video_id, window_type),
        ).fetchall()
        tot_imp = sum(int(r["impressions"]) for r in rows)
        tot_views = sum(int(r["views"]) for r in rows)
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            imp = int(item["impressions"])
            vw = int(item["views"])
            item["ctr"] = round(int(item["clicks"]) / imp, 6) if imp > 0 else 0.0
            item["impression_share"] = round(imp / tot_imp, 4) if tot_imp > 0 else 0.0
            item["view_share"] = round(vw / tot_views, 4) if tot_views > 0 else 0.0
            out.append(item)
        return out

    def get_video_retention_curve(
        self,
        video_id: str,
        *,
        checkpoint_type: str | None = None,
        creator_id: str | None = None,
    ) -> list[dict[str, Any]]:
        if self._check_video_access(video_id, creator_id) is None:
            return []
        sql = (
            "SELECT checkpoint_type, checkpoint_value, label, retention_rate "
            "FROM video_retention_curves WHERE video_id = ? "
        )
        params: list[object] = [video_id]
        if checkpoint_type in ("sec", "pct"):
            sql += "AND checkpoint_type = ? "
            params.append(checkpoint_type)
        sql += "ORDER BY checkpoint_type ASC, checkpoint_value ASC"
        return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    def get_video_audience_segments(
        self,
        video_id: str,
        *,
        segment_dim: str | None = None,
        creator_id: str | None = None,
    ) -> list[dict[str, Any]]:
        if self._check_video_access(video_id, creator_id) is None:
            return []
        sql = (
            "SELECT segment_dim, segment_value, impressions, clicks, views, "
            "watch_time_sec, completion_rate, likes, favorites "
            "FROM video_audience_segments WHERE video_id = ? "
        )
        params: list[object] = [video_id]
        if segment_dim:
            sql += "AND segment_dim = ? "
            params.append(segment_dim)
        sql += "ORDER BY segment_dim ASC, impressions DESC"
        rows = self.conn.execute(sql, params).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            imp = int(item["impressions"])
            item["ctr"] = round(int(item["clicks"]) / imp, 6) if imp > 0 else 0.0
            out.append(item)
        return out

    def get_video_daily_series(
        self,
        video_id: str,
        *,
        creator_id: str | None = None,
    ) -> list[dict[str, Any]]:
        if self._check_video_access(video_id, creator_id) is None:
            return []
        rows = self.conn.execute(
            "SELECT * FROM video_daily_metrics WHERE video_id = ? ORDER BY metric_date ASC",
            (video_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_similar_videos_baseline(
        self,
        video_id: str,
        *,
        creator_id: str | None = None,
        limit: int = 10,
    ) -> dict[str, Any] | None:
        v_row = self._check_video_access(video_id, creator_id)
        if v_row is None:
            return None
        owner_id = str(v_row["creator_id"])
        category = str(v_row["category"])
        published_at = str(v_row["published_at"])
        peers = self.conn.execute(
            """
            SELECT v.video_id, v.title, v.published_date, v.topic_cluster,
                   s.impressions, s.clicks, s.views, s.ctr, s.completion_rate,
                   s.retention_5s, s.avg_watch_sec, s.likes, s.favorites,
                   s.comments, s.shares
            FROM platform_videos v
            JOIN video_snapshots_24h s ON s.video_id = v.video_id
            WHERE v.creator_id = ?
              AND v.category = ?
              AND v.video_id != ?
              AND v.published_at < ?
              AND v.is_original = 1
              AND v.visibility = 'public'
            ORDER BY v.published_at DESC
            LIMIT ?
            """,
            (owner_id, category, video_id, published_at, max(1, min(limit, 30))),
        ).fetchall()
        if not peers:
            return {"sample_size": 0, "peer_video_ids": [], "means": {}}
        n = len(peers)

        def _avg(key: str) -> float:
            return sum(float(r[key]) for r in peers) / n

        def _avg_rate(num_key: str) -> float:
            return sum(float(r[num_key]) / max(1.0, float(r["views"])) for r in peers) / n

        return {
            "sample_size": n,
            "peer_video_ids": [str(r["video_id"]) for r in peers],
            "means": {
                "impressions": round(_avg("impressions"), 1),
                "clicks": round(_avg("clicks"), 1),
                "views": round(_avg("views"), 1),
                "ctr": round(_avg("ctr"), 6),
                "completion_rate": round(_avg("completion_rate"), 4),
                "retention_5s": round(_avg("retention_5s"), 4),
                "avg_watch_sec": round(_avg("avg_watch_sec"), 2),
                "like_rate": round(_avg_rate("likes"), 6),
                "favorite_rate": round(_avg_rate("favorites"), 6),
                "comment_rate": round(_avg_rate("comments"), 6),
                "share_rate": round(_avg_rate("shares"), 6),
            },
        }

    def get_video_detail(
        self,
        video_id: str,
        *,
        creator_id: str | None = None,
        baseline_limit: int = 10,
    ) -> dict[str, Any] | None:
        v_row = self._check_video_access(video_id, creator_id)
        if v_row is None:
            return None
        video = dict(v_row)
        video["is_original"] = bool(video["is_original"])
        video["title_has_scenario"] = bool(video["title_has_scenario"])
        video["title_has_number"] = bool(video["title_has_number"])
        video["tags"] = json.loads(video.pop("tags_json") or "[]")
        return {
            "video": video,
            "snapshot_24h": self.get_video_snapshot_24h(video_id, creator_id=creator_id),
            "baseline_similar_videos": self.get_similar_videos_baseline(
                video_id, creator_id=creator_id, limit=baseline_limit
            ),
            "traffic_sources_24h": self.get_video_traffic_sources(
                video_id, window_type="first_24h", creator_id=creator_id
            ),
            "traffic_sources_90d": self.get_video_traffic_sources(
                video_id, window_type="total_90d", creator_id=creator_id
            ),
            "retention_curve": self.get_video_retention_curve(video_id, creator_id=creator_id),
            "audience_segments": self.get_video_audience_segments(video_id, creator_id=creator_id),
            "daily_series": self.get_video_daily_series(video_id, creator_id=creator_id),
        }

    def list_eligibility_rules(self, *, status: str | None = "current") -> list[dict[str, Any]]:
        sql = "SELECT * FROM platform_eligibility_rules WHERE 1=1 "
        params: list[object] = []
        if status:
            sql += "AND status = ? "
            params.append(status)
        sql += "ORDER BY rule_id ASC"
        rows = self.conn.execute(sql, params).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["criteria"] = json.loads(item.pop("criteria_json") or "[]")
            out.append(item)
        return out

    def list_scenarios(
        self,
        *,
        scenario_type: str | None = None,
        flagship_only: bool = False,
        creator_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """QA/Eval manifest reader — keep isolated from Agent diagnosis tools in M10."""
        sql = "SELECT * FROM platform_scenarios WHERE 1=1 "
        params: list[object] = []
        if scenario_type:
            sql += "AND scenario_type = ? "
            params.append(scenario_type)
        if flagship_only:
            sql += "AND is_flagship = 1 "
        if creator_id:
            sql += "AND creator_id = ? "
            params.append(creator_id)
        sql += "ORDER BY is_flagship DESC, scenario_id ASC"
        rows = self.conn.execute(sql, params).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["is_flagship"] = bool(item["is_flagship"])
            item["ground_truth"] = json.loads(item.pop("ground_truth_json") or "{}")
            item["sample_queries"] = json.loads(item.pop("sample_queries_json") or "[]")
            out.append(item)
        return out
