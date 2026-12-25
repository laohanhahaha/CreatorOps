"""Read-only analytical repository & historical time-context governance for KuaiRec."""

from __future__ import annotations

import json
import sqlite3
from datetime import date, timedelta
from typing import Any


class KuaiRecRepository:
    """Read-only data access layer over the independent `kuairec_analytics.sqlite` database."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def get_meta(self) -> dict[str, str]:
        try:
            rows = self.conn.execute("SELECT key, value FROM kuairec_etl_meta").fetchall()
            return {str(r["key"]): str(r["value"]) for r in rows}
        except sqlite3.OperationalError:
            return {}

    def is_ready(self) -> bool:
        meta = self.get_meta()
        return meta.get("etl_status") == "completed"

    def get_data_version(self) -> str:
        return self.get_meta().get("etl_version", "kuairec_uninitialized")

    def get_reference_date(self) -> str:
        meta = self.get_meta()
        if "reference_date" in meta:
            return meta["reference_date"]
        row = self.conn.execute("SELECT MAX(metric_date) AS d FROM kr_video_daily_metrics").fetchone()
        return str(row["d"]) if row and row["d"] else "2020-09-05"

    def get_date_bounds(self, *, author_id: int | None = None) -> tuple[str | None, str | None]:
        if author_id is not None:
            row = self.conn.execute(
                "SELECT MIN(metric_date) AS dmin, MAX(metric_date) AS dmax "
                "FROM kr_video_daily_metrics WHERE author_id = ?",
                (author_id,),
            ).fetchone()
        else:
            row = self.conn.execute(
                "SELECT MIN(metric_date) AS dmin, MAX(metric_date) AS dmax "
                "FROM kr_video_daily_metrics"
            ).fetchone()
        if not row or not row["dmin"]:
            return None, None
        return str(row["dmin"]), str(row["dmax"])

    def get_summary(self) -> dict[str, Any]:
        meta = self.get_meta()
        ready = meta.get("etl_status") == "completed"
        if not ready:
            return {"ready": False, "data_source": "kuairec_real"}
        quality = json.loads(meta.get("quality_report_json") or "{}")
        demo_authors = self.list_demo_authors()
        return {
            "ready": True,
            "data_source": "kuairec_real",
            "data_version": meta.get("etl_version"),
            "zenodo_record": meta.get("zenodo_record"),
            "license": meta.get("license"),
            "citation": meta.get("citation"),
            "date_min": meta.get("date_min"),
            "date_max": meta.get("date_max"),
            "reference_date": meta.get("reference_date"),
            "collect_available_from": meta.get("collect_available_from", "2020-07-28"),
            "counts": quality.get("counts", {}),
            "checks": quality.get("checks", {}),
            "demo_authors": demo_authors,
        }

    def list_demo_authors(self, *, limit: int = 20) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT author_id, creator_key, display_name, primary_category, category_count,
                   video_count, daily_row_count, active_days, first_date, last_date,
                   total_shows, total_plays, total_follows, total_likes, total_collects,
                   is_demo_creator, demo_note
            FROM kr_authors
            WHERE is_demo_creator = 1
            ORDER BY video_count DESC, total_plays DESC
            LIMIT ?
            """,
            (max(1, min(limit, 100)),),
        ).fetchall()
        return [
            {
                **dict(r),
                "is_demo_creator": bool(r["is_demo_creator"]),
                "data_source": "kuairec_real",
                "is_historical_dataset": True,
            }
            for r in rows
        ]

    @staticmethod
    def parse_author_id(creator_key_or_id: str | int) -> int | None:
        if isinstance(creator_key_or_id, int):
            return creator_key_or_id
        s = str(creator_key_or_id).strip()
        if s.startswith("kr_author_"):
            tail = s[len("kr_author_") :]
            return int(tail) if tail.isdigit() else None
        return int(s) if s.isdigit() else None

    def get_author_profile(self, creator_key_or_id: str | int) -> dict[str, Any] | None:
        aid = self.parse_author_id(creator_key_or_id)
        if aid is None:
            return None
        row = self.conn.execute(
            "SELECT * FROM kr_authors WHERE author_id = ?", (aid,)
        ).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["is_demo_creator"] = bool(d["is_demo_creator"])
        d["data_source"] = "kuairec_real"
        d["data_version"] = self.get_data_version()
        d["reference_date"] = d.get("last_date") or self.get_reference_date()
        d["is_historical_dataset"] = True
        d["sample_scope_note"] = (
            "该数据来自快手公开历史数据集 KuaiRec（2020-07-05 至 2020-09-05），"
            "仅覆盖样本作品的逐日运营指标，不代表创作者完整后台全量数据或当前实时数据。"
        )
        return d

    def list_author_videos(
        self,
        author_id: int,
        *,
        limit: int = 50,
        category: str | None = None,
    ) -> list[dict[str, Any]]:
        sql = """
            SELECT s.video_id, s.author_id, s.caption, s.manual_cover_text,
                   s.category, s.category_l2, s.category_l3,
                   s.video_duration_sec, s.duration_bucket, s.upload_dt,
                   s.video_type, s.visible_status, s.obs_days, s.obs_continuity_ratio,
                   s.first_date, s.last_date, s.shows, s.plays, s.valid_plays,
                   s.complete_plays, s.likes, s.comments, s.shares,
                   s.collects_non_null_sum, s.collect_obs_days,
                   s.new_follows, s.cancel_follows, s.net_follows,
                   s.play_to_show_ratio, s.completion_rate, s.valid_play_rate,
                   s.like_rate, s.collect_rate, s.follows_per_1000_plays,
                   v.topic_tags_json, v.video_tag_name
            FROM v_kr_video_summary s
            JOIN kr_videos v ON v.video_id = s.video_id
            WHERE s.author_id = ?
        """
        params: list[Any] = [author_id]
        if category:
            sql += " AND s.category = ?"
            params.append(category)
        sql += " ORDER BY s.plays DESC, s.video_id ASC LIMIT ?"
        params.append(max(1, min(limit, 200)))
        rows = self.conn.execute(sql, params).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["video_id"] = str(item["video_id"])
            item["topic_tags"] = json.loads(item.pop("topic_tags_json") or "[]")
            out.append(item)
        return out

    def get_video_detail(
        self, video_id: int | str, *, author_id: int | None = None
    ) -> dict[str, Any] | None:
        """Scope creator requests before loading details. Public comparisons omit the author."""
        vid = int(str(video_id).strip())
        predicate = "video_id = ?"
        params = [vid]
        if author_id is not None:
            predicate += " AND author_id = ?"
            params.append(author_id)
        vrow = self.conn.execute("SELECT * FROM kr_videos WHERE " + predicate, params).fetchone()
        if vrow is None:
            return None
        srow = self.conn.execute(
            "SELECT * FROM v_kr_video_summary WHERE " + predicate, params
        ).fetchone()
        raw_cats = [
            dict(r)
            for r in self.conn.execute(
                "SELECT category_id, category_name, category_level, prob, root_name, parent_name "
                "FROM kr_video_raw_categories WHERE video_id = ? ORDER BY category_level ASC, prob DESC",
                (vid,),
            ).fetchall()
        ]
        interactions = [
            dict(r)
            for r in self.conn.execute(
                "SELECT * FROM kr_video_interaction_summary WHERE video_id = ?",
                (vid,),
            ).fetchall()
        ]
        video = dict(vrow)
        video["topic_tags"] = json.loads(video.pop("topic_tags_json") or "[]")
        video["item_cat_ids"] = json.loads(video.pop("item_cat_ids_json") or "[]")
        return {
            "data_source": "kuairec_real",
            "video": video,
            "summary": dict(srow) if srow else None,
            "raw_categories": raw_cats,
            "sampled_user_interactions": interactions,
            "sampled_interaction_note": (
                "sampled_user_interactions 来自 KuaiRec 抽样用户交互矩阵（small_matrix=1,411用户 / "
                "big_matrix=7,176用户），与 item_daily_features 全站逐日统计口径不同，不可混用。"
            ),
        }

    def resolve_time_window(
        self,
        *,
        range_type: str = "relative",
        days: int | None = 30,
        start_date: str | None = None,
        end_date: str | None = None,
        author_id: int | None = None,
    ) -> dict[str, Any]:
        """Resolve relative/absolute windows against actual KuaiRec historical dates with gap checks."""
        dmin, dmax = self.get_date_bounds(author_id=author_id)
        ds_min, ds_max = self.get_date_bounds(author_id=None)
        ref_end = dmax or ds_max or self.get_reference_date()
        ref_start = dmin or ds_min or ref_end

        if range_type == "all":
            eff_start, eff_end = ref_start, ref_end
        elif range_type == "absolute":
            eff_start = start_date or ref_start
            eff_end = end_date or ref_end
        else:
            span = max(1, min(int(days or 30), 365))
            eff_end = end_date or ref_end
            eff_start = (date.fromisoformat(eff_end) - timedelta(days=span - 1)).isoformat()
            if eff_start < ref_start:
                eff_start = ref_start

        if eff_start > eff_end:
            eff_start, eff_end = eff_end, eff_start

        s_d = date.fromisoformat(eff_start)
        e_d = date.fromisoformat(eff_end)
        window_days = (e_d - s_d).days + 1
        prev_end_d = s_d - timedelta(days=1)
        prev_start_d = prev_end_d - timedelta(days=window_days - 1)

        # Observed calendar dates inside requested window
        if author_id is not None:
            obs_rows = self.conn.execute(
                "SELECT DISTINCT metric_date FROM kr_video_daily_metrics "
                "WHERE author_id = ? AND metric_date BETWEEN ? AND ? ORDER BY metric_date ASC",
                (author_id, eff_start, eff_end),
            ).fetchall()
        else:
            obs_rows = self.conn.execute(
                "SELECT DISTINCT metric_date FROM kr_video_daily_metrics "
                "WHERE metric_date BETWEEN ? AND ? ORDER BY metric_date ASC",
                (eff_start, eff_end),
            ).fetchall()
        obs_set = {str(r["metric_date"]) for r in obs_rows}
        expected_dates = [(s_d + timedelta(days=i)).isoformat() for i in range(window_days)]
        missing_dates = [d for d in expected_dates if d not in obs_set]

        collect_from = self.get_meta().get("collect_available_from", "2020-07-28")
        warnings: list[str] = []
        if eff_start < collect_from:
            warnings.append(
                f"收藏类指标（collect_cnt / collect_rate）在 KuaiRec 中仅自 {collect_from} 起有记录，"
                f"{eff_start} 至 {min(eff_end, '2020-07-27')} 期间为缺失（NULL，非 0）。"
            )
        if missing_dates:
            warnings.append(
                f"所选窗口共 {window_days} 个自然日，实际观测到 {len(obs_set)} 天，缺失 {len(missing_dates)} 天。"
            )

        return {
            "data_source": "kuairec_real",
            "is_historical_dataset": True,
            "reference_date": ref_end,
            "dataset_date_range": {"start": ds_min, "end": ds_max},
            "scope_date_range": {"start": ref_start, "end": ref_end},
            "start_date": eff_start,
            "end_date": eff_end,
            "window_days": window_days,
            "observed_days": len(obs_set),
            "missing_dates_count": len(missing_dates),
            "missing_dates_sample": missing_dates[:10],
            "previous_period": {
                "start_date": prev_start_d.isoformat(),
                "end_date": prev_end_d.isoformat(),
                "window_days": window_days,
                "within_available_data": prev_start_d.isoformat() >= ref_start,
            },
            "collect_available_from": collect_from,
            "warnings": warnings,
        }

    def get_data_coverage(
        self,
        *,
        author_id: int | None = None,
        video_id: int | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, Any]:
        """Inspect actual data availability, sample counts, missing dates, and field limits."""
        where = ["1=1"]
        params: list[Any] = []
        if author_id is not None:
            where.append("d.author_id = ?")
            params.append(author_id)
        if video_id is not None:
            where.append("d.video_id = ?")
            params.append(video_id)
        if start_date:
            where.append("d.metric_date >= ?")
            params.append(start_date)
        if end_date:
            where.append("d.metric_date <= ?")
            params.append(end_date)
        wsql = " AND ".join(where)

        row = self.conn.execute(
            f"""
            SELECT COUNT(*) AS daily_rows,
                   COUNT(DISTINCT d.video_id) AS video_count,
                   COUNT(DISTINCT d.author_id) AS author_count,
                   COUNT(DISTINCT d.metric_date) AS observed_days,
                   MIN(d.metric_date) AS min_date,
                   MAX(d.metric_date) AS max_date,
                   SUM(d.play_cnt) AS total_plays,
                   SUM(CASE WHEN d.collect_cnt IS NOT NULL THEN 1 ELSE 0 END) AS collect_non_null_rows
            FROM kr_video_daily_metrics d
            WHERE {wsql}
            """,
            params,
        ).fetchone()
        cats = [
            {"category": str(r["cat"]), "video_count": int(r["cnt"])}
            for r in self.conn.execute(
                f"""
                SELECT v.first_level_category_name AS cat, COUNT(DISTINCT v.video_id) AS cnt
                FROM kr_video_daily_metrics d
                JOIN kr_videos v ON v.video_id = d.video_id
                WHERE {wsql}
                GROUP BY v.first_level_category_name
                ORDER BY cnt DESC LIMIT 15
                """,
                params,
            ).fetchall()
        ]
        min_d = str(row["min_date"]) if row and row["min_date"] else None
        max_d = str(row["max_date"]) if row and row["max_date"] else None
        span = (
            (date.fromisoformat(max_d) - date.fromisoformat(min_d)).days + 1
            if (min_d and max_d)
            else 0
        )
        obs = int(row["observed_days"] or 0) if row else 0
        collect_from = self.get_meta().get("collect_available_from", "2020-07-28")
        return {
            "data_source": "kuairec_real",
            "data_version": self.get_data_version(),
            "is_historical_dataset": True,
            "reference_date": max_d or self.get_reference_date(),
            "date_range": {"start": min_d, "end": max_d},
            "calendar_span_days": span,
            "observed_days": obs,
            "missing_days": max(0, span - obs),
            "daily_rows": int(row["daily_rows"] or 0) if row else 0,
            "video_count": int(row["video_count"] or 0) if row else 0,
            "author_count": int(row["author_count"] or 0) if row else 0,
            "total_plays": int(row["total_plays"] or 0) if row else 0,
            "collect_available_from": collect_from,
            "collect_non_null_rows": int(row["collect_non_null_rows"] or 0) if row else 0,
            "top_categories": cats,
            "available_dimensions": [
                "date",
                "video",
                "author",
                "category",
                "category_l2",
                "category_l3",
                "duration_bucket",
                "upload_date",
                "lifecycle_stage",
                "video_type",
            ],
            "unavailable_fields": [
                "traffic_source_channels (KuaiRec未提供分渠道曝光/播放)",
                "second_level_retention_curve (KuaiRec未提供逐秒留存曲线，仅有完播/长播/短播/平均进度)",
                "true_click_through_rate (show_cnt与play_cnt存在自动播放/重复播放导致play_cnt>show_cnt，仅提供播放曝光比而非CTR)",
                "account_total_followers (仅提供视频关联新增/取关数，不含作者后台历史总粉丝基数)",
            ],
            "sample_scope_note": (
                "KuaiRec 为快手 2020-07-05 至 2020-09-05 公开历史样本数据集，非实时运营后台；"
                "单作者样本作品数有限，不代表作者全量历史投稿。"
            ),
        }
