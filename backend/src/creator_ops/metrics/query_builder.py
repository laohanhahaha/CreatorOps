"""Deterministic, parameterized SafeQueryBuilder compiling StructuredQuerySpec into SQL."""

from __future__ import annotations

import contextlib
import sqlite3
import time
from datetime import date, timedelta
from typing import Any

from creator_ops.data_sources import DataSourceRouter, ResolvedCreatorContext

from .cache import AnalyticsQueryCache
from .evidence import DataEvidence, make_evidence_id
from .query_protocol import FilterSpec, StructuredQuerySpec
from .registry import DimensionSpec, MetricRegistry, MetricSpec, get_metric_registry

_LIFECYCLE_CASE_KR = """CASE
    WHEN d.days_since_upload IS NULL OR d.days_since_upload < 0 THEN 'unknown'
    WHEN d.days_since_upload <= 3 THEN 'day_0_3'
    WHEN d.days_since_upload <= 7 THEN 'day_4_7'
    WHEN d.days_since_upload <= 14 THEN 'day_8_14'
    WHEN d.days_since_upload <= 30 THEN 'day_15_30'
    ELSE 'day_31_plus'
END"""

_LIFECYCLE_CASE_SIM = """CASE
    WHEN d.days_since_publish IS NULL OR d.days_since_publish < 0 THEN 'unknown'
    WHEN d.days_since_publish <= 3 THEN 'day_0_3'
    WHEN d.days_since_publish <= 7 THEN 'day_4_7'
    WHEN d.days_since_publish <= 14 THEN 'day_8_14'
    WHEN d.days_since_publish <= 30 THEN 'day_15_30'
    ELSE 'day_31_plus'
END"""

_DURATION_BUCKET_SIM = """CASE
    WHEN v.duration_sec IS NULL OR v.duration_sec <= 0 THEN 'unknown'
    WHEN v.duration_sec <= 7 THEN '<=7s'
    WHEN v.duration_sec <= 15 THEN '8-15s'
    WHEN v.duration_sec <= 30 THEN '16-30s'
    WHEN v.duration_sec <= 60 THEN '31-60s'
    ELSE '>60s'
END"""

_KR_DIM_SQL: dict[str, tuple[str, list[tuple[str, str]]]] = {
    "date": ("d.metric_date", []),
    "video": (
        "CAST(v.video_id AS TEXT)",
        [
            ("caption", "COALESCE(v.caption, '')"),
            ("category", "v.first_level_category_name"),
            ("duration_sec", "v.video_duration_sec"),
            ("duration_bucket", "v.duration_bucket"),
            ("upload_dt", "v.upload_dt"),
            ("author_id", "v.author_id"),
        ],
    ),
    "author": ("CAST(d.author_id AS TEXT)", []),
    "category": ("v.first_level_category_name", []),
    "category_l2": ("COALESCE(v.second_level_category_name, '未知')", []),
    "category_l3": ("COALESCE(v.third_level_category_name, '未知')", []),
    "duration_bucket": ("v.duration_bucket", []),
    "upload_date": ("COALESCE(v.upload_dt, 'unknown')", []),
    "lifecycle_stage": (_LIFECYCLE_CASE_KR, []),
    "video_type": ("v.video_type", []),
}

_SIM_DIM_SQL: dict[str, tuple[str, list[tuple[str, str]]]] = {
    "date": ("d.metric_date", []),
    "video": (
        "v.video_id",
        [
            ("caption", "v.title"),
            ("category", "v.category"),
            ("topic_cluster", "v.topic_cluster"),
            ("duration_sec", "v.duration_sec"),
            ("upload_dt", "v.published_date"),
        ],
    ),
    "author": ("d.creator_id", []),
    "category": ("v.category", []),
    "duration_bucket": (_DURATION_BUCKET_SIM, []),
    "upload_date": ("v.published_date", []),
    "lifecycle_stage": (_LIFECYCLE_CASE_SIM, []),
}

_KR_METRIC_SQL: dict[str, str] = {
    "shows": "SUM(d.show_cnt)",
    "plays": "SUM(d.play_cnt)",
    "daily_play_users": "SUM(d.play_user_num)",
    "valid_plays": "SUM(d.valid_play_cnt)",
    "long_plays": "SUM(d.long_time_play_cnt)",
    "short_plays": "SUM(d.short_time_play_cnt)",
    "play_to_show_ratio": (
        "CASE WHEN SUM(d.show_cnt) > 0 "
        "THEN CAST(SUM(d.play_cnt) AS REAL) / SUM(d.show_cnt) ELSE NULL END"
    ),
    "avg_watch_duration_sec": (
        "CASE WHEN SUM(d.play_cnt) > 0 "
        "THEN (CAST(SUM(d.play_duration_ms) AS REAL) / 1000.0) / SUM(d.play_cnt) ELSE NULL END"
    ),
    "avg_play_progress": (
        "CASE WHEN SUM(CASE WHEN d.play_progress IS NOT NULL THEN d.play_cnt ELSE 0 END) > 0 "
        "THEN SUM(CASE WHEN d.play_progress IS NOT NULL THEN d.play_progress * d.play_cnt ELSE 0.0 END) "
        "/ SUM(CASE WHEN d.play_progress IS NOT NULL THEN d.play_cnt ELSE 0 END) ELSE NULL END"
    ),
    "completion_rate": (
        "CASE WHEN SUM(d.play_cnt) > 0 "
        "THEN CAST(SUM(d.complete_play_cnt) AS REAL) / SUM(d.play_cnt) ELSE NULL END"
    ),
    "valid_play_rate": (
        "CASE WHEN SUM(d.play_cnt) > 0 "
        "THEN CAST(SUM(d.valid_play_cnt) AS REAL) / SUM(d.play_cnt) ELSE NULL END"
    ),
    "long_play_rate": (
        "CASE WHEN SUM(d.play_cnt) > 0 "
        "THEN CAST(SUM(d.long_time_play_cnt) AS REAL) / SUM(d.play_cnt) ELSE NULL END"
    ),
    "short_play_rate": (
        "CASE WHEN SUM(d.play_cnt) > 0 "
        "THEN CAST(SUM(d.short_time_play_cnt) AS REAL) / SUM(d.play_cnt) ELSE NULL END"
    ),
    "likes": "SUM(d.like_cnt)",
    "like_rate": (
        "CASE WHEN SUM(d.play_cnt) > 0 "
        "THEN CAST(SUM(d.like_cnt) AS REAL) / SUM(d.play_cnt) ELSE NULL END"
    ),
    "comments": "SUM(d.comment_cnt)",
    "comment_rate": (
        "CASE WHEN SUM(d.play_cnt) > 0 "
        "THEN CAST(SUM(d.comment_cnt) AS REAL) / SUM(d.play_cnt) ELSE NULL END"
    ),
    "collects": "CASE WHEN COUNT(d.collect_cnt) > 0 THEN SUM(d.collect_cnt) ELSE NULL END",
    "collect_rate": (
        "CASE WHEN SUM(CASE WHEN d.collect_cnt IS NOT NULL THEN d.play_cnt ELSE 0 END) > 0 "
        "THEN CAST(SUM(CASE WHEN d.collect_cnt IS NOT NULL THEN d.collect_cnt ELSE 0 END) AS REAL) "
        "/ SUM(CASE WHEN d.collect_cnt IS NOT NULL THEN d.play_cnt ELSE 0 END) ELSE NULL END"
    ),
    "shares": "SUM(d.share_cnt)",
    "share_rate": (
        "CASE WHEN SUM(d.play_cnt) > 0 "
        "THEN CAST(SUM(d.share_cnt) AS REAL) / SUM(d.play_cnt) ELSE NULL END"
    ),
    "engagement_rate": (
        "CASE WHEN SUM(d.play_cnt) > 0 "
        "THEN CAST(SUM(d.like_cnt) + SUM(d.comment_cnt) + SUM(d.share_cnt) + SUM(COALESCE(d.collect_cnt, 0)) AS REAL) "
        "/ SUM(d.play_cnt) ELSE NULL END"
    ),
    "new_follows": "SUM(d.follow_cnt)",
    "cancel_follows": "SUM(d.cancel_follow_cnt)",
    "net_follows": "SUM(d.follow_cnt) - SUM(d.cancel_follow_cnt)",
    "follows_per_1000_plays": (
        "CASE WHEN SUM(d.play_cnt) > 0 "
        "THEN CAST(SUM(d.follow_cnt) AS REAL) * 1000.0 / SUM(d.play_cnt) ELSE NULL END"
    ),
}

_KR_RATIO_NUM_DEN: dict[str, tuple[str, str, float]] = {
    "play_to_show_ratio": ("SUM(d.play_cnt)", "SUM(d.show_cnt)", 1.0),
    "avg_watch_duration_sec": ("SUM(d.play_duration_ms) / 1000.0", "SUM(d.play_cnt)", 1.0),
    "avg_play_progress": (
        "SUM(CASE WHEN d.play_progress IS NOT NULL THEN d.play_progress * d.play_cnt ELSE 0.0 END)",
        "SUM(CASE WHEN d.play_progress IS NOT NULL THEN d.play_cnt ELSE 0 END)",
        1.0,
    ),
    "completion_rate": ("SUM(d.complete_play_cnt)", "SUM(d.play_cnt)", 1.0),
    "valid_play_rate": ("SUM(d.valid_play_cnt)", "SUM(d.play_cnt)", 1.0),
    "long_play_rate": ("SUM(d.long_time_play_cnt)", "SUM(d.play_cnt)", 1.0),
    "short_play_rate": ("SUM(d.short_time_play_cnt)", "SUM(d.play_cnt)", 1.0),
    "like_rate": ("SUM(d.like_cnt)", "SUM(d.play_cnt)", 1.0),
    "comment_rate": ("SUM(d.comment_cnt)", "SUM(d.play_cnt)", 1.0),
    "collect_rate": (
        "SUM(CASE WHEN d.collect_cnt IS NOT NULL THEN d.collect_cnt ELSE 0 END)",
        "SUM(CASE WHEN d.collect_cnt IS NOT NULL THEN d.play_cnt ELSE 0 END)",
        1.0,
    ),
    "share_rate": ("SUM(d.share_cnt)", "SUM(d.play_cnt)", 1.0),
    "engagement_rate": (
        "SUM(d.like_cnt) + SUM(d.comment_cnt) + SUM(d.share_cnt) + SUM(COALESCE(d.collect_cnt, 0))",
        "SUM(d.play_cnt)",
        1.0,
    ),
    "follows_per_1000_plays": ("SUM(d.follow_cnt)", "SUM(d.play_cnt)", 1000.0),
}

_SIM_METRIC_SQL: dict[str, str] = {
    "shows": "SUM(d.impressions)",
    "plays": "SUM(d.views)",
    "play_to_show_ratio": (
        "CASE WHEN SUM(d.impressions) > 0 "
        "THEN CAST(SUM(d.views) AS REAL) / SUM(d.impressions) ELSE NULL END"
    ),
    "ctr": (
        "CASE WHEN SUM(d.impressions) > 0 "
        "THEN CAST(SUM(d.clicks) AS REAL) / SUM(d.impressions) ELSE NULL END"
    ),
    "avg_watch_duration_sec": (
        "CASE WHEN SUM(d.views) > 0 "
        "THEN CAST(SUM(d.watch_time_sec) AS REAL) / SUM(d.views) ELSE NULL END"
    ),
    "completion_rate": (
        "CASE WHEN SUM(d.views) > 0 "
        "THEN SUM(COALESCE(s.completion_rate, 0.0) * d.views) / SUM(d.views) ELSE NULL END"
    ),
    "likes": "SUM(d.likes)",
    "like_rate": (
        "CASE WHEN SUM(d.views) > 0 "
        "THEN CAST(SUM(d.likes) AS REAL) / SUM(d.views) ELSE NULL END"
    ),
    "comments": "SUM(d.comments)",
    "comment_rate": (
        "CASE WHEN SUM(d.views) > 0 "
        "THEN CAST(SUM(d.comments) AS REAL) / SUM(d.views) ELSE NULL END"
    ),
    "collects": "SUM(d.favorites)",
    "collect_rate": (
        "CASE WHEN SUM(d.views) > 0 "
        "THEN CAST(SUM(d.favorites) AS REAL) / SUM(d.views) ELSE NULL END"
    ),
    "shares": "SUM(d.shares)",
    "share_rate": (
        "CASE WHEN SUM(d.views) > 0 "
        "THEN CAST(SUM(d.shares) AS REAL) / SUM(d.views) ELSE NULL END"
    ),
    "engagement_rate": (
        "CASE WHEN SUM(d.views) > 0 "
        "THEN CAST(SUM(d.likes) + SUM(d.comments) + SUM(d.shares) + SUM(d.favorites) AS REAL) / SUM(d.views) "
        "ELSE NULL END"
    ),
    "new_follows": "SUM(d.new_followers)",
    "cancel_follows": "SUM(d.unfollows)",
    "net_follows": "SUM(d.new_followers) - SUM(d.unfollows)",
    "follows_per_1000_plays": (
        "CASE WHEN SUM(d.views) > 0 "
        "THEN CAST(SUM(d.new_followers) AS REAL) * 1000.0 / SUM(d.views) ELSE NULL END"
    ),
}

_SIM_RATIO_NUM_DEN: dict[str, tuple[str, str, float]] = {
    "play_to_show_ratio": ("SUM(d.views)", "SUM(d.impressions)", 1.0),
    "ctr": ("SUM(d.clicks)", "SUM(d.impressions)", 1.0),
    "avg_watch_duration_sec": ("SUM(d.watch_time_sec)", "SUM(d.views)", 1.0),
    "completion_rate": ("SUM(COALESCE(s.completion_rate, 0.0) * d.views)", "SUM(d.views)", 1.0),
    "like_rate": ("SUM(d.likes)", "SUM(d.views)", 1.0),
    "comment_rate": ("SUM(d.comments)", "SUM(d.views)", 1.0),
    "collect_rate": ("SUM(d.favorites)", "SUM(d.views)", 1.0),
    "share_rate": ("SUM(d.shares)", "SUM(d.views)", 1.0),
    "engagement_rate": (
        "SUM(d.likes) + SUM(d.comments) + SUM(d.shares) + SUM(d.favorites)",
        "SUM(d.views)",
        1.0,
    ),
    "follows_per_1000_plays": ("SUM(d.new_followers)", "SUM(d.views)", 1000.0),
}

_KR_FILTER_SQL: dict[str, str] = {
    "video_id": "CAST(v.video_id AS TEXT)",
    "category": "v.first_level_category_name",
    "category_l2": "v.second_level_category_name",
    "category_l3": "v.third_level_category_name",
    "duration_bucket": "v.duration_bucket",
    "video_duration_seconds": "v.video_duration_sec",
    "video_duration_sec": "v.video_duration_sec",
    "upload_date": "v.upload_dt",
    "video_type": "v.video_type",
    "visible_status": "v.visible_status",
    "lifecycle_stage": _LIFECYCLE_CASE_KR,
    "days_since_upload": "d.days_since_upload",
    "caption": "COALESCE(v.caption, '')",
    "video_tag_name": "COALESCE(v.video_tag_name, '')",
    "raw_category": "__RAW_CATEGORY_EXISTS__",
}

_SIM_FILTER_SQL: dict[str, str] = {
    "video_id": "v.video_id",
    "category": "v.category",
    "topic_cluster": "v.topic_cluster",
    "series_name": "v.series_name",
    "cover_style": "v.cover_style",
    "duration_bucket": _DURATION_BUCKET_SIM,
    "video_duration_seconds": "v.duration_sec",
    "video_duration_sec": "v.duration_sec",
    "upload_date": "v.published_date",
    "lifecycle_stage": _LIFECYCLE_CASE_SIM,
    "days_since_upload": "d.days_since_publish",
    "caption": "v.title",
}

_OP_SQL: dict[str, str] = {
    "eq": "=",
    "neq": "!=",
    "gt": ">",
    "gte": ">=",
    "lt": "<",
    "lte": "<=",
}


def _compile_predicate(
    f: FilterSpec,
    col_sql: str,
    params: list[Any],
    *,
    is_kuairec: bool,
) -> str:
    if col_sql == "__RAW_CATEGORY_EXISTS__":
        if not is_kuairec:
            raise ValueError("Filter 'raw_category' is only available on KuaiRec data source.")
        if f.operator in ("eq", "contains"):
            val = f"%{f.value}%" if f.operator == "contains" else str(f.value)
            op = "LIKE" if f.operator == "contains" else "="
            params.append(val)
            return (
                f"EXISTS (SELECT 1 FROM kr_video_raw_categories rc "
                f"WHERE rc.video_id = v.video_id AND rc.category_name {op} ?)"
            )
        if f.operator == "in" and isinstance(f.value, list) and f.value:
            ph = ",".join("?" for _ in f.value)
            params.extend(str(x) for x in f.value)
            return (
                f"EXISTS (SELECT 1 FROM kr_video_raw_categories rc "
                f"WHERE rc.video_id = v.video_id AND rc.category_name IN ({ph}))"
            )
        raise ValueError(f"Unsupported operator '{f.operator}' for raw_category filter.")

    if f.operator in _OP_SQL:
        val = str(f.value) if col_sql.startswith("CAST(") else f.value
        params.append(val)
        return f"{col_sql} {_OP_SQL[f.operator]} ?"
    if f.operator == "contains":
        params.append(f"%{f.value}%")
        return f"{col_sql} LIKE ?"
    if f.operator in ("in", "not_in"):
        if not isinstance(f.value, list) or not f.value:
            raise ValueError(f"Operator '{f.operator}' requires a non-empty list value.")
        ph = ",".join("?" for _ in f.value)
        vals = [str(x) if col_sql.startswith("CAST(") else x for x in f.value]
        params.extend(vals)
        kw = "IN" if f.operator == "in" else "NOT IN"
        return f"{col_sql} {kw} ({ph})"
    raise ValueError(f"Unsupported filter operator '{f.operator}'.")


class SafeQueryBuilder:
    """Compiles StructuredQuerySpec into safe parameterized SQLite queries across dual sources."""

    def __init__(
        self,
        router: DataSourceRouter,
        *,
        registry: MetricRegistry | None = None,
        cache: AnalyticsQueryCache | None = None,
    ) -> None:
        self.router = router
        self.registry = registry or get_metric_registry()
        self.cache = cache or AnalyticsQueryCache()

    def _resolve_target_source(
        self,
        spec: StructuredQuerySpec,
        creator_ctx: ResolvedCreatorContext,
    ) -> tuple[str, str, sqlite3.Connection, int | None]:
        if spec.data_source == "kuairec_real" or (
            spec.data_source == "auto" and creator_ctx.data_source == "kuairec_real"
        ):
            if not self.router.kuairec_ready or self.router.kuairec_repo is None:
                raise RuntimeError("KuaiRec analytics database is not initialized.")
            return (
                "kuairec_real",
                self.router.kuairec_repo.get_data_version(),
                self.router.kuairec_repo.conn,
                creator_ctx.author_id,
            )

        if spec.data_source == "platform_simulated" or creator_ctx.data_source == "platform_simulated":
            seed_ver = self.router.platform_repo.get_seed_meta().get("seed_version", "platform_sim_v1")
            return (
                "platform_simulated",
                str(seed_ver),
                self.router.platform_repo.conn,
                None,
            )

        raise RuntimeError(f"Unable to resolve data source '{spec.data_source}'.")

    def _resolve_window(
        self,
        spec: StructuredQuerySpec,
        *,
        data_source: str,
        creator_ctx: ResolvedCreatorContext,
        author_id: int | None,
    ) -> dict[str, Any]:
        tr = spec.time_range
        if data_source == "kuairec_real" and self.router.kuairec_repo is not None:
            scoped_aid = author_id if spec.scope == "creator" else None
            return self.router.kuairec_repo.resolve_time_window(
                range_type=tr.type,
                days=tr.days,
                start_date=tr.start_date,
                end_date=tr.end_date,
                author_id=scoped_aid,
            )

        # Simulated platform DB time resolution
        ref_end = creator_ctx.reference_date
        row = self.router.platform_repo.conn.execute(
            "SELECT MIN(metric_date) AS dmin, MAX(metric_date) AS dmax "
            "FROM video_daily_metrics WHERE creator_id = ?",
            (creator_ctx.creator_id,),
        ).fetchone()
        ref_start = str(row["dmin"]) if row and row["dmin"] else ref_end
        if row and row["dmax"] and str(row["dmax"]) < ref_end:
            ref_end = str(row["dmax"])
        if tr.type == "all":
            eff_start, eff_end = ref_start, ref_end
        elif tr.type == "absolute":
            eff_start = tr.start_date or ref_start
            eff_end = tr.end_date or ref_end
        else:
            span = max(1, min(int(tr.days or 30), 365))
            eff_end = tr.end_date or ref_end
            eff_start = (date.fromisoformat(eff_end) - timedelta(days=span - 1)).isoformat()
            if eff_start < ref_start:
                eff_start = ref_start
        if eff_start > eff_end:
            eff_start, eff_end = eff_end, eff_start
        s_d = date.fromisoformat(eff_start)
        e_d = date.fromisoformat(eff_end)
        window_days = (e_d - s_d).days + 1
        prev_end = s_d - timedelta(days=1)
        prev_start = prev_end - timedelta(days=window_days - 1)
        return {
            "data_source": "platform_simulated",
            "is_historical_dataset": False,
            "reference_date": ref_end,
            "scope_date_range": {"start": ref_start, "end": ref_end},
            "start_date": eff_start,
            "end_date": eff_end,
            "window_days": window_days,
            "observed_days": window_days,
            "missing_dates_count": 0,
            "previous_period": {
                "start_date": prev_start.isoformat(),
                "end_date": prev_end.isoformat(),
                "window_days": window_days,
                "within_available_data": prev_start.isoformat() >= ref_start,
            },
            "warnings": [],
        }

    def _build_where_clause(
        self,
        spec: StructuredQuerySpec,
        *,
        data_source: str,
        creator_ctx: ResolvedCreatorContext,
        author_id: int | None,
        start_date: str | None,
        end_date: str | None,
    ) -> tuple[str, list[Any]]:
        is_kr = data_source == "kuairec_real"
        where: list[str] = ["1=1"]
        params: list[Any] = []

        if is_kr:
            if spec.scope == "creator":
                if author_id is None:
                    raise PermissionError(
                        "Cannot scope KuaiRec creator query without a valid KuaiRec author context; "
                        "set scope='public_benchmark' for public KuaiRec dataset queries."
                    )
                where.append("d.author_id = ?")
                params.append(author_id)
        else:
            # Strict tenant isolation: simulated accounts can NEVER query across creators.
            where.append("d.creator_id = ?")
            params.append(creator_ctx.creator_id)

        if spec.time_range.type == "lifecycle":
            lc_col = "d.days_since_upload" if is_kr else "d.days_since_publish"
            if spec.time_range.min_lifecycle_day is not None:
                where.append(f"{lc_col} >= ?")
                params.append(int(spec.time_range.min_lifecycle_day))
            if spec.time_range.max_lifecycle_day is not None:
                where.append(f"{lc_col} <= ?")
                params.append(int(spec.time_range.max_lifecycle_day))
        else:
            if start_date:
                where.append("d.metric_date >= ?")
                params.append(start_date)
            if end_date:
                where.append("d.metric_date <= ?")
                params.append(end_date)

        if spec.exclude_video_ids:
            vid_col = "CAST(v.video_id AS TEXT)" if is_kr else "v.video_id"
            ph = ",".join("?" for _ in spec.exclude_video_ids)
            where.append(f"{vid_col} NOT IN ({ph})")
            params.extend(spec.exclude_video_ids)

        fmap = _KR_FILTER_SQL if is_kr else _SIM_FILTER_SQL
        for flt in spec.filters:
            col_sql = fmap.get(flt.field)
            if col_sql is None:
                raise ValueError(
                    f"Filter field '{flt.field}' is not supported on '{data_source}'. "
                    f"Allowed fields: {sorted(fmap)}."
                )
            where.append(_compile_predicate(flt, col_sql, params, is_kuairec=is_kr))

        return " AND ".join(where), params

    def _run_single_sql(
        self,
        conn: sqlite3.Connection,
        spec: StructuredQuerySpec,
        metrics: list[MetricSpec],
        dims: list[DimensionSpec],
        *,
        data_source: str,
        creator_ctx: ResolvedCreatorContext,
        author_id: int | None,
        start_date: str | None,
        end_date: str | None,
        override_limit: int | None = None,
        raw_totals: dict[str, Any] | None = None,
    ) -> tuple[list[dict[str, Any]], int, int]:
        is_kr = data_source == "kuairec_real"
        dim_map = _KR_DIM_SQL if is_kr else _SIM_DIM_SQL
        met_map = _KR_METRIC_SQL if is_kr else _SIM_METRIC_SQL

        from_sql = (
            "FROM kr_video_daily_metrics d JOIN kr_videos v ON v.video_id = d.video_id"
            if is_kr
            else (
                "FROM video_daily_metrics d "
                "JOIN platform_videos v ON v.video_id = d.video_id "
                "LEFT JOIN video_snapshots_24h s ON s.video_id = v.video_id"
            )
        )
        where_sql, params = self._build_where_clause(
            spec,
            data_source=data_source,
            creator_ctx=creator_ctx,
            author_id=author_id,
            start_date=start_date,
            end_date=end_date,
        )

        select_parts: list[str] = []
        group_parts: list[str] = []
        for d in dims:
            expr, extras = dim_map[d.dim_id]
            select_parts.append(f"{expr} AS {d.dim_id}")
            group_parts.append(expr)
            for alias, e_sql in extras:
                select_parts.append(f"MAX({e_sql}) AS {alias}")

        select_parts.append("COUNT(*) AS _daily_rows")
        select_parts.append("COUNT(DISTINCT d.video_id) AS _video_count")
        select_parts.append("COUNT(DISTINCT d.metric_date) AS _observed_days")

        has_date_dim = any(d.dim_id == "date" for d in dims)
        for m in metrics:
            if m.metric_id == "daily_play_users" and not has_date_dim and is_kr:
                # Non-additive daily UV across multiple days: compute daily avg, never sum UV!
                select_parts.append(
                    "CASE WHEN COUNT(DISTINCT d.metric_date) > 0 "
                    "THEN CAST(SUM(d.play_user_num) AS REAL) / COUNT(DISTINCT d.metric_date) "
                    "ELSE NULL END AS daily_play_users"
                )
            else:
                select_parts.append(f"{met_map[m.metric_id]} AS {m.metric_id}")

        sql = f"SELECT {', '.join(select_parts)} {from_sql} WHERE {where_sql}"
        if group_parts:
            sql += f" GROUP BY {', '.join(group_parts)}"

        # Post-aggregation HAVING predicates
        having_parts: list[str] = []
        for hv in spec.having:
            hm = self.registry.resolve_metric(hv.field)
            if hm.metric_id not in met_map:
                raise ValueError(f"HAVING metric '{hm.metric_id}' not supported on '{data_source}'.")
            if hv.operator not in _OP_SQL:
                raise ValueError(f"HAVING supports numeric operators only: {sorted(_OP_SQL)}.")
            having_parts.append(f"({met_map[hm.metric_id]}) {_OP_SQL[hv.operator]} ?")
            params.append(float(hv.value))
        if having_parts:
            sql += f" HAVING {' AND '.join(having_parts)}"

        # Safe ORDER BY
        order_parts: list[str] = []
        valid_aliases = {d.dim_id for d in dims} | {m.metric_id for m in metrics}
        for ob in spec.order_by:
            target = ob.metric.strip()
            try:
                target = self.registry.resolve_metric(target).metric_id
            except KeyError:
                with contextlib.suppress(KeyError):
                    target = self.registry.resolve_dimension(target).dim_id
            if target in valid_aliases:
                dir_kw = "ASC" if ob.direction == "asc" else "DESC"
                order_parts.append(f"{target} IS NULL ASC, {target} {dir_kw}")
        if not order_parts:
            if has_date_dim:
                order_parts.append("date ASC")
            elif dims:
                order_parts.append(f"{metrics[0].metric_id} IS NULL ASC, {metrics[0].metric_id} DESC")
        if order_parts:
            sql += f" ORDER BY {', '.join(order_parts)}"

        eff_limit = override_limit if override_limit is not None else spec.limit
        sql += " LIMIT ?"
        params.append(max(1, min(eff_limit, 500)))

        raw_rows = conn.execute(sql, params).fetchall()
        out_rows: list[dict[str, Any]] = []
        total_daily = 0
        total_vids = 0
        for r in raw_rows:
            rd = dict(r)
            # Keep unrounded aggregates for comparisons, independently of display precision.
            if not dims and raw_totals is not None:
                raw_totals.update(rd)
            total_daily += int(rd.get("_daily_rows") or 0)
            total_vids = max(total_vids, int(rd.get("_video_count") or 0))
            clean: dict[str, Any] = {}
            for k, v in rd.items():
                if k.startswith("_"):
                    continue
                if isinstance(v, float):
                    clean[k] = round(v, 6)
                else:
                    clean[k] = v
            clean["sample_daily_rows"] = int(rd.get("_daily_rows") or 0)
            clean["sample_videos"] = int(rd.get("_video_count") or 0)
            clean["observed_days"] = int(rd.get("_observed_days") or 0)
            out_rows.append(clean)

        # Exact distinct video & row sample counts across the filtered slice
        cov_row = conn.execute(
            f"SELECT COUNT(*) AS rcnt, COUNT(DISTINCT d.video_id) AS vcnt {from_sql} WHERE {where_sql}",
            params[: len(params) - len(having_parts) - 1],
        ).fetchone()
        return (
            out_rows,
            int(cov_row["rcnt"] or 0) if cov_row else total_daily,
            int(cov_row["vcnt"] or 0) if cov_row else total_vids,
        )

    def fetch_ratio_components(
        self,
        *,
        metric_id: str,
        dimension: str,
        creator_ctx: ResolvedCreatorContext,
        start_date: str,
        end_date: str,
        filters: list[FilterSpec] | None = None,
        exclude_video_ids: list[str] | None = None,
        scope: str = "creator",
        data_source: str = "auto",
    ) -> dict[str, tuple[float, float]]:
        """Fetch exact (SUM(numerator), SUM(denominator)) per group for Mix-vs-Rate decomposition."""
        mspec = self.registry.resolve_metric(metric_id)
        dspec = self.registry.resolve_dimension(dimension)
        dummy_spec = StructuredQuerySpec(
            metrics=[mspec.metric_id],
            dimensions=[dspec.dim_id],
            time_range={"type": "absolute", "start_date": start_date, "end_date": end_date},  # type: ignore[arg-type]
            filters=filters or [],
            exclude_video_ids=exclude_video_ids or [],
            data_source=data_source,  # type: ignore[arg-type]
            scope=scope,  # type: ignore[arg-type]
        )
        src, _, conn, aid = self._resolve_target_source(dummy_spec, creator_ctx)
        is_kr = src == "kuairec_real"
        nd_map = _KR_RATIO_NUM_DEN if is_kr else _SIM_RATIO_NUM_DEN
        if mspec.metric_id not in nd_map:
            raise ValueError(f"Metric '{mspec.metric_id}' is not a decomposable ratio metric on '{src}'.")
        num_sql, den_sql, _ = nd_map[mspec.metric_id]
        dim_expr, _ = (_KR_DIM_SQL if is_kr else _SIM_DIM_SQL)[dspec.dim_id]
        from_sql = (
            "FROM kr_video_daily_metrics d JOIN kr_videos v ON v.video_id = d.video_id"
            if is_kr
            else (
                "FROM video_daily_metrics d "
                "JOIN platform_videos v ON v.video_id = d.video_id "
                "LEFT JOIN video_snapshots_24h s ON s.video_id = v.video_id"
            )
        )
        where_sql, params = self._build_where_clause(
            dummy_spec,
            data_source=src,
            creator_ctx=creator_ctx,
            author_id=aid,
            start_date=start_date,
            end_date=end_date,
        )
        rows = conn.execute(
            f"SELECT {dim_expr} AS grp, ({num_sql}) AS num_val, ({den_sql}) AS den_val "
            f"{from_sql} WHERE {where_sql} GROUP BY {dim_expr}",
            params,
        ).fetchall()
        return {
            str(r["grp"]): (float(r["num_val"] or 0.0), float(r["den_val"] or 0.0))
            for r in rows
            if r["grp"] is not None
        }

    def execute_query(
        self,
        spec: StructuredQuerySpec,
        creator_ctx: ResolvedCreatorContext,
        *,
        evidence_seq: int | None = None,
        operator_name: str = "query_metrics",
    ) -> tuple[dict[str, Any], DataEvidence]:
        """Validate, compile, cache-check, execute, and package query result + DataEvidence."""
        t0 = time.perf_counter()
        metrics = [self.registry.resolve_metric(m) for m in spec.metrics]
        dims = [self.registry.resolve_dimension(d) for d in spec.dimensions]
        data_source, data_version, conn, author_id = self._resolve_target_source(spec, creator_ctx)

        compat_errors = self.registry.validate_compatibility(metrics, dims, data_source=data_source)
        if compat_errors:
            raise ValueError(" ".join(compat_errors))

        window_info = self._resolve_window(
            spec,
            data_source=data_source,
            creator_ctx=creator_ctx,
            author_id=author_id,
        )
        scope_id = (
            f"public:{data_source}"
            if (spec.scope == "public_benchmark" and data_source == "kuairec_real")
            else f"{data_source}:{creator_ctx.creator_id}"
        )
        fp = spec.canonical_fingerprint(
            resolved_source=data_source,
            data_version=data_version,
            metric_version=self.registry.version,
            scope_identity=scope_id,
            resolved_start=window_info.get("start_date"),
            resolved_end=window_info.get("end_date"),
        )

        cached_payload = self.cache.get(
            fp, data_version=data_version, metric_version=self.registry.version
        )
        if cached_payload is not None:
            cached_payload["cached"] = True
            ev = DataEvidence(
                evidence_id=make_evidence_id(evidence_seq),
                data_source=data_source,
                data_version=data_version,
                query_id=fp[:12],
                operator=operator_name,
                metric_definitions={m.metric_id: f"{m.name} ({m.formula})" for m in metrics},
                time_range={
                    "start_date": window_info["start_date"],
                    "end_date": window_info["end_date"],
                    "window_days": window_info["window_days"],
                    "reference_date": window_info["reference_date"],
                    "is_historical_dataset": window_info["is_historical_dataset"],
                },
                dimensions=[d.dim_id for d in dims],
                filters=[f.model_dump() for f in spec.filters],
                sample_size=int(cached_payload.get("sample_videos") or 0),
                calculation_method="parameterized_sql_ratio_of_sums_cached",
                summary=cached_payload,
                coverage=cached_payload.get("coverage") or {},
                caveats=list(cached_payload.get("caveats") or []),
                cached=True,
            )
            return cached_payload, ev

        raw_current: dict[str, Any] = {}
        rows, daily_count, video_count = self._run_single_sql(
            conn,
            spec,
            metrics,
            dims,
            data_source=data_source,
            creator_ctx=creator_ctx,
            author_id=author_id,
            start_date=window_info["start_date"],
            end_date=window_info["end_date"],
            raw_totals=raw_current,
        )

        # Totals row across the same filtered slice (without GROUP BY) when dimensions are requested
        totals: dict[str, Any] | None = None
        if dims:
            tot_spec = spec.model_copy(update={"dimensions": [], "order_by": [], "limit": 1, "having": []})
            tot_rows, _, _ = self._run_single_sql(
                conn,
                tot_spec,
                metrics,
                [],
                data_source=data_source,
                creator_ctx=creator_ctx,
                author_id=author_id,
                start_date=window_info["start_date"],
                end_date=window_info["end_date"],
                override_limit=1,
                raw_totals=raw_current,
            )
            totals = tot_rows[0] if tot_rows else None
        elif rows:
            totals = rows[0]

        # Optional equal-length previous_period comparison
        comparison_result: dict[str, Any] | None = None
        if spec.comparison and spec.comparison.type == "previous_period":
            pp = window_info["previous_period"]
            raw_previous: dict[str, Any] = {}
            prev_rows, prev_daily, prev_vids = self._run_single_sql(
                conn,
                spec.model_copy(update={"having": [], "limit": max(spec.limit, 100)}),
                metrics,
                dims,
                data_source=data_source,
                creator_ctx=creator_ctx,
                author_id=author_id,
                start_date=pp["start_date"],
                end_date=pp["end_date"],
                override_limit=max(spec.limit, 100),
                raw_totals=raw_previous,
            )
            prev_totals: dict[str, Any] | None = None
            if dims:
                pt_rows, _, _ = self._run_single_sql(
                    conn,
                    spec.model_copy(update={"dimensions": [], "order_by": [], "limit": 1, "having": []}),
                    metrics,
                    [],
                    data_source=data_source,
                    creator_ctx=creator_ctx,
                    author_id=author_id,
                    start_date=pp["start_date"],
                    end_date=pp["end_date"],
                    override_limit=1,
                    raw_totals=raw_previous,
                )
                prev_totals = pt_rows[0] if pt_rows else None
            elif prev_rows:
                prev_totals = prev_rows[0]

            metric_changes: dict[str, Any] = {}
            for m in metrics:
                cv = totals.get(m.metric_id) if totals else None
                pv = prev_totals.get(m.metric_id) if prev_totals else None
                metric_changes[m.metric_id] = {
                    "label": m.name,
                    "unit": m.unit,
                    "current": cv,
                    "previous": pv,
                    "current_formatted": m.format_value(cv),
                    "previous_formatted": m.format_value(pv),
                    **m.compute_delta(
                        raw_current.get(m.metric_id),
                        raw_previous.get(m.metric_id),
                    ),
                }
            comparison_result = {
                "type": "previous_period",
                "previous_window": pp,
                "previous_sample_daily_rows": prev_daily,
                "previous_sample_videos": prev_vids,
                "metric_changes": metric_changes,
                "previous_rows": prev_rows[:50],
            }

        # Collect semantic caveats & warnings
        caveats: list[str] = list(window_info.get("warnings") or [])
        has_date_dim = any(d.dim_id == "date" for d in dims)
        for m in metrics:
            caveats.extend(m.caveats)
            if m.metric_id == "daily_play_users" and not has_date_dim:
                caveats.append(
                    "已按多日窗口计算日均播放用户数，严禁将多日 daily_play_users 直接相加解释为周期去重人数。"
                )
        if data_source == "kuairec_real" and spec.scope == "creator":
            caveats.append(creator_ctx.sample_scope_note)
        caveats = list(dict.fromkeys(caveats))

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        payload: dict[str, Any] = {
            "data_source": data_source,
            "data_version": data_version,
            "scope": spec.scope,
            "creator_id": creator_ctx.creator_id,
            "query_id": fp[:12],
            "metrics": [
                {"metric_id": m.metric_id, "name": m.name, "unit": m.unit, "format": m.fmt}
                for m in metrics
            ],
            "dimensions": [d.dim_id for d in dims],
            "time_range": {
                "start_date": window_info["start_date"],
                "end_date": window_info["end_date"],
                "window_days": window_info["window_days"],
                "observed_days": window_info["observed_days"],
                "reference_date": window_info["reference_date"],
                "is_historical_dataset": window_info["is_historical_dataset"],
            },
            "excluded_video_ids": list(spec.exclude_video_ids),
            "sample_daily_rows": daily_count,
            "sample_videos": video_count,
            "row_count": len(rows),
            "totals": totals,
            "rows": rows,
            "comparison": comparison_result,
            "coverage": {
                "observed_days": window_info["observed_days"],
                "missing_dates_count": window_info["missing_dates_count"],
                "sample_videos": video_count,
                "sample_daily_rows": daily_count,
            },
            "caveats": caveats,
            "query_ms": elapsed_ms,
            "cached": False,
        }
        self.cache.put(fp, payload, data_version=data_version, metric_version=self.registry.version)

        ev = DataEvidence(
            evidence_id=make_evidence_id(evidence_seq),
            data_source=data_source,
            data_version=data_version,
            query_id=fp[:12],
            operator=operator_name,
            metric_definitions={m.metric_id: f"{m.name} ({m.formula})" for m in metrics},
            time_range=payload["time_range"],
            dimensions=[d.dim_id for d in dims],
            filters=[f.model_dump() for f in spec.filters],
            sample_size=video_count,
            calculation_method="parameterized_sql_ratio_of_sums",
            summary=payload,
            coverage=payload["coverage"],
            caveats=caveats,
            cached=False,
        )
        return payload, ev
