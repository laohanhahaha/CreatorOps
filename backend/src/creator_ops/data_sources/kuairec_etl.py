"""Idempotent, resumable, quality-checked ETL pipeline for KuaiRec (Raw -> Detail -> Analytics)."""

from __future__ import annotations

import ast
import csv
import io
import json
import sqlite3
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as _pd

from .kuairec_download import KUAIREC_CITATION, KUAIREC_LICENSE, KUAIREC_ZENODO_RECORD
from .kuairec_schema import (
    ensure_kuairec_indexes_and_views,
    ensure_kuairec_schema,
    open_kuairec_db,
)

pd: Any = _pd

KUAIREC_DATA_VERSION = "kuairec_v2.0_zenodo_18164998_etl_v1"
COLLECT_AVAILABLE_FROM = "2020-07-28"

# Real rich KuaiRec authors promoted as demo accounts (zero cross-author stitching!).
# Plus one single-video real author (selected dynamically if not listed) for sparse-sample demos.
DEMO_AUTHOR_HINTS: dict[int, str] = {
    6476: "KuaiRec真实样本·多垂类高产作者 #6476（26条样本/7大类）",
    5690: "KuaiRec真实样本·高频更新作者 #5690（37条样本）",
    6229: "KuaiRec真实样本·多垂类作者 #6229（26条样本/4大类）",
    7207: "KuaiRec真实样本·高涨粉作者 #7207（14条样本/6大类）",
    6568: "KuaiRec真实样本·多题材作者 #6568（14条样本/7大类）",
    6783: "KuaiRec真实样本·中大型作者 #6783（18条样本/4大类）",
    542: "KuaiRec真实样本·高转粉作者 #542（12条样本/6大类）",
    7121: "KuaiRec真实样本·中腰部作者 #7121（14条样本）",
}


def _find_csv(raw_dir: Path, name: str) -> Path:
    direct = raw_dir / name
    if direct.exists():
        return direct
    for cand in (raw_dir / "extracted").rglob(name):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Required KuaiRec raw file '{name}' not found under {raw_dir}")


def _clean_text(val: Any) -> str | None:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    s = str(val).strip()
    if not s or s.upper() == "UNKNOWN" or s.lower() == "nan":
        return None
    return s


def _clean_int(val: Any) -> int | None:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    try:
        iv = int(float(val))
        return None if iv == -124 else iv
    except (TypeError, ValueError):
        return None


def _duration_bucket(sec: float | None) -> str:
    if sec is None or sec <= 0:
        return "unknown"
    if sec <= 7.0:
        return "<=7s"
    if sec <= 15.0:
        return "8-15s"
    if sec <= 30.0:
        return "16-30s"
    if sec <= 60.0:
        return "31-60s"
    return ">60s"


def _fmt_yyyymmdd(val: Any) -> str | None:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    s = str(val).strip().replace("-", "")
    if len(s) >= 8 and s[:8].isdigit():
        return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
    return None


def _parse_topic_tags(raw: Any) -> list[str]:
    s = _clean_text(raw)
    if not s or s == "[]":
        return []
    inner = s[1:-1] if (s.startswith("[") and s.endswith("]")) else s
    tags = [t.strip().strip("'\"") for t in inner.split(",") if t.strip().strip("'\"")]
    return list(dict.fromkeys(tags))


def load_clean_caption_category(path: Path) -> Any:
    """
    Parse kuairec_caption_category.csv while stitching the 4 known unescaped-newline
    continuation lines back onto their preceding video record (0 rows lost, 0 shifted).
    """
    raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if not raw_lines:
        return pd.DataFrame()
    stitched: list[str] = [raw_lines[0]]
    for ln in raw_lines[1:]:
        first_token = ln.split(",", 1)[0].strip()
        if first_token.isdigit():
            stitched.append(ln)
        elif stitched:
            stitched[-1] = stitched[-1] + " " + ln.strip()

    reader = csv.DictReader(io.StringIO("\n".join(stitched)))
    records: list[dict[str, Any]] = []
    for row in reader:
        vid = _clean_int(row.get("video_id"))
        if vid is None:
            continue
        records.append(
            {
                "video_id": vid,
                "manual_cover_text": _clean_text(row.get("manual_cover_text")),
                "caption": _clean_text(row.get("caption")),
                "topic_tags": _parse_topic_tags(row.get("topic_tag")),
                "first_level_category_id": _clean_int(row.get("first_level_category_id")),
                "first_level_category_name": _clean_text(row.get("first_level_category_name")) or "未知",
                "second_level_category_id": _clean_int(row.get("second_level_category_id")),
                "second_level_category_name": _clean_text(row.get("second_level_category_name")),
                "third_level_category_id": _clean_int(row.get("third_level_category_id")),
                "third_level_category_name": _clean_text(row.get("third_level_category_name")),
            }
        )
    df = pd.DataFrame(records)
    return df.drop_duplicates(subset=["video_id"], keep="first")


def _aggregate_interaction_matrix(
    csv_path: Path,
    matrix_name: str,
) -> list[tuple[Any, ...]]:
    """Aggregate sampled user-item interaction logs per video_id (memory-bounded chunk scan)."""
    # Compute exact quantiles for small_matrix (4.6M rows fits easily) and exact mean/rates +
    # histogram/sample quantiles for big_matrix (12.5M rows) in chunks.
    if matrix_name == "small_matrix":
        df = pd.read_csv(csv_path, usecols=["user_id", "video_id", "date", "watch_ratio"])
        df["date_str"] = df["date"].astype(str).str.slice(0, 8)
        rows: list[tuple[Any, ...]] = []
        for vid, grp in df.groupby("video_id", sort=True):
            wr = pd.to_numeric(grp["watch_ratio"], errors="coerce").dropna()
            if wr.empty:
                p25 = med = p75 = mean_wr = deep = replay = None
            else:
                q25, q50, q75 = np.percentile(wr.to_numpy(dtype=np.float64), [25.0, 50.0, 75.0])
                p25, med, p75 = round(float(q25), 4), round(float(q50), 4), round(float(q75), 4)
                mean_wr = round(float(wr.mean()), 4)
                deep = round(float((wr >= 1.0).mean()), 4)
                replay = round(float((wr >= 2.0).mean()), 4)
            rows.append(
                (
                    int(vid),
                    matrix_name,
                    len(grp),
                    int(grp["user_id"].nunique()),
                    mean_wr,
                    med,
                    p25,
                    p75,
                    deep,
                    replay,
                    _fmt_yyyymmdd(grp["date_str"].min()),
                    _fmt_yyyymmdd(grp["date_str"].max()),
                )
            )
        return rows

    # Streaming chunked aggregation for big_matrix (12.5M rows)
    acc_cnt: dict[int, int] = {}
    acc_wr_sum: dict[int, float] = {}
    acc_wr_cnt: dict[int, int] = {}
    acc_deep: dict[int, int] = {}
    acc_replay: dict[int, int] = {}
    acc_dmin: dict[int, int] = {}
    acc_dmax: dict[int, int] = {}
    acc_users: dict[int, set[int]] = {}
    for chunk in pd.read_csv(
        csv_path,
        usecols=["user_id", "video_id", "date", "watch_ratio"],
        chunksize=1_500_000,
    ):
        chunk["wr_num"] = pd.to_numeric(chunk["watch_ratio"], errors="coerce")
        chunk["is_deep"] = (chunk["wr_num"] >= 1.0).astype(int)
        chunk["is_replay"] = (chunk["wr_num"] >= 2.0).astype(int)
        grouped = chunk.groupby("video_id").agg(
            cnt=("user_id", "size"),
            wr_sum=("wr_num", "sum"),
            wr_cnt=("wr_num", "count"),
            deep=("is_deep", "sum"),
            replay=("is_replay", "sum"),
            dmin=("date", "min"),
            dmax=("date", "max"),
        )
        for vid_raw, r in grouped.iterrows():
            vid = int(vid_raw)  # type: ignore[arg-type]
            acc_cnt[vid] = acc_cnt.get(vid, 0) + int(r["cnt"])
            acc_wr_sum[vid] = acc_wr_sum.get(vid, 0.0) + float(r["wr_sum"])
            acc_wr_cnt[vid] = acc_wr_cnt.get(vid, 0) + int(r["wr_cnt"])
            acc_deep[vid] = acc_deep.get(vid, 0) + int(r["deep"])
            acc_replay[vid] = acc_replay.get(vid, 0) + int(r["replay"])
            dmin = int(r["dmin"])
            dmax = int(r["dmax"])
            acc_dmin[vid] = dmin if vid not in acc_dmin else min(acc_dmin[vid], dmin)
            acc_dmax[vid] = dmax if vid not in acc_dmax else max(acc_dmax[vid], dmax)
        # Approximate unique user tracking via exact per-video user set (7,176 users max -> tiny)
        for vid_raw, u_series in chunk.groupby("video_id")["user_id"]:
            vid = int(vid_raw)  # type: ignore[arg-type]
            bucket = acc_users.get(vid)
            if bucket is None:
                acc_users[vid] = set(u_series.astype(int).tolist())
            else:
                bucket.update(u_series.astype(int).tolist())

    out: list[tuple[Any, ...]] = []
    for vid in sorted(acc_cnt):
        wcnt = acc_wr_cnt.get(vid, 0)
        mean_wr = round(acc_wr_sum[vid] / wcnt, 4) if wcnt > 0 else None
        deep = round(acc_deep[vid] / wcnt, 4) if wcnt > 0 else None
        replay = round(acc_replay[vid] / wcnt, 4) if wcnt > 0 else None
        out.append(
            (
                vid,
                matrix_name,
                acc_cnt[vid],
                len(acc_users.get(vid, set())),
                mean_wr,
                None,
                None,
                None,
                deep,
                replay,
                _fmt_yyyymmdd(acc_dmin[vid]),
                _fmt_yyyymmdd(acc_dmax[vid]),
            )
        )
    return out


def _get_meta(conn: sqlite3.Connection, key: str) -> str | None:
    row = conn.execute("SELECT value FROM kuairec_etl_meta WHERE key = ?", (key,)).fetchone()
    return str(row["value"]) if row else None


def _set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO kuairec_etl_meta(key, value, updated_at) VALUES (?, ?, datetime('now')) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = datetime('now')",
        (key, value),
    )


def verify_kuairec_quality(conn: sqlite3.Connection) -> dict[str, Any]:
    """Run post-ETL integrity & reconciliation checks over KuaiRec Detail + Analytics layers."""
    counts = dict(
        conn.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM kr_authors) AS authors,
                (SELECT COUNT(*) FROM kr_videos) AS videos,
                (SELECT COUNT(*) FROM kr_video_raw_categories) AS raw_categories,
                (SELECT COUNT(*) FROM kr_video_daily_metrics) AS daily_rows,
                (SELECT COUNT(*) FROM kr_video_interaction_summary) AS interaction_summaries,
                (SELECT COUNT(*) FROM kr_video_content_fts) AS fts_rows,
                (SELECT COUNT(*) FROM kr_authors WHERE is_demo_creator = 1) AS demo_authors
            """
        ).fetchone()
    )
    date_bounds = dict(
        conn.execute(
            "SELECT MIN(metric_date) AS date_min, MAX(metric_date) AS date_max, "
            "COUNT(DISTINCT metric_date) AS unique_dates, "
            "SUM(play_cnt) AS total_plays, SUM(show_cnt) AS total_shows, "
            "SUM(follow_cnt) AS total_follows, "
            "SUM(CASE WHEN collect_cnt IS NULL THEN 1 ELSE 0 END) AS collect_null_rows, "
            "MIN(CASE WHEN collect_cnt IS NOT NULL THEN metric_date END) AS collect_min_date "
            "FROM kr_video_daily_metrics"
        ).fetchone()
    )
    orphan_videos = int(
        conn.execute(
            "SELECT COUNT(*) FROM kr_video_daily_metrics d "
            "LEFT JOIN kr_videos v ON v.video_id = d.video_id WHERE v.video_id IS NULL"
        ).fetchone()[0]
    )
    # Multi-category fan-out guard check: sum of plays across v_kr_category_summary MUST equal total_plays!
    cat_plays_sum = int(
        conn.execute("SELECT COALESCE(SUM(plays), 0) FROM v_kr_category_summary").fetchone()[0]
    )
    author_plays_sum = int(
        conn.execute("SELECT COALESCE(SUM(plays), 0) FROM v_kr_author_summary").fetchone()[0]
    )
    video_plays_sum = int(
        conn.execute("SELECT COALESCE(SUM(plays), 0) FROM v_kr_video_summary").fetchone()[0]
    )
    total_plays = int(date_bounds["total_plays"] or 0)
    checks = {
        "zero_orphan_daily_rows": orphan_videos == 0,
        "video_summary_reconciles_plays": video_plays_sum == total_plays,
        "author_summary_reconciles_plays": author_plays_sum == total_plays,
        "category_summary_no_fanout_reconciles_plays": cat_plays_sum == total_plays,
        "collect_nulls_preserved_before_2020_07_28": (
            str(date_bounds["collect_min_date"]) == COLLECT_AVAILABLE_FROM
            and int(date_bounds["collect_null_rows"] or 0) > 0
        ),
        "fts_matches_video_count": int(counts["fts_rows"]) == int(counts["videos"]),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "counts": {k: int(v) for k, v in counts.items()},
        "date_bounds": date_bounds,
        "plays_reconciliation": {
            "daily_total": total_plays,
            "video_view_total": video_plays_sum,
            "author_view_total": author_plays_sum,
            "category_view_total": cat_plays_sum,
        },
    }


def run_kuairec_etl(
    raw_dir: Path,
    db_path: Path,
    *,
    force: bool = False,
    include_interactions: bool = True,
) -> dict[str, Any]:
    """
    Execute idempotent, checkpoint-resumable KuaiRec ETL into independent SQLite DB.
    Never modifies raw files and never touches `creator_ops.sqlite`.
    """
    t0 = time.perf_counter()
    conn = open_kuairec_db(db_path)
    try:
        ensure_kuairec_schema(conn)
        existing_ver = _get_meta(conn, "etl_version")
        existing_done = _get_meta(conn, "etl_status") == "completed"
        if not force and existing_done and existing_ver == KUAIREC_DATA_VERSION:
            quality = verify_kuairec_quality(conn)
            if quality["passed"]:
                return {
                    "status": "skipped_already_completed",
                    "data_version": KUAIREC_DATA_VERSION,
                    "db_path": str(db_path),
                    "elapsed_sec": round(time.perf_counter() - t0, 2),
                    "quality": quality,
                }

        daily_csv = _find_csv(raw_dir, "item_daily_features.csv")
        caption_csv = _find_csv(raw_dir, "kuairec_caption_category.csv")
        raw_cat_csv = _find_csv(raw_dir, "video_raw_categories_multi.csv")
        item_cat_csv = _find_csv(raw_dir, "item_categories.csv")

        # Stage 1: Load & clean dimension sources + item_daily_features
        daily_df = pd.read_csv(daily_csv)
        daily_df["metric_date"] = daily_df["date"].astype(str).str.slice(0, 8).map(_fmt_yyyymmdd)
        daily_df["upload_dt_iso"] = daily_df["upload_dt"].map(_fmt_yyyymmdd)
        dt_m = pd.to_datetime(daily_df["metric_date"], errors="coerce")
        dt_u = pd.to_datetime(daily_df["upload_dt_iso"], errors="coerce")
        days_since = (dt_m - dt_u).dt.days
        daily_df["days_since_upload"] = np.where(days_since.notna() & (days_since >= 0), days_since, np.nan)

        cap_df = load_clean_caption_category(caption_csv)
        item_cat_df = pd.read_csv(item_cat_csv)
        item_cat_map: dict[int, str] = {}
        for _, r in item_cat_df.iterrows():
            vid = _clean_int(r["video_id"])
            if vid is None:
                continue
            try:
                parsed = ast.literal_eval(str(r["feat"]))
                item_cat_map[vid] = json.dumps(parsed, ensure_ascii=False)
            except Exception:
                item_cat_map[vid] = "[]"

        # Aggregate video-level attributes from item_daily_features
        vid_agg = daily_df.groupby("video_id", as_index=False).agg(
            author_id=("author_id", "first"),
            video_type=("video_type", "first"),
            upload_dt=("upload_dt_iso", "first"),
            upload_type=("upload_type", "first"),
            visible_status=("visible_status", "last"),
            video_duration_ms=("video_duration", "median"),
            video_width=("video_width", "first"),
            video_height=("video_height", "first"),
            music_id=("music_id", "first"),
            video_tag_id=("video_tag_id", "first"),
            video_tag_name=("video_tag_name", "first"),
            first_obs_date=("metric_date", "min"),
            last_obs_date=("metric_date", "max"),
            obs_days=("metric_date", "nunique"),
        )
        span_days = (
            pd.to_datetime(vid_agg["last_obs_date"]) - pd.to_datetime(vid_agg["first_obs_date"])
        ).dt.days + 1
        vid_agg["obs_span_days"] = span_days.clip(lower=1).astype(int)
        vid_agg["obs_continuity_ratio"] = (vid_agg["obs_days"] / vid_agg["obs_span_days"]).round(4)

        videos_merged = vid_agg.merge(cap_df, on="video_id", how="left")

        # Author-level rollups
        author_daily = daily_df.groupby("author_id", as_index=False).agg(
            video_count=("video_id", "nunique"),
            daily_row_count=("metric_date", "size"),
            active_days=("metric_date", "nunique"),
            first_date=("metric_date", "min"),
            last_date=("metric_date", "max"),
            total_shows=("show_cnt", "sum"),
            total_plays=("play_cnt", "sum"),
            total_follows=("follow_cnt", "sum"),
            total_likes=("like_cnt", "sum"),
        )
        # Collect sum preserving NULL if an author has 0 non-null collect rows
        author_collect = (
            daily_df.groupby("author_id")["collect_cnt"]
            .agg(lambda s: None if s.notna().sum() == 0 else int(s.dropna().sum()))
            .rename("total_collects")
            .reset_index()
        )
        author_cat_mode = (
            videos_merged.groupby("author_id")["first_level_category_name"]
            .agg(
                primary_category=lambda s: str(s.dropna().mode().iloc[0]) if not s.dropna().empty else "未知",
                category_count="nunique",
            )
            .reset_index()
        )
        authors_df = (
            author_daily.merge(author_collect, on="author_id", how="left")
            .merge(author_cat_mode, on="author_id", how="left")
        )

        # Pick 1 sparse real author (1 video, >=10 obs_days) for insufficient-sample demo
        sparse_candidates = authors_df[
            (authors_df["video_count"] == 1) & (authors_df["active_days"] >= 14)
        ].sort_values(by="total_plays", ascending=False)
        sparse_demo_id = int(sparse_candidates.iloc[0]["author_id"]) if not sparse_candidates.empty else None

        # Clear tables atomically for clean idempotent load when rebuilding core
        if force or _get_meta(conn, "stage_core") != KUAIREC_DATA_VERSION:
            with conn:
                conn.execute("PRAGMA foreign_keys = OFF;")
                for tbl in (
                    "kr_video_content_fts",
                    "kr_video_daily_metrics",
                    "kr_video_raw_categories",
                    "kr_videos",
                    "kr_authors",
                ):
                    conn.execute(f"DELETE FROM {tbl}")
                conn.execute("PRAGMA foreign_keys = ON;")

                author_rows = []
                for _, r in authors_df.iterrows():
                    aid = int(r["author_id"])
                    is_demo = 1 if (aid in DEMO_AUTHOR_HINTS or aid == sparse_demo_id) else 0
                    if aid in DEMO_AUTHOR_HINTS:
                        disp = DEMO_AUTHOR_HINTS[aid]
                        note = "真实 KuaiRec 高样本量作者（未拼接其他作者数据）"
                    elif aid == sparse_demo_id:
                        disp = f"KuaiRec真实样本·单作品稀疏作者 #{aid}（1条样本）"
                        note = "真实 KuaiRec 单作品作者，用于演示样本不足时的基线自动切换与说明"
                    else:
                        disp = f"KuaiRec作者 #{aid}"
                        note = ""
                    tot_col = r["total_collects"]
                    tot_col_int = None if (tot_col is None or pd.isna(tot_col)) else int(tot_col)
                    author_rows.append(
                        (
                            aid,
                            f"kr_author_{aid}",
                            disp,
                            str(r["primary_category"] or "未知"),
                            int(r["category_count"] or 0),
                            int(r["video_count"]),
                            int(r["daily_row_count"]),
                            int(r["active_days"]),
                            str(r["first_date"]),
                            str(r["last_date"]),
                            int(r["total_shows"]),
                            int(r["total_plays"]),
                            int(r["total_follows"]),
                            int(r["total_likes"]),
                            tot_col_int,
                            is_demo,
                            note,
                        )
                    )
                conn.executemany(
                    """
                    INSERT INTO kr_authors (
                        author_id, creator_key, display_name, primary_category, category_count,
                        video_count, daily_row_count, active_days, first_date, last_date,
                        total_shows, total_plays, total_follows, total_likes, total_collects,
                        is_demo_creator, demo_note
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    author_rows,
                )

                video_rows = []
                fts_rows = []
                for _, r in videos_merged.iterrows():
                    vid = int(r["video_id"])
                    dur_ms = None if pd.isna(r["video_duration_ms"]) else float(r["video_duration_ms"])
                    dur_sec = round(dur_ms / 1000.0, 2) if (dur_ms is not None and dur_ms > 0) else None
                    tags_list = r["topic_tags"] if isinstance(r["topic_tags"], list) else []
                    cat1 = str(r["first_level_category_name"] or "未知")
                    cat2 = _clean_text(r["second_level_category_name"])
                    cat3 = _clean_text(r["third_level_category_name"])
                    caption = _clean_text(r["caption"])
                    cover = _clean_text(r["manual_cover_text"])
                    vtag = _clean_text(r["video_tag_name"])
                    video_rows.append(
                        (
                            vid,
                            int(r["author_id"]),
                            str(r["video_type"] or "NORMAL"),
                            _clean_text(r["upload_dt"]),
                            str(r["upload_type"] or ""),
                            str(r["visible_status"] or "public"),
                            dur_ms,
                            dur_sec,
                            _duration_bucket(dur_sec),
                            _clean_int(r["video_width"]),
                            _clean_int(r["video_height"]),
                            _clean_int(r["music_id"]),
                            _clean_int(r["video_tag_id"]),
                            vtag,
                            cover,
                            caption,
                            json.dumps(tags_list, ensure_ascii=False),
                            _clean_int(r["first_level_category_id"]),
                            cat1,
                            _clean_int(r["second_level_category_id"]),
                            cat2,
                            _clean_int(r["third_level_category_id"]),
                            cat3,
                            item_cat_map.get(vid, "[]"),
                            str(r["first_obs_date"]),
                            str(r["last_obs_date"]),
                            int(r["obs_days"]),
                            int(r["obs_span_days"]),
                            float(r["obs_continuity_ratio"]),
                        )
                    )
                    cat_path = " ".join(x for x in (cat1, cat2, cat3) if x and x != "未知")
                    fts_rows.append(
                        (
                            vid,
                            caption or "",
                            cover or "",
                            " ".join(tags_list),
                            vtag or "",
                            cat_path,
                        )
                    )

                conn.executemany(
                    """
                    INSERT INTO kr_videos (
                        video_id, author_id, video_type, upload_dt, upload_type, visible_status,
                        video_duration_ms, video_duration_sec, duration_bucket, video_width,
                        video_height, music_id, video_tag_id, video_tag_name, manual_cover_text,
                        caption, topic_tags_json, first_level_category_id, first_level_category_name,
                        second_level_category_id, second_level_category_name, third_level_category_id,
                        third_level_category_name, item_cat_ids_json, first_obs_date, last_obs_date,
                        obs_days, obs_span_days, obs_continuity_ratio
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    video_rows,
                )
                conn.executemany(
                    """
                    INSERT INTO kr_video_content_fts (
                        video_id, caption, manual_cover_text, topic_tags, video_tag_name, category_path
                    ) VALUES (?,?,?,?,?,?)
                    """,
                    fts_rows,
                )

                # Raw multi-level categories (strictly separate table)
                raw_cat_df = pd.read_csv(raw_cat_csv)
                valid_vids = set(videos_merged["video_id"].astype(int).tolist())
                raw_cat_rows = [
                    (
                        int(r["video_id"]),
                        int(r["category_id"]),
                        str(r["category_name"]),
                        int(r["category_level"]),
                        None if pd.isna(r["prob"]) else float(r["prob"]),
                        _clean_int(r["source"]),
                        _fmt_yyyymmdd(r["upload_date"]),
                        _clean_int(r["category_online"]),
                        _clean_int(r["root_id"]),
                        _clean_text(r["root_name"]),
                        _clean_int(r["parent_id"]),
                        _clean_text(r["parent_name"]),
                        _clean_int(r["type"]),
                    )
                    for _, r in raw_cat_df.iterrows()
                    if int(r["video_id"]) in valid_vids
                ]
                conn.executemany(
                    """
                    INSERT INTO kr_video_raw_categories (
                        video_id, category_id, category_name, category_level, prob, source,
                        upload_date, category_online, root_id, root_name, parent_id, parent_name, cat_type
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    raw_cat_rows,
                )

                # Bulk insert item_daily_features in 50k batches preserving NULLs in collect_cnt!
                cols_daily = [
                    "video_id",
                    "metric_date",
                    "author_id",
                    "days_since_upload",
                    "show_cnt",
                    "show_user_num",
                    "play_cnt",
                    "play_user_num",
                    "play_duration",
                    "complete_play_cnt",
                    "complete_play_user_num",
                    "valid_play_cnt",
                    "valid_play_user_num",
                    "long_time_play_cnt",
                    "long_time_play_user_num",
                    "short_time_play_cnt",
                    "short_time_play_user_num",
                    "play_progress",
                    "comment_stay_duration",
                    "like_cnt",
                    "like_user_num",
                    "cancel_like_cnt",
                    "comment_cnt",
                    "comment_user_num",
                    "follow_cnt",
                    "follow_user_num",
                    "cancel_follow_cnt",
                    "share_cnt",
                    "download_cnt",
                    "report_cnt",
                    "reduce_similar_cnt",
                    "collect_cnt",
                    "collect_user_num",
                    "cancel_collect_cnt",
                ]
                insert_daily_sql = """
                    INSERT INTO kr_video_daily_metrics (
                        video_id, metric_date, author_id, days_since_upload,
                        show_cnt, show_user_num, play_cnt, play_user_num, play_duration_ms,
                        complete_play_cnt, complete_play_user_num, valid_play_cnt, valid_play_user_num,
                        long_time_play_cnt, long_time_play_user_num, short_time_play_cnt, short_time_play_user_num,
                        play_progress, comment_stay_duration_ms, like_cnt, like_user_num, cancel_like_cnt,
                        comment_cnt, comment_user_num, follow_cnt, follow_user_num, cancel_follow_cnt,
                        share_cnt, download_cnt, report_cnt, reduce_similar_cnt,
                        collect_cnt, collect_user_num, cancel_collect_cnt
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """
                # Convert dataframe columns into Python native types cleanly preserving None
                sub = daily_df[cols_daily]
                batch: list[tuple[Any, ...]] = []
                for tup in sub.itertuples(index=False, name=None):
                    clean_tup = tuple(
                        None
                        if (v is None or (isinstance(v, float) and np.isnan(v)))
                        else (int(v) if idx in (3, 31, 32, 33) else v)
                        for idx, v in enumerate(tup)
                    )
                    batch.append(clean_tup)
                    if len(batch) >= 50_000:
                        conn.executemany(insert_daily_sql, batch)
                        batch.clear()
                if batch:
                    conn.executemany(insert_daily_sql, batch)
                _set_meta(conn, "stage_core", KUAIREC_DATA_VERSION)

        # Stage 2: Sampled user interaction matrix summaries (small_matrix + big_matrix)
        if include_interactions and (force or _get_meta(conn, "stage_interactions") != KUAIREC_DATA_VERSION):
            small_csv = _find_csv(raw_dir, "small_matrix.csv")
            big_csv = _find_csv(raw_dir, "big_matrix.csv")
            small_rows = _aggregate_interaction_matrix(small_csv, "small_matrix")
            big_rows = _aggregate_interaction_matrix(big_csv, "big_matrix")
            with conn:
                conn.execute("DELETE FROM kr_video_interaction_summary")
                conn.executemany(
                    """
                    INSERT INTO kr_video_interaction_summary (
                        video_id, matrix_name, interaction_count, unique_sample_users,
                        mean_watch_ratio, median_watch_ratio, p25_watch_ratio, p75_watch_ratio,
                        deep_watch_rate, replay_rate, date_min, date_max
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    [*small_rows, *big_rows],
                )
                _set_meta(conn, "stage_interactions", KUAIREC_DATA_VERSION)

        # Stage 3: Build indexes & Analytics views
        ensure_kuairec_indexes_and_views(conn)
        quality = verify_kuairec_quality(conn)
        if not quality["passed"]:
            raise RuntimeError(f"KuaiRec ETL quality gate failed: {quality['checks']}")

        with conn:
            _set_meta(conn, "etl_version", KUAIREC_DATA_VERSION)
            _set_meta(conn, "etl_status", "completed")
            _set_meta(conn, "zenodo_record", KUAIREC_ZENODO_RECORD)
            _set_meta(conn, "license", KUAIREC_LICENSE)
            _set_meta(conn, "citation", KUAIREC_CITATION)
            _set_meta(conn, "reference_date", str(quality["date_bounds"]["date_max"]))
            _set_meta(conn, "date_min", str(quality["date_bounds"]["date_min"]))
            _set_meta(conn, "date_max", str(quality["date_bounds"]["date_max"]))
            _set_meta(conn, "collect_available_from", COLLECT_AVAILABLE_FROM)
            _set_meta(conn, "etl_completed_at_utc", datetime.now(UTC).isoformat())
            _set_meta(conn, "quality_report_json", json.dumps(quality, ensure_ascii=False))

        elapsed = round(time.perf_counter() - t0, 2)
        result = {
            "status": "completed",
            "data_version": KUAIREC_DATA_VERSION,
            "db_path": str(db_path),
            "db_size_mb": round(db_path.stat().st_size / (1024 * 1024), 2),
            "elapsed_sec": elapsed,
            "quality": quality,
        }
        q_path = db_path.parent / "kuairec" / "quality_report.json"
        q_path.parent.mkdir(parents=True, exist_ok=True)
        q_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return result
    finally:
        conn.close()


def main() -> None:
    root = Path(__file__).resolve().parents[4]
    raw_dir = root / "data" / "kuairec" / "raw"
    db_path = root / "data" / "kuairec_analytics.sqlite"
    res = run_kuairec_etl(raw_dir, db_path)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
