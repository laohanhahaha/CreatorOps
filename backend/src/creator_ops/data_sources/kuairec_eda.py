"""Exploratory Data Analysis (EDA), cross-table ID alignment audit, and quality report for KuaiRec."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as _pd

pd: Any = _pd


def _find_extracted_csv(raw_dir: Path, name: str) -> Path | None:
    direct = raw_dir / name
    if direct.exists():
        return direct
    for cand in (raw_dir / "extracted").rglob(name):
        if cand.is_file():
            return cand
    return None


def _count_csv_rows(path: Path) -> int:
    with path.open("rb") as fh:
        # Subtract 1 for header line
        return max(0, sum(buf.count(b"\n") for buf in iter(lambda: fh.read(4 * 1024 * 1024), b"")) - 1)


def _quantiles(series: Any) -> dict[str, float | None]:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return {"count": 0, "min": None, "p25": None, "p50": None, "p75": None, "p95": None, "p99": None, "max": None, "mean": None}
    q = clean.quantile([0.0, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0])
    return {
        "count": int(clean.shape[0]),
        "min": round(float(q.loc[0.0]), 4),
        "p25": round(float(q.loc[0.25]), 4),
        "p50": round(float(q.loc[0.5]), 4),
        "p75": round(float(q.loc[0.75]), 4),
        "p95": round(float(q.loc[0.95]), 4),
        "p99": round(float(q.loc[0.99]), 4),
        "max": round(float(q.loc[1.0]), 4),
        "mean": round(float(clean.mean()), 4),
    }


def run_kuairec_eda(raw_dir: Path) -> dict[str, Any]:
    """Run comprehensive EDA across all KuaiRec tables and verify v2.0 ID alignment."""
    target_files = [
        "item_daily_features.csv",
        "kuairec_caption_category.csv",
        "item_categories.csv",
        "video_raw_categories_multi.csv",
        "big_matrix.csv",
        "small_matrix.csv",
        "user_features.csv",
        "social_network.csv",
    ]
    file_inventory: dict[str, Any] = {}
    resolved_paths: dict[str, Path] = {}
    for fname in target_files:
        p = _find_extracted_csv(raw_dir, fname)
        if p is not None:
            resolved_paths[fname] = p
            file_inventory[fname] = {
                "path": str(p),
                "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                "row_count": _count_csv_rows(p),
            }
        else:
            file_inventory[fname] = {"present": False}

    # 1. Core table: item_daily_features.csv
    daily_path = resolved_paths["item_daily_features.csv"]
    daily = pd.read_csv(daily_path)
    daily["date_str"] = daily["date"].astype(str).str.slice(0, 8)
    daily["date_dt"] = pd.to_datetime(daily["date_str"], format="%Y%m%d", errors="coerce")

    dup_keys = int(daily.duplicated(subset=["video_id", "date"]).sum())
    video_author_nunique = daily.groupby("video_id")["author_id"].nunique()
    multi_author_videos = int((video_author_nunique > 1).sum())

    videos_per_author = daily.groupby("author_id")["video_id"].nunique()
    days_per_video = daily.groupby("video_id")["date"].nunique()

    # Continuous observation window coverage per video
    vid_span = daily.groupby("video_id")["date_dt"].agg(["min", "max", "nunique"])
    vid_span["span_days"] = (vid_span["max"] - vid_span["min"]).dt.days + 1
    vid_span["coverage_ratio"] = vid_span["nunique"] / vid_span["span_days"].clip(lower=1)

    # Check global calendar dates
    unique_dates = sorted(daily["date_str"].dropna().unique().tolist())
    global_span_days = int((daily["date_dt"].max() - daily["date_dt"].min()).days + 1)

    # Anomaly / data hygiene checks on item_daily_features
    anomalies = {
        "duplicate_video_date_rows": dup_keys,
        "videos_with_multiple_authors": multi_author_videos,
        "null_video_duration": int(daily["video_duration"].isna().sum()),
        "nonpositive_video_duration": int((daily["video_duration"].fillna(0) <= 0).sum()),
        "negative_show_cnt": int((daily["show_cnt"] < 0).sum()),
        "negative_play_cnt": int((daily["play_cnt"] < 0).sum()),
        "play_gt_show_rows": int((daily["play_cnt"] > daily["show_cnt"]).sum()),
        "complete_gt_play_rows": int((daily["complete_play_cnt"] > daily["play_cnt"]).sum()),
        "valid_gt_play_rows": int((daily["valid_play_cnt"] > daily["play_cnt"]).sum()),
        "like_gt_play_rows": int((daily["like_cnt"] > daily["play_cnt"]).sum()),
        "zero_show_positive_play_rows": int(((daily["show_cnt"] == 0) & (daily["play_cnt"] > 0)).sum()),
        "null_video_tag_name": int(daily["video_tag_name"].isna().sum()),
        "video_type_counts": {str(k): int(v) for k, v in daily["video_type"].value_counts(dropna=False).items()},
        "visible_status_counts": {str(k): int(v) for k, v in daily["visible_status"].value_counts(dropna=False).items()},
    }

    # Check play_progress definition vs play_duration / (play_cnt * video_duration)
    valid_pp = daily[(daily["play_cnt"] > 0) & (daily["video_duration"] > 0) & daily["play_progress"].notna()].copy()
    valid_pp["recomputed_progress"] = valid_pp["play_duration"] / (valid_pp["play_cnt"] * valid_pp["video_duration"])
    pp_diff = (valid_pp["play_progress"] - valid_pp["recomputed_progress"]).abs()
    play_progress_audit = {
        "rows_checked": int(valid_pp.shape[0]),
        "median_abs_diff_vs_play_duration_ratio": round(float(pp_diff.median()), 6) if not pp_diff.empty else None,
        "p95_abs_diff": round(float(pp_diff.quantile(0.95)), 6) if not pp_diff.empty else None,
        "daily_play_progress_quantiles": _quantiles(daily["play_progress"]),
    }

    # Missing columns report
    null_rates = {
        col: round(float(daily[col].isna().mean()), 6)
        for col in daily.columns
        if daily[col].isna().any()
    }

    # Metric distributions
    metric_cols = [
        "video_duration",
        "show_cnt",
        "show_user_num",
        "play_cnt",
        "play_user_num",
        "play_duration",
        "complete_play_cnt",
        "valid_play_cnt",
        "long_time_play_cnt",
        "short_time_play_cnt",
        "like_cnt",
        "comment_cnt",
        "collect_cnt",
        "share_cnt",
        "follow_cnt",
        "cancel_follow_cnt",
    ]
    metric_distributions = {col: _quantiles(daily[col]) for col in metric_cols if col in daily.columns}

    # 2. Cross-table join integrity & v2.0 video_id shift audit
    daily_videos = (
        daily.groupby("video_id", as_index=False)
        .agg(
            author_id=("author_id", "first"),
            upload_dt=("upload_dt", "first"),
            video_duration=("video_duration", "median"),
            total_plays=("play_cnt", "sum"),
            total_shows=("show_cnt", "sum"),
            total_follows=("follow_cnt", "sum"),
            obs_days=("date", "nunique"),
        )
    )
    daily_videos["upload_yyyymmdd"] = (
        daily_videos["upload_dt"].astype(str).str.replace("-", "", regex=False).str.slice(0, 8)
    )
    daily_vid_set = set(daily_videos["video_id"].astype(int).tolist())

    caption_df = pd.read_csv(resolved_paths["kuairec_caption_category.csv"], engine="python")
    caption_df["video_id"] = pd.to_numeric(caption_df["video_id"], errors="coerce")
    caption_bad_vid = int(caption_df["video_id"].isna().sum())
    caption_df = caption_df.dropna(subset=["video_id"]).copy()
    caption_df["video_id"] = caption_df["video_id"].astype(int)
    caption_vid_set = set(caption_df["video_id"].tolist())

    raw_cat_df = pd.read_csv(resolved_paths["video_raw_categories_multi.csv"])
    raw_cat_df["video_id"] = raw_cat_df["video_id"].astype(int)
    raw_cat_vid_set = set(raw_cat_df["video_id"].tolist())

    item_cat_df = pd.read_csv(resolved_paths["item_categories.csv"])
    item_cat_df["video_id"] = item_cat_df["video_id"].astype(int)
    item_cat_vid_set = set(item_cat_df["video_id"].tolist())

    # Empirical test for ID=1225 shift on video_raw_categories_multi.csv using upload_date vs upload_dt!
    raw_cat_u = (
        raw_cat_df.groupby("video_id", as_index=False)
        .agg(raw_upload_date=("upload_date", "first"), raw_root_id=("root_id", "first"))
    )
    raw_cat_u["raw_upload_str"] = raw_cat_u["raw_upload_date"].astype(str).str.slice(0, 8)

    # Test direct match vs shifted match (raw_id - 1 for raw_id > 1225)
    m_direct = daily_videos.merge(raw_cat_u, on="video_id", how="inner")
    m_lt = m_direct[m_direct["video_id"] < 1225]
    m_ge = m_direct[m_direct["video_id"] >= 1225]
    direct_match_lt = float((m_lt["upload_yyyymmdd"] == m_lt["raw_upload_str"]).mean()) if len(m_lt) else 0.0
    direct_match_ge = float((m_ge["upload_yyyymmdd"] == m_ge["raw_upload_str"]).mean()) if len(m_ge) else 0.0

    raw_cat_shifted = raw_cat_u[raw_cat_u["video_id"] != 1225].copy()
    raw_cat_shifted["video_id"] = np.where(
        raw_cat_shifted["video_id"] > 1225,
        raw_cat_shifted["video_id"] - 1,
        raw_cat_shifted["video_id"],
    )
    m_shift = daily_videos.merge(raw_cat_shifted, on="video_id", how="inner")
    ms_ge = m_shift[m_shift["video_id"] >= 1225]
    shifted_match_ge = float((ms_ge["upload_yyyymmdd"] == ms_ge["raw_upload_str"]).mean()) if len(ms_ge) else 0.0

    # Also test kuairec_caption_category first_level_category_id vs raw_cat root_id for direct vs shifted!
    cap_cat = caption_df[["video_id", "first_level_category_id"]].copy()
    cap_cat["first_level_category_id"] = pd.to_numeric(cap_cat["first_level_category_id"], errors="coerce")
    c_dir = cap_cat.merge(raw_cat_u, on="video_id", how="inner")
    c_dir_lt = c_dir[c_dir["video_id"] < 1225]
    c_dir_ge = c_dir[c_dir["video_id"] >= 1225]
    cap_vs_raw_direct_lt = float((c_dir_lt["first_level_category_id"] == c_dir_lt["raw_root_id"]).mean()) if len(c_dir_lt) else 0.0
    cap_vs_raw_direct_ge = float((c_dir_ge["first_level_category_id"] == c_dir_ge["raw_root_id"]).mean()) if len(c_dir_ge) else 0.0

    c_shf = cap_cat.merge(raw_cat_shifted, on="video_id", how="inner")
    c_shf_ge = c_shf[c_shf["video_id"] >= 1225]
    cap_vs_raw_shifted_ge = float((c_shf_ge["first_level_category_id"] == c_shf_ge["raw_root_id"]).mean()) if len(c_shf_ge) else 0.0

    # Also check caption_df alignment with item_categories.csv (`feat` contains first_level_category_id)
    ic_check = cap_cat.merge(item_cat_df, on="video_id", how="inner")
    def _feat_contains(row: Any) -> bool:
        try:
            cid = int(row["first_level_category_id"])
            return f"[{cid}," in str(row["feat"]) or f" {cid}," in str(row["feat"]) or f"[{cid}]" in str(row["feat"]) or f" {cid}]" in str(row["feat"])
        except Exception:
            return False
    ic_lt = ic_check[ic_check["video_id"] < 1225]
    ic_ge = ic_check[ic_check["video_id"] >= 1225]
    cap_vs_ic_lt = float(ic_lt.apply(_feat_contains, axis=1).mean()) if len(ic_lt) else 0.0
    cap_vs_ic_ge = float(ic_ge.apply(_feat_contains, axis=1).mean()) if len(ic_ge) else 0.0

    id_alignment_audit = {
        "daily_video_id_min_max": [int(daily_videos["video_id"].min()), int(daily_videos["video_id"].max())],
        "daily_video_count": len(daily_vid_set),
        "caption_video_id_min_max": [int(caption_df["video_id"].min()), int(caption_df["video_id"].max())],
        "caption_video_count": len(caption_vid_set),
        "caption_bad_video_id_rows": caption_bad_vid,
        "raw_cat_video_id_min_max": [int(raw_cat_df["video_id"].min()), int(raw_cat_df["video_id"].max())],
        "raw_cat_video_count": len(raw_cat_vid_set),
        "raw_cat_has_10728": 10728 in raw_cat_vid_set,
        "item_cat_video_count": len(item_cat_vid_set),
        "overlap_daily_and_caption": len(daily_vid_set & caption_vid_set),
        "overlap_daily_and_raw_cat": len(daily_vid_set & raw_cat_vid_set),
        "overlap_daily_and_item_cat": len(daily_vid_set & item_cat_vid_set),
        "raw_cat_upload_date_match_direct_lt_1225": round(direct_match_lt, 4),
        "raw_cat_upload_date_match_direct_ge_1225": round(direct_match_ge, 4),
        "raw_cat_upload_date_match_shifted_ge_1225": round(shifted_match_ge, 4),
        "caption_vs_raw_root_direct_lt_1225": round(cap_vs_raw_direct_lt, 4),
        "caption_vs_raw_root_direct_ge_1225": round(cap_vs_raw_direct_ge, 4),
        "caption_vs_raw_root_shifted_ge_1225": round(cap_vs_raw_shifted_ge, 4),
        "caption_vs_item_cat_feat_lt_1225": round(cap_vs_ic_lt, 4),
        "caption_vs_item_cat_feat_ge_1225": round(cap_vs_ic_ge, 4),
        "raw_cat_requires_v2_shift": bool(shifted_match_ge > direct_match_ge + 0.2),
    }

    # 3. Caption & Category coverage
    cap_clean = caption_df.drop_duplicates(subset=["video_id"], keep="first")
    def _non_empty(s: Any) -> float:
        return round(float((s.notna() & (~s.astype(str).str.strip().isin(["", "UNKNOWN", "[]", "nan", "None"]))).mean()), 4)

    category_coverage = {
        "caption_non_empty_rate": _non_empty(cap_clean["caption"]),
        "manual_cover_text_non_empty_rate": _non_empty(cap_clean["manual_cover_text"]),
        "topic_tag_non_empty_rate": _non_empty(cap_clean["topic_tag"]),
        "first_level_cat_coverage": _non_empty(cap_clean["first_level_category_name"]),
        "second_level_cat_coverage": _non_empty(cap_clean["second_level_category_name"]),
        "third_level_cat_coverage": _non_empty(cap_clean["third_level_category_name"]),
        "top_15_first_level_categories": {
            str(k): int(v)
            for k, v in cap_clean["first_level_category_name"].value_counts().head(15).items()
        },
        "raw_cat_rows_per_video_quantiles": _quantiles(raw_cat_df.groupby("video_id").size()),
        "raw_cat_levels": {str(k): int(v) for k, v in raw_cat_df["category_level"].value_counts().sort_index().items()},
    }

    # 4. Compare interaction matrices vs item_daily_features + user_id vs author_id overlap
    user_df = pd.read_csv(resolved_paths["user_features.csv"], usecols=["user_id", "is_video_author", "fans_user_num"])
    author_set = set(daily["author_id"].dropna().astype(int).tolist())
    user_set = set(user_df["user_id"].dropna().astype(int).tolist())

    small_df = pd.read_csv(resolved_paths["small_matrix.csv"], usecols=["user_id", "video_id", "date", "watch_ratio"])
    small_stats = {
        "rows": len(small_df),
        "unique_users": int(small_df["user_id"].nunique()),
        "unique_videos": int(small_df["video_id"].nunique()),
        "date_min": int(small_df["date"].dropna().min()),
        "date_max": int(small_df["date"].dropna().max()),
        "watch_ratio_quantiles": _quantiles(small_df["watch_ratio"]),
    }

    # Read big_matrix in chunks to avoid high peak RAM
    big_users: set[int] = set()
    big_videos: set[int] = set()
    big_rows = 0
    big_date_min: int | None = None
    big_date_max: int | None = None
    for chunk in pd.read_csv(
        resolved_paths["big_matrix.csv"],
        usecols=["user_id", "video_id", "date"],
        chunksize=1_000_000,
    ):
        big_rows += len(chunk)
        big_users.update(chunk["user_id"].dropna().astype(int).tolist())
        big_videos.update(chunk["video_id"].dropna().astype(int).tolist())
        dmin = int(chunk["date"].dropna().min())
        dmax = int(chunk["date"].dropna().max())
        big_date_min = dmin if big_date_min is None else min(big_date_min, dmin)
        big_date_max = dmax if big_date_max is None else max(big_date_max, dmax)

    big_stats = {
        "rows": big_rows,
        "unique_users": len(big_users),
        "unique_videos": len(big_videos),
        "date_min": big_date_min,
        "date_max": big_date_max,
    }

    scope_comparison = {
        "item_daily_features_date_range": [unique_dates[0], unique_dates[-1]],
        "item_daily_features_unique_dates": len(unique_dates),
        "item_daily_features_calendar_span_days": global_span_days,
        "item_daily_features_total_plays_sum": int(daily["play_cnt"].sum()),
        "small_matrix": small_stats,
        "big_matrix": big_stats,
        "user_features_count": len(user_set),
        "author_count_in_daily": len(author_set),
        "raw_integer_overlap_user_id_and_author_id": len(user_set & author_set),
        "user_author_warning": (
            "author_id in item_daily_features and user_id in user_features/matrices come from "
            "independent anonymized ID spaces; numeric overlap is coincidental and MUST NOT be joined."
        ),
    }

    # 5. Author richness distribution & top candidate demo authors
    author_summary = (
        daily.groupby("author_id", as_index=False)
        .agg(
            video_count=("video_id", "nunique"),
            daily_rows=("date", "size"),
            active_days=("date", "nunique"),
            min_date=("date_str", "min"),
            max_date=("date_str", "max"),
            total_shows=("show_cnt", "sum"),
            total_plays=("play_cnt", "sum"),
            total_follows=("follow_cnt", "sum"),
            total_likes=("like_cnt", "sum"),
            total_collects=("collect_cnt", "sum"),
        )
    )
    # Also attach distinct first-level categories per author
    v_cat = daily_videos[["video_id", "author_id"]].merge(
        cap_clean[["video_id", "first_level_category_name"]], on="video_id", how="left"
    )
    author_cats = v_cat.groupby("author_id")["first_level_category_name"].nunique().rename("category_count")
    author_summary = author_summary.merge(author_cats, on="author_id", how="left")
    author_summary = author_summary.sort_values(
        by=["video_count", "active_days", "total_plays"], ascending=[False, False, False]
    )

    videos_per_author_buckets = {
        "1_video": int((videos_per_author == 1).sum()),
        "2_to_4_videos": int(((videos_per_author >= 2) & (videos_per_author <= 4)).sum()),
        "5_to_9_videos": int(((videos_per_author >= 5) & (videos_per_author <= 9)).sum()),
        "10_to_19_videos": int(((videos_per_author >= 10) & (videos_per_author <= 19)).sum()),
        "20_plus_videos": int((videos_per_author >= 20).sum()),
    }

    return {
        "file_inventory": file_inventory,
        "core_summary": {
            "item_daily_rows": len(daily),
            "unique_videos": int(daily["video_id"].nunique()),
            "unique_authors": int(daily["author_id"].nunique()),
            "date_min": unique_dates[0],
            "date_max": unique_dates[-1],
            "unique_dates": len(unique_dates),
            "calendar_span_days": global_span_days,
            "videos_per_author_quantiles": _quantiles(videos_per_author),
            "videos_per_author_buckets": videos_per_author_buckets,
            "obs_days_per_video_quantiles": _quantiles(days_per_video),
            "continuous_window_coverage_quantiles": _quantiles(vid_span["coverage_ratio"]),
            "full_continuity_video_rate": round(float((vid_span["coverage_ratio"] >= 0.999).mean()), 4),
        },
        "anomalies": anomalies,
        "null_rates": null_rates,
        "play_progress_audit": play_progress_audit,
        "metric_distributions": metric_distributions,
        "id_alignment_audit": id_alignment_audit,
        "category_coverage": category_coverage,
        "scope_comparison": scope_comparison,
        "top_25_authors": author_summary.head(25).to_dict(orient="records"),
    }


def main() -> None:
    root = Path(__file__).resolve().parents[4]
    raw_dir = root / "data" / "kuairec" / "raw"
    report = run_kuairec_eda(raw_dir)
    out_path = root / "data" / "kuairec" / "eda_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved EDA report to {out_path}")
    print(json.dumps({k: report[k] for k in ("file_inventory", "core_summary", "id_alignment_audit", "anomalies")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
