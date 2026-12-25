"""Independent SQLite schema (Detail tables + Analytics views) for KuaiRec real dataset."""

from __future__ import annotations

import sqlite3
from pathlib import Path

KUAIREC_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS kuairec_etl_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS kr_authors (
    author_id INTEGER PRIMARY KEY,
    creator_key TEXT NOT NULL UNIQUE,
    display_name TEXT NOT NULL,
    primary_category TEXT NOT NULL DEFAULT '未知',
    category_count INTEGER NOT NULL DEFAULT 0,
    video_count INTEGER NOT NULL DEFAULT 0,
    daily_row_count INTEGER NOT NULL DEFAULT 0,
    active_days INTEGER NOT NULL DEFAULT 0,
    first_date TEXT,
    last_date TEXT,
    total_shows INTEGER NOT NULL DEFAULT 0,
    total_plays INTEGER NOT NULL DEFAULT 0,
    total_follows INTEGER NOT NULL DEFAULT 0,
    total_likes INTEGER NOT NULL DEFAULT 0,
    total_collects INTEGER,
    is_demo_creator INTEGER NOT NULL DEFAULT 0 CHECK (is_demo_creator IN (0, 1)),
    demo_note TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS kr_videos (
    video_id INTEGER PRIMARY KEY,
    author_id INTEGER NOT NULL,
    video_type TEXT NOT NULL DEFAULT 'NORMAL',
    upload_dt TEXT,
    upload_type TEXT NOT NULL DEFAULT '',
    visible_status TEXT NOT NULL DEFAULT 'public',
    video_duration_ms REAL,
    video_duration_sec REAL,
    duration_bucket TEXT NOT NULL DEFAULT 'unknown',
    video_width INTEGER,
    video_height INTEGER,
    music_id INTEGER,
    video_tag_id INTEGER,
    video_tag_name TEXT,
    manual_cover_text TEXT,
    caption TEXT,
    topic_tags_json TEXT NOT NULL DEFAULT '[]',
    first_level_category_id INTEGER,
    first_level_category_name TEXT NOT NULL DEFAULT '未知',
    second_level_category_id INTEGER,
    second_level_category_name TEXT,
    third_level_category_id INTEGER,
    third_level_category_name TEXT,
    item_cat_ids_json TEXT NOT NULL DEFAULT '[]',
    first_obs_date TEXT,
    last_obs_date TEXT,
    obs_days INTEGER NOT NULL DEFAULT 0,
    obs_span_days INTEGER NOT NULL DEFAULT 0,
    obs_continuity_ratio REAL NOT NULL DEFAULT 0.0,
    FOREIGN KEY (author_id) REFERENCES kr_authors(author_id)
);

CREATE TABLE IF NOT EXISTS kr_video_raw_categories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id INTEGER NOT NULL,
    category_id INTEGER NOT NULL,
    category_name TEXT NOT NULL,
    category_level INTEGER NOT NULL,
    prob REAL,
    source INTEGER,
    upload_date TEXT,
    category_online INTEGER,
    root_id INTEGER,
    root_name TEXT,
    parent_id INTEGER,
    parent_name TEXT,
    cat_type INTEGER,
    FOREIGN KEY (video_id) REFERENCES kr_videos(video_id)
);

CREATE TABLE IF NOT EXISTS kr_video_daily_metrics (
    video_id INTEGER NOT NULL,
    metric_date TEXT NOT NULL,
    author_id INTEGER NOT NULL,
    days_since_upload INTEGER,
    show_cnt INTEGER NOT NULL DEFAULT 0,
    show_user_num INTEGER NOT NULL DEFAULT 0,
    play_cnt INTEGER NOT NULL DEFAULT 0,
    play_user_num INTEGER NOT NULL DEFAULT 0,
    play_duration_ms INTEGER NOT NULL DEFAULT 0,
    complete_play_cnt INTEGER NOT NULL DEFAULT 0,
    complete_play_user_num INTEGER NOT NULL DEFAULT 0,
    valid_play_cnt INTEGER NOT NULL DEFAULT 0,
    valid_play_user_num INTEGER NOT NULL DEFAULT 0,
    long_time_play_cnt INTEGER NOT NULL DEFAULT 0,
    long_time_play_user_num INTEGER NOT NULL DEFAULT 0,
    short_time_play_cnt INTEGER NOT NULL DEFAULT 0,
    short_time_play_user_num INTEGER NOT NULL DEFAULT 0,
    play_progress REAL,
    comment_stay_duration_ms INTEGER NOT NULL DEFAULT 0,
    like_cnt INTEGER NOT NULL DEFAULT 0,
    like_user_num INTEGER NOT NULL DEFAULT 0,
    cancel_like_cnt INTEGER NOT NULL DEFAULT 0,
    comment_cnt INTEGER NOT NULL DEFAULT 0,
    comment_user_num INTEGER NOT NULL DEFAULT 0,
    follow_cnt INTEGER NOT NULL DEFAULT 0,
    follow_user_num INTEGER NOT NULL DEFAULT 0,
    cancel_follow_cnt INTEGER NOT NULL DEFAULT 0,
    share_cnt INTEGER NOT NULL DEFAULT 0,
    download_cnt INTEGER NOT NULL DEFAULT 0,
    report_cnt INTEGER NOT NULL DEFAULT 0,
    reduce_similar_cnt INTEGER NOT NULL DEFAULT 0,
    collect_cnt INTEGER,
    collect_user_num INTEGER,
    cancel_collect_cnt INTEGER,
    PRIMARY KEY (video_id, metric_date),
    FOREIGN KEY (video_id) REFERENCES kr_videos(video_id),
    FOREIGN KEY (author_id) REFERENCES kr_authors(author_id)
);

CREATE TABLE IF NOT EXISTS kr_video_interaction_summary (
    video_id INTEGER NOT NULL,
    matrix_name TEXT NOT NULL CHECK (matrix_name IN ('small_matrix', 'big_matrix')),
    interaction_count INTEGER NOT NULL DEFAULT 0,
    unique_sample_users INTEGER NOT NULL DEFAULT 0,
    mean_watch_ratio REAL,
    median_watch_ratio REAL,
    p25_watch_ratio REAL,
    p75_watch_ratio REAL,
    deep_watch_rate REAL,
    replay_rate REAL,
    date_min TEXT,
    date_max TEXT,
    PRIMARY KEY (video_id, matrix_name),
    FOREIGN KEY (video_id) REFERENCES kr_videos(video_id)
);

CREATE VIRTUAL TABLE IF NOT EXISTS kr_video_content_fts USING fts5(
    video_id UNINDEXED,
    caption,
    manual_cover_text,
    topic_tags,
    video_tag_name,
    category_path,
    tokenize='unicode61'
);
"""

KUAIREC_INDEXES_AND_VIEWS_SQL = """
CREATE INDEX IF NOT EXISTS idx_kr_authors_demo ON kr_authors(is_demo_creator DESC, video_count DESC);
CREATE INDEX IF NOT EXISTS idx_kr_videos_author ON kr_videos(author_id, upload_dt DESC);
CREATE INDEX IF NOT EXISTS idx_kr_videos_cat_dur ON kr_videos(first_level_category_name, duration_bucket);
CREATE INDEX IF NOT EXISTS idx_kr_rawcat_video ON kr_video_raw_categories(video_id, category_level);
CREATE INDEX IF NOT EXISTS idx_kr_rawcat_name ON kr_video_raw_categories(category_name, category_level);
CREATE INDEX IF NOT EXISTS idx_kr_daily_author_date ON kr_video_daily_metrics(author_id, metric_date);
CREATE INDEX IF NOT EXISTS idx_kr_daily_date ON kr_video_daily_metrics(metric_date);
CREATE INDEX IF NOT EXISTS idx_kr_daily_video_lifecycle ON kr_video_daily_metrics(video_id, days_since_upload);

DROP VIEW IF EXISTS v_kr_video_summary;
CREATE VIEW v_kr_video_summary AS
SELECT
    v.video_id,
    v.author_id,
    v.caption,
    v.manual_cover_text,
    v.first_level_category_name AS category,
    v.second_level_category_name AS category_l2,
    v.third_level_category_name AS category_l3,
    v.video_duration_sec,
    v.duration_bucket,
    v.upload_dt,
    v.video_type,
    v.visible_status,
    v.obs_days,
    v.obs_continuity_ratio,
    MIN(d.metric_date) AS first_date,
    MAX(d.metric_date) AS last_date,
    SUM(d.show_cnt) AS shows,
    SUM(d.play_cnt) AS plays,
    SUM(d.valid_play_cnt) AS valid_plays,
    SUM(d.complete_play_cnt) AS complete_plays,
    SUM(d.long_time_play_cnt) AS long_plays,
    SUM(d.short_time_play_cnt) AS short_plays,
    SUM(d.play_duration_ms) AS total_play_duration_ms,
    SUM(d.like_cnt) AS likes,
    SUM(d.comment_cnt) AS comments,
    SUM(CASE WHEN d.collect_cnt IS NOT NULL THEN d.collect_cnt ELSE 0 END) AS collects_non_null_sum,
    SUM(CASE WHEN d.collect_cnt IS NOT NULL THEN d.play_cnt ELSE 0 END) AS collect_eligible_plays,
    COUNT(d.collect_cnt) AS collect_obs_days,
    SUM(d.share_cnt) AS shares,
    SUM(d.follow_cnt) AS new_follows,
    SUM(d.cancel_follow_cnt) AS cancel_follows,
    SUM(d.follow_cnt) - SUM(d.cancel_follow_cnt) AS net_follows,
    CASE WHEN SUM(d.show_cnt) > 0 THEN CAST(SUM(d.play_cnt) AS REAL) / SUM(d.show_cnt) END AS play_to_show_ratio,
    CASE WHEN SUM(d.play_cnt) > 0 THEN CAST(SUM(d.complete_play_cnt) AS REAL) / SUM(d.play_cnt) END AS completion_rate,
    CASE WHEN SUM(d.play_cnt) > 0 THEN CAST(SUM(d.valid_play_cnt) AS REAL) / SUM(d.play_cnt) END AS valid_play_rate,
    CASE WHEN SUM(d.play_cnt) > 0 THEN CAST(SUM(d.long_time_play_cnt) AS REAL) / SUM(d.play_cnt) END AS long_play_rate,
    CASE WHEN SUM(d.play_cnt) > 0 THEN CAST(SUM(d.short_time_play_cnt) AS REAL) / SUM(d.play_cnt) END AS short_play_rate,
    CASE WHEN SUM(d.play_cnt) > 0 THEN (CAST(SUM(d.play_duration_ms) AS REAL) / 1000.0) / SUM(d.play_cnt) END AS avg_watch_sec,
    CASE WHEN SUM(CASE WHEN d.play_progress IS NOT NULL THEN d.play_cnt ELSE 0 END) > 0
         THEN SUM(CASE WHEN d.play_progress IS NOT NULL THEN d.play_progress * d.play_cnt ELSE 0.0 END)
              / SUM(CASE WHEN d.play_progress IS NOT NULL THEN d.play_cnt ELSE 0 END)
    END AS avg_play_progress,
    CASE WHEN SUM(d.play_cnt) > 0 THEN CAST(SUM(d.like_cnt) AS REAL) / SUM(d.play_cnt) END AS like_rate,
    CASE WHEN SUM(d.play_cnt) > 0 THEN CAST(SUM(d.comment_cnt) AS REAL) / SUM(d.play_cnt) END AS comment_rate,
    CASE WHEN SUM(CASE WHEN d.collect_cnt IS NOT NULL THEN d.play_cnt ELSE 0 END) > 0
         THEN CAST(SUM(CASE WHEN d.collect_cnt IS NOT NULL THEN d.collect_cnt ELSE 0 END) AS REAL)
              / SUM(CASE WHEN d.collect_cnt IS NOT NULL THEN d.play_cnt ELSE 0 END)
    END AS collect_rate,
    CASE WHEN SUM(d.play_cnt) > 0 THEN CAST(SUM(d.share_cnt) AS REAL) / SUM(d.play_cnt) END AS share_rate,
    CASE WHEN SUM(d.play_cnt) > 0
         THEN CAST(SUM(d.like_cnt) + SUM(d.comment_cnt) + SUM(d.share_cnt) + SUM(COALESCE(d.collect_cnt, 0)) AS REAL) / SUM(d.play_cnt)
    END AS engagement_rate,
    CASE WHEN SUM(d.play_cnt) > 0 THEN CAST(SUM(d.follow_cnt) AS REAL) * 1000.0 / SUM(d.play_cnt) END AS follows_per_1000_plays
FROM kr_videos v
JOIN kr_video_daily_metrics d ON d.video_id = v.video_id
GROUP BY v.video_id;

DROP VIEW IF EXISTS v_kr_author_summary;
CREATE VIEW v_kr_author_summary AS
SELECT
    a.author_id,
    a.creator_key,
    a.display_name,
    a.primary_category,
    a.video_count AS sample_video_count,
    a.active_days,
    a.first_date,
    a.last_date,
    SUM(d.show_cnt) AS shows,
    SUM(d.play_cnt) AS plays,
    SUM(d.valid_play_cnt) AS valid_plays,
    SUM(d.complete_play_cnt) AS complete_plays,
    SUM(d.like_cnt) AS likes,
    SUM(d.comment_cnt) AS comments,
    SUM(d.share_cnt) AS shares,
    SUM(d.follow_cnt) AS new_follows,
    SUM(d.cancel_follow_cnt) AS cancel_follows,
    SUM(d.follow_cnt) - SUM(d.cancel_follow_cnt) AS net_follows,
    CASE WHEN SUM(d.play_cnt) > 0 THEN CAST(SUM(d.complete_play_cnt) AS REAL) / SUM(d.play_cnt) END AS completion_rate,
    CASE WHEN SUM(d.play_cnt) > 0 THEN CAST(SUM(d.valid_play_cnt) AS REAL) / SUM(d.play_cnt) END AS valid_play_rate,
    CASE WHEN SUM(d.play_cnt) > 0 THEN CAST(SUM(d.like_cnt) AS REAL) / SUM(d.play_cnt) END AS like_rate,
    CASE WHEN SUM(d.play_cnt) > 0 THEN CAST(SUM(d.follow_cnt) AS REAL) * 1000.0 / SUM(d.play_cnt) END AS follows_per_1000_plays
FROM kr_authors a
JOIN kr_video_daily_metrics d ON d.author_id = a.author_id
GROUP BY a.author_id;

DROP VIEW IF EXISTS v_kr_category_summary;
CREATE VIEW v_kr_category_summary AS
SELECT
    v.first_level_category_name AS category,
    COUNT(DISTINCT v.video_id) AS video_count,
    COUNT(*) AS daily_rows,
    SUM(d.show_cnt) AS shows,
    SUM(d.play_cnt) AS plays,
    SUM(d.valid_play_cnt) AS valid_plays,
    SUM(d.complete_play_cnt) AS complete_plays,
    SUM(d.like_cnt) AS likes,
    SUM(d.comment_cnt) AS comments,
    SUM(d.share_cnt) AS shares,
    SUM(d.follow_cnt) AS new_follows,
    CASE WHEN SUM(d.show_cnt) > 0 THEN CAST(SUM(d.play_cnt) AS REAL) / SUM(d.show_cnt) END AS play_to_show_ratio,
    CASE WHEN SUM(d.play_cnt) > 0 THEN CAST(SUM(d.complete_play_cnt) AS REAL) / SUM(d.play_cnt) END AS completion_rate,
    CASE WHEN SUM(d.play_cnt) > 0 THEN CAST(SUM(d.valid_play_cnt) AS REAL) / SUM(d.play_cnt) END AS valid_play_rate,
    CASE WHEN SUM(d.play_cnt) > 0 THEN CAST(SUM(d.like_cnt) AS REAL) / SUM(d.play_cnt) END AS like_rate,
    CASE WHEN SUM(CASE WHEN d.collect_cnt IS NOT NULL THEN d.play_cnt ELSE 0 END) > 0
         THEN CAST(SUM(CASE WHEN d.collect_cnt IS NOT NULL THEN d.collect_cnt ELSE 0 END) AS REAL)
              / SUM(CASE WHEN d.collect_cnt IS NOT NULL THEN d.play_cnt ELSE 0 END)
    END AS collect_rate,
    CASE WHEN SUM(d.play_cnt) > 0 THEN CAST(SUM(d.follow_cnt) AS REAL) * 1000.0 / SUM(d.play_cnt) END AS follows_per_1000_plays
FROM kr_videos v
JOIN kr_video_daily_metrics d ON d.video_id = v.video_id
GROUP BY v.first_level_category_name;

DROP VIEW IF EXISTS v_kr_video_lifecycle;
CREATE VIEW v_kr_video_lifecycle AS
SELECT
    d.video_id,
    d.author_id,
    v.first_level_category_name AS category,
    CASE
        WHEN d.days_since_upload IS NULL OR d.days_since_upload < 0 THEN 'unknown'
        WHEN d.days_since_upload <= 3 THEN 'day_0_3'
        WHEN d.days_since_upload <= 7 THEN 'day_4_7'
        WHEN d.days_since_upload <= 14 THEN 'day_8_14'
        WHEN d.days_since_upload <= 30 THEN 'day_15_30'
        ELSE 'day_31_plus'
    END AS lifecycle_stage,
    COUNT(*) AS observed_days,
    SUM(d.show_cnt) AS shows,
    SUM(d.play_cnt) AS plays,
    SUM(d.complete_play_cnt) AS complete_plays,
    SUM(d.follow_cnt) AS new_follows,
    CASE WHEN SUM(d.play_cnt) > 0 THEN CAST(SUM(d.complete_play_cnt) AS REAL) / SUM(d.play_cnt) END AS completion_rate,
    CASE WHEN SUM(d.play_cnt) > 0 THEN CAST(SUM(d.follow_cnt) AS REAL) * 1000.0 / SUM(d.play_cnt) END AS follows_per_1000_plays
FROM kr_video_daily_metrics d
JOIN kr_videos v ON v.video_id = d.video_id
GROUP BY d.video_id, lifecycle_stage;

DROP VIEW IF EXISTS v_kr_category_duration_baseline;
CREATE VIEW v_kr_category_duration_baseline AS
SELECT
    v.first_level_category_name AS category,
    v.duration_bucket,
    COUNT(DISTINCT v.video_id) AS video_count,
    SUM(d.play_cnt) AS plays,
    CASE WHEN SUM(d.show_cnt) > 0 THEN CAST(SUM(d.play_cnt) AS REAL) / SUM(d.show_cnt) END AS play_to_show_ratio,
    CASE WHEN SUM(d.play_cnt) > 0 THEN CAST(SUM(d.complete_play_cnt) AS REAL) / SUM(d.play_cnt) END AS completion_rate,
    CASE WHEN SUM(d.play_cnt) > 0 THEN CAST(SUM(d.valid_play_cnt) AS REAL) / SUM(d.play_cnt) END AS valid_play_rate,
    CASE WHEN SUM(d.play_cnt) > 0 THEN CAST(SUM(d.like_cnt) AS REAL) / SUM(d.play_cnt) END AS like_rate,
    CASE WHEN SUM(d.play_cnt) > 0 THEN CAST(SUM(d.follow_cnt) AS REAL) * 1000.0 / SUM(d.play_cnt) END AS follows_per_1000_plays
FROM kr_videos v
JOIN kr_video_daily_metrics d ON d.video_id = v.video_id
GROUP BY v.first_level_category_name, v.duration_bucket;

DROP VIEW IF EXISTS v_kr_video_rankings;
CREATE VIEW v_kr_video_rankings AS
SELECT
    video_id,
    author_id,
    category,
    duration_bucket,
    plays,
    completion_rate,
    follows_per_1000_plays,
    RANK() OVER (PARTITION BY category ORDER BY plays DESC) AS rank_plays_in_category,
    PERCENT_RANK() OVER (PARTITION BY category ORDER BY plays ASC) AS pct_rank_plays_in_category,
    PERCENT_RANK() OVER (PARTITION BY category ORDER BY COALESCE(completion_rate, 0.0) ASC) AS pct_rank_completion_in_category,
    PERCENT_RANK() OVER (PARTITION BY category ORDER BY COALESCE(follows_per_1000_plays, 0.0) ASC) AS pct_rank_follows_eff_in_category
FROM v_kr_video_summary;
"""


def open_kuairec_db(db_path: Path) -> sqlite3.Connection:
    """Open independent KuaiRec analytics SQLite database with performance pragmas."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA temp_store = MEMORY;")
    return conn


def ensure_kuairec_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(KUAIREC_SCHEMA_SQL)
    conn.commit()


def ensure_kuairec_indexes_and_views(conn: sqlite3.Connection) -> None:
    conn.executescript(KUAIREC_INDEXES_AND_VIEWS_SQL)
    conn.commit()
