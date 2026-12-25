"""SQLite schema for the CreatorOps simulated video platform business data layer (M7)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

PLATFORM_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS platform_seed_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS creators (
    creator_id TEXT PRIMARY KEY,
    handle TEXT NOT NULL UNIQUE,
    display_name TEXT NOT NULL,
    primary_category TEXT NOT NULL CHECK (
        primary_category IN ('ai_tech', 'coding', 'gaming', 'lifestyle', 'knowledge', 'design', 'finance')
    ),
    tier TEXT NOT NULL CHECK (tier IN ('emerging', 'growing', 'established', 'partner')),
    initial_followers_before_window INTEGER NOT NULL DEFAULT 0 CHECK (initial_followers_before_window >= 0),
    follower_count INTEGER NOT NULL DEFAULT 0 CHECK (follower_count >= 0),
    is_real_name_verified INTEGER NOT NULL DEFAULT 0 CHECK (is_real_name_verified IN (0, 1)),
    real_name_verified_at TEXT,
    is_incentive_enabled INTEGER NOT NULL DEFAULT 0 CHECK (is_incentive_enabled IN (0, 1)),
    incentive_enabled_at TEXT,
    client_platform TEXT NOT NULL CHECK (
        client_platform IN ('web', 'ios', 'android', 'desktop_win', 'desktop_mac')
    ),
    client_version TEXT NOT NULL DEFAULT '4.12.0',
    account_status TEXT NOT NULL DEFAULT 'active' CHECK (
        account_status IN ('active', 'restricted', 'under_review')
    ),
    joined_at TEXT NOT NULL,
    avg_upload_interval_days REAL NOT NULL DEFAULT 6.0,
    baseline_ctr REAL NOT NULL DEFAULT 0.055,
    baseline_completion_rate REAL NOT NULL DEFAULT 0.42,
    bio TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_creators_cat_tier
    ON creators(primary_category, tier);

CREATE TABLE IF NOT EXISTS creator_account_events (
    event_id TEXT PRIMARY KEY,
    creator_id TEXT NOT NULL,
    event_type TEXT NOT NULL CHECK (
        event_type IN (
            'violation_warning',
            'violation_strike',
            'copyright_claim',
            'verification_passed',
            'verification_rejected',
            'incentive_applied',
            'incentive_suspended',
            'feature_unlock',
            'client_upgraded',
            'topic_pivot',
            'upload_pause'
        )
    ),
    severity TEXT NOT NULL DEFAULT 'info' CHECK (severity IN ('info', 'low', 'medium', 'high')),
    occurred_at TEXT NOT NULL,
    expires_at TEXT,
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'resolved', 'expired', 'appealed')),
    related_video_id TEXT,
    summary TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (creator_id) REFERENCES creators(creator_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_account_events_creator_time
    ON creator_account_events(creator_id, occurred_at DESC);

CREATE TABLE IF NOT EXISTS platform_videos (
    video_id TEXT PRIMARY KEY,
    creator_id TEXT NOT NULL,
    title TEXT NOT NULL,
    category TEXT NOT NULL CHECK (
        category IN ('ai_tech', 'coding', 'gaming', 'lifestyle', 'knowledge', 'design', 'finance')
    ),
    topic_cluster TEXT NOT NULL DEFAULT '',
    series_name TEXT NOT NULL DEFAULT '',
    duration_sec INTEGER NOT NULL CHECK (duration_sec > 0),
    is_original INTEGER NOT NULL DEFAULT 1 CHECK (is_original IN (0, 1)),
    visibility TEXT NOT NULL DEFAULT 'public' CHECK (
        visibility IN ('public', 'unlisted', 'private', 'removed')
    ),
    publish_status TEXT NOT NULL DEFAULT 'published' CHECK (
        publish_status IN ('published', 'scheduled', 'review_rejected', 'taken_down')
    ),
    published_at TEXT NOT NULL,
    published_date TEXT NOT NULL,
    publish_hour INTEGER NOT NULL CHECK (publish_hour BETWEEN 0 AND 23),
    publish_weekday INTEGER NOT NULL CHECK (publish_weekday BETWEEN 0 AND 6),
    cover_style TEXT NOT NULL CHECK (
        cover_style IN ('demo_screenshot', 'face_reaction', 'text_heavy', 'minimal_diagram', 'split_compare', 'product_closeup')
    ),
    title_length INTEGER NOT NULL DEFAULT 0,
    title_has_scenario INTEGER NOT NULL DEFAULT 0 CHECK (title_has_scenario IN (0, 1)),
    title_has_number INTEGER NOT NULL DEFAULT 0 CHECK (title_has_number IN (0, 1)),
    tags_json TEXT NOT NULL DEFAULT '[]',
    upload_client TEXT NOT NULL DEFAULT 'web' CHECK (
        upload_client IN ('web', 'ios', 'android', 'desktop_win', 'desktop_mac')
    ),
    upload_client_version TEXT NOT NULL DEFAULT '4.12.0',
    FOREIGN KEY (creator_id) REFERENCES creators(creator_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_pvideos_creator_date
    ON platform_videos(creator_id, published_date DESC);

CREATE INDEX IF NOT EXISTS idx_pvideos_creator_topic
    ON platform_videos(creator_id, category, topic_cluster, published_date DESC);

CREATE TABLE IF NOT EXISTS video_snapshots_24h (
    video_id TEXT PRIMARY KEY,
    creator_id TEXT NOT NULL,
    snapshot_end_at TEXT NOT NULL,
    impressions INTEGER NOT NULL CHECK (impressions >= 0),
    clicks INTEGER NOT NULL CHECK (clicks >= 0 AND clicks <= impressions),
    views INTEGER NOT NULL CHECK (views >= 0),
    ctr REAL NOT NULL CHECK (ctr >= 0.0 AND ctr <= 1.0),
    avg_watch_sec REAL NOT NULL CHECK (avg_watch_sec >= 0.0),
    watch_time_sec REAL NOT NULL CHECK (watch_time_sec >= 0.0),
    completion_rate REAL NOT NULL CHECK (completion_rate >= 0.0 AND completion_rate <= 1.0),
    retention_3s REAL NOT NULL CHECK (retention_3s >= 0.0 AND retention_3s <= 1.0),
    retention_5s REAL NOT NULL CHECK (retention_5s >= 0.0 AND retention_5s <= 1.0),
    retention_30s REAL NOT NULL CHECK (retention_30s >= 0.0 AND retention_30s <= 1.0),
    likes INTEGER NOT NULL CHECK (likes >= 0),
    favorites INTEGER NOT NULL CHECK (favorites >= 0),
    comments INTEGER NOT NULL CHECK (comments >= 0),
    shares INTEGER NOT NULL CHECK (shares >= 0),
    new_followers INTEGER NOT NULL CHECK (new_followers >= 0),
    unfollows_attributed INTEGER NOT NULL DEFAULT 0 CHECK (unfollows_attributed >= 0),
    FOREIGN KEY (video_id) REFERENCES platform_videos(video_id) ON DELETE CASCADE,
    FOREIGN KEY (creator_id) REFERENCES creators(creator_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_snapshots_creator
    ON video_snapshots_24h(creator_id);

CREATE TABLE IF NOT EXISTS video_daily_metrics (
    video_id TEXT NOT NULL,
    metric_date TEXT NOT NULL,
    creator_id TEXT NOT NULL,
    days_since_publish INTEGER NOT NULL CHECK (days_since_publish >= 0),
    impressions INTEGER NOT NULL CHECK (impressions >= 0),
    clicks INTEGER NOT NULL CHECK (clicks >= 0 AND clicks <= impressions),
    views INTEGER NOT NULL CHECK (views >= 0),
    watch_time_sec REAL NOT NULL CHECK (watch_time_sec >= 0.0),
    likes INTEGER NOT NULL CHECK (likes >= 0),
    favorites INTEGER NOT NULL CHECK (favorites >= 0),
    comments INTEGER NOT NULL CHECK (comments >= 0),
    shares INTEGER NOT NULL CHECK (shares >= 0),
    new_followers INTEGER NOT NULL CHECK (new_followers >= 0),
    unfollows INTEGER NOT NULL CHECK (unfollows >= 0),
    revenue_cents INTEGER NOT NULL DEFAULT 0 CHECK (revenue_cents >= 0),
    recommend_views INTEGER NOT NULL CHECK (recommend_views >= 0),
    search_views INTEGER NOT NULL CHECK (search_views >= 0),
    following_views INTEGER NOT NULL CHECK (following_views >= 0),
    external_views INTEGER NOT NULL CHECK (external_views >= 0),
    other_views INTEGER NOT NULL CHECK (other_views >= 0),
    PRIMARY KEY (video_id, metric_date),
    FOREIGN KEY (video_id) REFERENCES platform_videos(video_id) ON DELETE CASCADE,
    FOREIGN KEY (creator_id) REFERENCES creators(creator_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_vdaily_creator_date
    ON video_daily_metrics(creator_id, metric_date);

CREATE INDEX IF NOT EXISTS idx_vdaily_date
    ON video_daily_metrics(metric_date);

CREATE TABLE IF NOT EXISTS video_traffic_sources (
    video_id TEXT NOT NULL,
    window_type TEXT NOT NULL CHECK (window_type IN ('first_24h', 'total_90d')),
    source_channel TEXT NOT NULL CHECK (
        source_channel IN ('recommend', 'search', 'following', 'external', 'other')
    ),
    creator_id TEXT NOT NULL,
    impressions INTEGER NOT NULL CHECK (impressions >= 0),
    clicks INTEGER NOT NULL CHECK (clicks >= 0 AND clicks <= impressions),
    views INTEGER NOT NULL CHECK (views >= 0),
    watch_time_sec REAL NOT NULL CHECK (watch_time_sec >= 0.0),
    avg_watch_sec REAL NOT NULL CHECK (avg_watch_sec >= 0.0),
    completion_rate REAL NOT NULL CHECK (completion_rate >= 0.0 AND completion_rate <= 1.0),
    new_followers INTEGER NOT NULL DEFAULT 0 CHECK (new_followers >= 0),
    PRIMARY KEY (video_id, window_type, source_channel),
    FOREIGN KEY (video_id) REFERENCES platform_videos(video_id) ON DELETE CASCADE,
    FOREIGN KEY (creator_id) REFERENCES creators(creator_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_traffic_creator_window
    ON video_traffic_sources(creator_id, window_type);

CREATE TABLE IF NOT EXISTS video_retention_curves (
    video_id TEXT NOT NULL,
    checkpoint_type TEXT NOT NULL CHECK (checkpoint_type IN ('sec', 'pct')),
    checkpoint_value INTEGER NOT NULL CHECK (checkpoint_value >= 0),
    label TEXT NOT NULL,
    retention_rate REAL NOT NULL CHECK (retention_rate >= 0.0 AND retention_rate <= 1.0),
    PRIMARY KEY (video_id, checkpoint_type, checkpoint_value),
    FOREIGN KEY (video_id) REFERENCES platform_videos(video_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS video_audience_segments (
    video_id TEXT NOT NULL,
    segment_dim TEXT NOT NULL CHECK (
        segment_dim IN ('follower_status', 'recommend_follower_split', 'interest_match')
    ),
    segment_value TEXT NOT NULL,
    creator_id TEXT NOT NULL,
    impressions INTEGER NOT NULL CHECK (impressions >= 0),
    clicks INTEGER NOT NULL CHECK (clicks >= 0 AND clicks <= impressions),
    views INTEGER NOT NULL CHECK (views >= 0),
    watch_time_sec REAL NOT NULL CHECK (watch_time_sec >= 0.0),
    completion_rate REAL NOT NULL CHECK (completion_rate >= 0.0 AND completion_rate <= 1.0),
    likes INTEGER NOT NULL DEFAULT 0 CHECK (likes >= 0),
    favorites INTEGER NOT NULL DEFAULT 0 CHECK (favorites >= 0),
    PRIMARY KEY (video_id, segment_dim, segment_value),
    FOREIGN KEY (video_id) REFERENCES platform_videos(video_id) ON DELETE CASCADE,
    FOREIGN KEY (creator_id) REFERENCES creators(creator_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_audience_creator
    ON video_audience_segments(creator_id, segment_dim);

CREATE TABLE IF NOT EXISTS creator_daily_metrics (
    creator_id TEXT NOT NULL,
    metric_date TEXT NOT NULL,
    impressions INTEGER NOT NULL CHECK (impressions >= 0),
    clicks INTEGER NOT NULL CHECK (clicks >= 0 AND clicks <= impressions),
    views INTEGER NOT NULL CHECK (views >= 0),
    watch_time_sec REAL NOT NULL CHECK (watch_time_sec >= 0.0),
    likes INTEGER NOT NULL CHECK (likes >= 0),
    favorites INTEGER NOT NULL CHECK (favorites >= 0),
    comments INTEGER NOT NULL CHECK (comments >= 0),
    shares INTEGER NOT NULL CHECK (shares >= 0),
    new_followers INTEGER NOT NULL CHECK (new_followers >= 0),
    unfollows INTEGER NOT NULL CHECK (unfollows >= 0),
    net_follower_change INTEGER NOT NULL,
    total_followers_eod INTEGER NOT NULL CHECK (total_followers_eod >= 0),
    original_uploads INTEGER NOT NULL DEFAULT 0 CHECK (original_uploads >= 0),
    total_uploads INTEGER NOT NULL DEFAULT 0 CHECK (total_uploads >= 0),
    revenue_cents INTEGER NOT NULL DEFAULT 0 CHECK (revenue_cents >= 0),
    recommend_views INTEGER NOT NULL CHECK (recommend_views >= 0),
    search_views INTEGER NOT NULL CHECK (search_views >= 0),
    following_views INTEGER NOT NULL CHECK (following_views >= 0),
    external_views INTEGER NOT NULL CHECK (external_views >= 0),
    other_views INTEGER NOT NULL CHECK (other_views >= 0),
    PRIMARY KEY (creator_id, metric_date),
    FOREIGN KEY (creator_id) REFERENCES creators(creator_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_cdaily_date
    ON creator_daily_metrics(metric_date);

CREATE TABLE IF NOT EXISTS platform_eligibility_rules (
    rule_id TEXT PRIMARY KEY,
    program_name TEXT NOT NULL,
    version TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'current' CHECK (status IN ('current', 'superseded')),
    effective_from TEXT NOT NULL,
    effective_to TEXT,
    description TEXT NOT NULL DEFAULT '',
    criteria_json TEXT NOT NULL,
    policy_doc_ref TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS platform_scenarios (
    scenario_id TEXT PRIMARY KEY,
    scenario_type TEXT NOT NULL CHECK (
        scenario_type IN (
            'ctr_drop',
            'traffic_collapse',
            'retention_hook_drop',
            'retention_mid_drop',
            'follower_churn_spike',
            'eligibility_near_miss',
            'eligibility_violation_blocked',
            'eligibility_unverified',
            'viral_outlier',
            'search_evergreen',
            'schedule_drop_offpeak',
            'healthy_control'
        )
    ),
    creator_id TEXT NOT NULL,
    video_id TEXT,
    window_start TEXT NOT NULL,
    window_end TEXT NOT NULL,
    title TEXT NOT NULL,
    expected_primary_driver TEXT NOT NULL,
    is_flagship INTEGER NOT NULL DEFAULT 0 CHECK (is_flagship IN (0, 1)),
    ground_truth_json TEXT NOT NULL,
    sample_queries_json TEXT NOT NULL DEFAULT '[]',
    FOREIGN KEY (creator_id) REFERENCES creators(creator_id) ON DELETE CASCADE,
    FOREIGN KEY (video_id) REFERENCES platform_videos(video_id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_scenarios_type
    ON platform_scenarios(scenario_type, is_flagship DESC);
"""


PLATFORM_TABLES: tuple[str, ...] = (
    "platform_scenarios",
    "platform_eligibility_rules",
    "creator_daily_metrics",
    "video_audience_segments",
    "video_retention_curves",
    "video_traffic_sources",
    "video_daily_metrics",
    "video_snapshots_24h",
    "platform_videos",
    "creator_account_events",
    "creators",
    "platform_seed_meta",
)


def ensure_platform_schema(conn: sqlite3.Connection) -> None:
    """Create all CreatorOps platform tables and indexes idempotently."""
    conn.executescript(PLATFORM_SCHEMA_SQL)
    conn.commit()


def init_platform_db(db_path: Path) -> sqlite3.Connection:
    """Open SQLite connection and initialize platform tables idempotently."""
    from .schema import open_db

    conn = open_db(db_path)
    ensure_platform_schema(conn)
    return conn
