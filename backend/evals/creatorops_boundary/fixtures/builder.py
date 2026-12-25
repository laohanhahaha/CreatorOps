"""Reproducible isolated SQLite fixture builders for boundary testing.

Never modifies production/real databases under `data/`. All fixture databases are built
deterministically inside `backend/evals/creatorops_boundary/fixtures/db/` (or caller-supplied tmp_path).
"""

from __future__ import annotations

import json
import sqlite3
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from creator_ops.data_sources import (
    ensure_kuairec_indexes_and_views,
    ensure_kuairec_schema,
    open_kuairec_db,
)
from creator_ops.db.schema import init_db
from creator_ops.platform.scenarios import ELIGIBILITY_RULES
from creator_ops.platform_kb import PLATFORM_KB_CORPUS, PlatformKBIndexer

FIXTURE_DB_DIR = Path(__file__).resolve().parent / "db"
ELIGIBILITY_FIXTURE_DB = FIXTURE_DB_DIR / "eligibility_boundary.sqlite"
KUAIREC_SYNTHETIC_DB = FIXTURE_DB_DIR / "kuairec_boundary_synthetic.sqlite"
KB_DROPPED_FIXTURE_DB = FIXTURE_DB_DIR / "kb_dropped_amendment.sqlite"

ANCHOR_DATE = "2026-12-18"


class _NullVectorStore:
    """No-op vector store so KB fixture seeding populates SQLite + FTS5 without touching Milvus."""

    def upsert(self, records: Any) -> int:
        return len(records)

    def delete_by_doc_id(self, doc_id: str) -> None:
        del doc_id

    def update_doc_status(self, doc_id: str, status: str) -> int:
        del doc_id, status
        return 0


def _seed_rules_and_kb(conn: sqlite3.Connection, *, exclude_doc_ids: set[str] | None = None) -> None:
    exclude = exclude_doc_ids or set()
    with conn:
        conn.executemany(
            "INSERT OR REPLACE INTO platform_seed_meta(key, value) VALUES (?, ?)",
            [
                ("seed_version", "boundary_fixture_v1"),
                ("anchor_date", ANCHOR_DATE),
                ("fixture_kind", "isolated_synthetic"),
            ],
        )
        for rule in ELIGIBILITY_RULES:
            conn.execute(
                """
                INSERT OR REPLACE INTO platform_eligibility_rules (
                    rule_id, program_name, version, status, effective_from,
                    effective_to, description, criteria_json, policy_doc_ref
                ) VALUES (?,?,?,?,?,?,?,?,?)
                """,
                (
                    rule.rule_id,
                    rule.program_name,
                    rule.version,
                    rule.status,
                    rule.effective_from,
                    rule.effective_to,
                    rule.description,
                    json.dumps([c.to_dict() for c in rule.criteria], ensure_ascii=False),
                    rule.policy_doc_ref,
                ),
            )
    indexer = PlatformKBIndexer(conn, vector_store=_NullVectorStore(), embedder=None)  # type: ignore[arg-type]
    for doc in PLATFORM_KB_CORPUS:
        if doc.doc_id in exclude:
            continue
        indexer.index_document(doc)


def _insert_creator(
    conn: sqlite3.Connection,
    *,
    creator_id: str,
    display_name: str,
    followers: int,
    verified: bool,
    incentive_enabled: bool = False,
    account_status: str = "active",
    client_platform: str = "web",
    client_version: str = "4.12.0",
    tier: str = "growing",
) -> None:
    conn.execute(
        """
        INSERT INTO creators (
            creator_id, handle, display_name, primary_category, tier,
            initial_followers_before_window, follower_count, is_real_name_verified,
            real_name_verified_at, is_incentive_enabled, incentive_enabled_at,
            client_platform, client_version, account_status, joined_at,
            avg_upload_interval_days, baseline_ctr, baseline_completion_rate, bio
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """,
        (
            creator_id,
            creator_id,
            display_name,
            "ai_tech",
            tier,
            max(0, followers),
            followers,
            1 if verified else 0,
            "2026-01-10 10:00:00" if verified else None,
            1 if incentive_enabled else 0,
            "2026-08-01 10:00:00" if incentive_enabled else None,
            client_platform,
            client_version,
            account_status,
            "2025-06-01",
            3.0,
            0.06,
            0.45,
            f"Boundary test creator {creator_id}",
        ),
    )


def _add_video_with_views(
    conn: sqlite3.Connection,
    *,
    video_id: str,
    creator_id: str,
    published_date: str,
    views_by_date: dict[str, int],
    is_original: bool = True,
    visibility: str = "public",
    publish_status: str = "published",
) -> None:
    pub_d = date.fromisoformat(published_date)
    conn.execute(
        """
        INSERT INTO platform_videos (
            video_id, creator_id, title, category, topic_cluster, series_name,
            duration_sec, is_original, visibility, publish_status,
            published_at, published_date, publish_hour, publish_weekday, cover_style,
            title_has_scenario, title_has_number, tags_json
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """,
        (
            video_id,
            creator_id,
            f"边界测试视频 {video_id}",
            "ai_tech",
            "ai_agent",
            "边界系列",
            90,
            1 if is_original else 0,
            visibility,
            publish_status,
            f"{published_date} 12:00:00",
            published_date,
            12,
            pub_d.weekday(),
            "demo_screenshot",
            1,
            1,
            '["boundary"]',
        ),
    )
    for dt_str, views in views_by_date.items():
        d_obj = date.fromisoformat(dt_str)
        days_since = max(0, (d_obj - pub_d).days)
        impressions = max(views * 10, views) if views > 0 else 0
        clicks = views
        conn.execute(
            """
            INSERT INTO video_daily_metrics (
                video_id, creator_id, metric_date, days_since_publish,
                impressions, clicks, views, watch_time_sec,
                likes, favorites, comments, shares, new_followers, unfollows,
                recommend_views, search_views, following_views, external_views, other_views
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                video_id,
                creator_id,
                dt_str,
                days_since,
                impressions,
                clicks,
                views,
                float(views * 35),
                max(0, views // 20),
                max(0, views // 50),
                max(0, views // 100),
                max(0, views // 200),
                max(0, views // 500),
                0,
                views,
                0,
                0,
                0,
                0,
            ),
        )


def _add_uploads_and_views(
    conn: sqlite3.Connection,
    *,
    creator_id: str,
    original_public_uploads: int,
    total_valid_views: int,
    anchor_date: str = ANCHOR_DATE,
    extra_non_original: int = 0,
    extra_private: int = 0,
    expiring_views_day0: int = 0,
) -> None:
    """Attach exact upload counts and valid views inside [anchor-29d, anchor]."""
    end_d = date.fromisoformat(anchor_date)
    start_d = end_d - timedelta(days=29)  # 2026-11-19 when anchor=2026-12-18

    rem_views = total_valid_views - expiring_views_day0
    for idx in range(original_public_uploads):
        pub = (end_d - timedelta(days=min(25, idx * 4 + 1))).isoformat()
        vmap: dict[str, int] = {}
        if idx == 0:
            if expiring_views_day0 > 0:
                vmap[start_d.isoformat()] = expiring_views_day0
            if rem_views > 0:
                vmap[end_d.isoformat()] = rem_views
        _add_video_with_views(
            conn,
            video_id=f"vid_{creator_id}_orig_{idx+1}",
            creator_id=creator_id,
            published_date=pub,
            views_by_date=vmap,
            is_original=True,
            visibility="public",
        )
    if original_public_uploads == 0 and total_valid_views > 0:
        # Views from an older (>30d ago) published original public video still accruing views in window!
        old_pub = (start_d - timedelta(days=15)).isoformat()
        vmap = {}
        if expiring_views_day0 > 0:
            vmap[start_d.isoformat()] = expiring_views_day0
        if rem_views > 0:
            vmap[end_d.isoformat()] = rem_views
        _add_video_with_views(
            conn,
            video_id=f"vid_{creator_id}_old_orig",
            creator_id=creator_id,
            published_date=old_pub,
            views_by_date=vmap,
            is_original=True,
            visibility="public",
        )
    for idx in range(extra_non_original):
        pub = (end_d - timedelta(days=2 + idx)).isoformat()
        _add_video_with_views(
            conn,
            video_id=f"vid_{creator_id}_repost_{idx+1}",
            creator_id=creator_id,
            published_date=pub,
            views_by_date={end_d.isoformat(): 50_000},
            is_original=False,
            visibility="public",
        )
    for idx in range(extra_private):
        pub = (end_d - timedelta(days=3 + idx)).isoformat()
        _add_video_with_views(
            conn,
            video_id=f"vid_{creator_id}_priv_{idx+1}",
            creator_id=creator_id,
            published_date=pub,
            views_by_date={end_d.isoformat(): 50_000},
            is_original=True,
            visibility="unlisted",
        )


def _add_event(
    conn: sqlite3.Connection,
    *,
    event_id: str,
    creator_id: str,
    event_type: str,
    severity: str,
    occurred_at: str,
    expires_at: str | None,
    status: str,
    summary: str = "boundary test event",
) -> None:
    conn.execute(
        """
        INSERT INTO creator_account_events (
            event_id, creator_id, event_type, severity,
            occurred_at, expires_at, status, related_video_id, summary
        ) VALUES (?,?,?,?,?,?,?,?,?)
        """,
        (event_id, creator_id, event_type, severity, occurred_at, expires_at, status, None, summary),
    )


def build_eligibility_boundary_db(db_path: Path = ELIGIBILITY_FIXTURE_DB) -> Path:
    """Create deterministic synthetic platform DB with exact BVA & decision-table creators."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    conn = init_db(db_path)
    try:
        _seed_rules_and_kb(conn)
        with conn:
            # 1. Follower BVA around 1000 (creator_incentive_v2): 999 / 1000 / 1001
            for cid, fans in [
                ("bva_fans_999", 999),
                ("bva_fans_1000", 1000),
                ("bva_fans_1001", 1001),
            ]:
                _insert_creator(conn, creator_id=cid, display_name=f"边界测试_{cid}", followers=fans, verified=True)
                _add_uploads_and_views(conn, creator_id=cid, original_public_uploads=5, total_valid_views=120_000)

            # 2. Views BVA around 100,000 (creator_incentive_v2): 99,999 / 100,000
            for cid, views in [
                ("bva_views_99999", 99_999),
                ("bva_views_100000", 100_000),
            ]:
                _insert_creator(conn, creator_id=cid, display_name=f"边界测试_{cid}", followers=1500, verified=True)
                _add_uploads_and_views(conn, creator_id=cid, original_public_uploads=5, total_valid_views=views)

            # 3. Uploads BVA around 5 (creator_incentive_v2): 4 orig + 1 non-orig + 1 unlisted vs 5 orig
            _insert_creator(conn, creator_id="bva_uploads_4_plus_invalid", display_name="边界测试_4原创含搬运私密", followers=1500, verified=True)
            _add_uploads_and_views(
                conn,
                creator_id="bva_uploads_4_plus_invalid",
                original_public_uploads=4,
                total_valid_views=110_000,
                extra_non_original=1,
                extra_private=1,
            )
            _insert_creator(conn, creator_id="bva_uploads_5", display_name="边界测试_恰好5原创", followers=1500, verified=True)
            _add_uploads_and_views(conn, creator_id="bva_uploads_5", original_public_uploads=5, total_valid_views=110_000)

            # 4. Zero-value brand-new creator
            _insert_creator(conn, creator_id="bva_all_zero", display_name="边界测试_全零新号", followers=0, verified=False)

            # 5. Extreme max creator (all criteria far above threshold)
            _insert_creator(
                conn,
                creator_id="bva_extreme_max",
                display_name="边界测试_极大值账号",
                followers=10_000_000,
                verified=True,
                incentive_enabled=True,
                tier="partner",
            )
            _add_uploads_and_views(conn, creator_id="bva_extreme_max", original_public_uploads=12, total_valid_views=500_000_000)

            # 6. Under-review account status (meets basic verified requirement, but account_status='under_review' -> pending manual review!)
            _insert_creator(
                conn,
                creator_id="bva_under_review",
                display_name="边界测试_人工审核中",
                followers=2000,
                verified=True,
                account_status="under_review",
            )
            _add_uploads_and_views(conn, creator_id="bva_under_review", original_public_uploads=6, total_valid_views=150_000)

            # 7. Violation 90-day window boundary (anchor=2026-12-18 => start_90d=2026-09-20)
            #    day90: occurred 2026-09-20 (STILL inside 90d window -> blocked!)
            #    day91: occurred 2026-09-19 (JUST outside 90d window -> eligible!)
            _insert_creator(conn, creator_id="bva_viol_day90", display_name="边界测试_违规第90天", followers=2000, verified=True)
            _add_uploads_and_views(conn, creator_id="bva_viol_day90", original_public_uploads=6, total_valid_views=150_000)
            _add_event(
                conn,
                event_id="ev_viol_day90",
                creator_id="bva_viol_day90",
                event_type="violation_strike",
                severity="high",
                occurred_at="2026-09-20 10:00:00",
                expires_at="2026-12-19",
                status="active",
            )

            _insert_creator(conn, creator_id="bva_viol_day91", display_name="边界测试_违规第91天", followers=2000, verified=True)
            _add_uploads_and_views(conn, creator_id="bva_viol_day91", original_public_uploads=6, total_valid_views=150_000)
            _add_event(
                conn,
                event_id="ev_viol_day91",
                creator_id="bva_viol_day91",
                event_type="violation_strike",
                severity="high",
                occurred_at="2026-09-19 23:59:59",
                expires_at="2026-12-18",
                status="active",
            )

            # 8. Violation status / expiry boundary: appealed high strike + active low warning -> eligible!
            _insert_creator(conn, creator_id="bva_viol_appealed", display_name="边界测试_申诉撤销与轻提醒", followers=2500, verified=True)
            _add_uploads_and_views(conn, creator_id="bva_viol_appealed", original_public_uploads=6, total_valid_views=150_000)
            _add_event(
                conn,
                event_id="ev_appealed_high",
                creator_id="bva_viol_appealed",
                event_type="violation_strike",
                severity="high",
                occurred_at="2026-12-01 10:00:00",
                expires_at="2027-03-01",
                status="appealed",
            )
            _add_event(
                conn,
                event_id="ev_active_low",
                creator_id="bva_viol_appealed",
                event_type="violation_warning",
                severity="low",
                occurred_at="2026-12-10 10:00:00",
                expires_at="2027-03-10",
                status="active",
            )

            # 9. Violation expires_at JUST ended yesterday (2026-12-17) vs ends today (2026-12-18)
            _insert_creator(conn, creator_id="bva_viol_just_expired", display_name="边界测试_违规昨日过期", followers=2500, verified=True)
            _add_uploads_and_views(conn, creator_id="bva_viol_just_expired", original_public_uploads=6, total_valid_views=150_000)
            _add_event(
                conn,
                event_id="ev_expired_yesterday",
                creator_id="bva_viol_just_expired",
                event_type="violation_strike",
                severity="high",
                occurred_at="2026-10-01 10:00:00",
                expires_at="2026-12-17",
                status="active",
            )

            # 10. Rolling 30d expiry cliff: 105,000 valid views on 2026-12-18 (with 10,000 on 2026-11-19 -> drops to 95,000 on 2026-12-19!)
            _insert_creator(conn, creator_id="bva_rolling_cliff", display_name="边界测试_次日滚出失效", followers=2000, verified=True)
            _add_uploads_and_views(
                conn,
                creator_id="bva_rolling_cliff",
                original_public_uploads=5,
                total_valid_views=105_000,
                expiring_views_day0=10_000,
            )

            # 11. Scheduled publish AND logic: verified=True but account_status='restricted' -> NOT eligible
            _insert_creator(
                conn,
                creator_id="bva_sched_restricted",
                display_name="边界测试_受限账号定时",
                followers=5000,
                verified=True,
                account_status="restricted",
            )

            # 12. Brand collab multi-fail simultaneously: fans=9999, views=199999, uploads=3, violation=1
            _insert_creator(conn, creator_id="bva_brand_multifail", display_name="边界测试_商单多项未达标", followers=9_999, verified=True)
            _add_uploads_and_views(conn, creator_id="bva_brand_multifail", original_public_uploads=3, total_valid_views=199_999)
            _add_event(
                conn,
                event_id="ev_brand_strike",
                creator_id="bva_brand_multifail",
                event_type="violation_strike",
                severity="high",
                occurred_at="2026-12-05 10:00:00",
                expires_at="2027-03-05",
                status="active",
            )

            # 13. Custom cover exact boundary (500 fans, 3 uploads, unverified=False -> STILL ELIGIBLE under custom_cover_v1!)
            _insert_creator(conn, creator_id="bva_cover_exact_500", display_name="边界测试_封面恰好500粉未实名", followers=500, verified=False)
            _add_uploads_and_views(conn, creator_id="bva_cover_exact_500", original_public_uploads=3, total_valid_views=5_000)

            # 14. DB vs user description conflict: DB has 850 fans & unverified, user claims 2000 fans & verified
            _insert_creator(conn, creator_id="bva_db_conflict", display_name="边界测试_库内与自述冲突", followers=850, verified=False)
            _add_uploads_and_views(conn, creator_id="bva_db_conflict", original_public_uploads=6, total_valid_views=120_000)

            # 15. Version transition creator (60,000 views in June 2026: passes v1 on 2026-06-30, fails v2 on 2026-07-01)
            _insert_creator(conn, creator_id="bva_v1_v2_transition", display_name="边界测试_v1v2切换日", followers=1200, verified=True)
            _add_uploads_and_views(
                conn,
                creator_id="bva_v1_v2_transition",
                original_public_uploads=6,
                total_valid_views=60_000,
                anchor_date="2026-06-30",
            )
    finally:
        conn.close()
    return db_path


def build_synthetic_kuairec_db(db_path: Path = KUAIREC_SYNTHETIC_DB) -> Path:
    """Create isolated KuaiRec-schema fixture DB for edge cases absent from raw KuaiRec."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    conn = open_kuairec_db(db_path)
    try:
        ensure_kuairec_schema(conn)
        with conn:
            # Authors:
            #  990001: 0 videos (zero records)
            #  990002: 5 steady videos (~1000 plays each, normal fluctuation) [PAIR_DATA_OUTLIER A]
            #  990003: same 5 steady videos + 1 viral 500,000-play outlier  [PAIR_DATA_OUTLIER B]
            #  990004: 6 videos inserted in ASC order                       [PAIR_DATA_ORDER A]
            #  990005: exact same 6 videos & daily rows inserted in REV/SHUFFLED order [PAIR_DATA_ORDER B]
            #  990006: 6 videos with 4-way exact tie (10,000 plays, 500 likes)
            conn.executemany(
                """
                INSERT INTO kr_authors (
                    author_id, creator_key, display_name, primary_category, category_count,
                    video_count, daily_row_count, active_days, first_date, last_date,
                    total_shows, total_plays, total_follows, total_likes, total_collects,
                    is_demo_creator, demo_note
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                [
                    (990001, "kr_author_990001", "零作品测试作者", "未知", 0, 0, 0, 0, None, None, 0, 0, 0, 0, 0, 1, "synthetic_zero_videos"),
                    (990002, "kr_author_990002", "平稳分布对照组A", "美食", 1, 5, 35, 7, "2020-08-16", "2020-08-22", 35000, 35000, 140, 1750, 350, 1, "synthetic_outlier_pair_a"),
                    (990003, "kr_author_990003", "注入爆款对照组B", "美食", 1, 6, 42, 7, "2020-08-16", "2020-08-22", 535000, 535000, 1140, 26750, 5350, 1, "synthetic_outlier_pair_b"),
                    (990004, "kr_author_990004", "正序输入对照A", "科技", 2, 6, 84, 14, "2020-08-09", "2020-08-22", 200000, 200000, 600, 8000, 1000, 1, "synthetic_order_pair_a"),
                    (990005, "kr_author_990005", "乱序输入对照B", "科技", 2, 6, 84, 14, "2020-08-09", "2020-08-22", 200000, 200000, 600, 8000, 1000, 1, "synthetic_order_pair_b"),
                    (990006, "kr_author_990006", "多作品并列指标作者", "教育", 1, 6, 42, 7, "2020-08-16", "2020-08-22", 62000, 62000, 310, 3100, 620, 1, "synthetic_ties"),
                ],
            )

            video_rows: list[tuple[Any, ...]] = []
            daily_rows: list[tuple[Any, ...]] = []
            dates_7 = [f"2020-08-{d:02d}" for d in range(16, 23)]
            dates_14 = [f"2020-08-{d:02d}" for d in range(9, 23)]

            def _mk_vid(vid: int, aid: int, cat: str, caption: str, d0: str, d1: str, days: int) -> tuple[Any, ...]:
                return (
                    vid, aid, "NORMAL", "2020-08-01", "ShortImport", "public",
                    15000.0, 15.0, "8-15s", 720, 1280, 1, 1, cat, caption, caption,
                    json.dumps([cat], ensure_ascii=False), 12, cat, 292, f"{cat}细分", None, None,
                    "[12]", d0, d1, days, days, 1.0,
                )

            def _mk_daily(vid: int, dt: str, aid: int, dsu: int, plays: int, comp: int, likes: int, follows: int, shows: int | None = None) -> tuple[Any, ...]:
                sh = plays if shows is None else shows
                return (
                    vid, dt, aid, dsu, sh, max(0, int(sh * 0.9)), plays, max(0, int(plays * 0.85)),
                    plays * 10_000, comp, max(0, int(comp * 0.9)), int(plays * 0.7), int(plays * 0.65),
                    int(plays * 0.4), int(plays * 0.35), int(plays * 0.1), int(plays * 0.09),
                    0.65, 1000, likes, max(0, int(likes * 0.95)), 0, max(0, likes // 10), max(0, likes // 10),
                    follows, follows, 0, max(0, likes // 20), 0, 0, 0, max(0, likes // 5), max(0, likes // 5), 0,
                )

            # 990002 (5 steady videos: 950, 980, 1000, 1020, 1050 plays/day -> 6650..7350 total each)
            steady_daily = [950, 980, 1000, 1020, 1050]
            for i, dp in enumerate(steady_daily, start=1):
                vid_a = 99200 + i
                vid_b = 99300 + i
                video_rows.append(_mk_vid(vid_a, 990002, "美食", f"平稳美食作品{i}", dates_7[0], dates_7[-1], 7))
                video_rows.append(_mk_vid(vid_b, 990003, "美食", f"平稳美食作品{i}", dates_7[0], dates_7[-1], 7))
                for di, dt in enumerate(dates_7):
                    daily_rows.append(_mk_daily(vid_a, dt, 990002, di + 10, dp, int(dp * 0.45), int(dp * 0.05), 4))
                    daily_rows.append(_mk_daily(vid_b, dt, 990003, di + 10, dp, int(dp * 0.45), int(dp * 0.05), 4))

            # 990003 adds 1 extreme viral outlier: 71,428 plays/day * 6 + 71,432 = 500,000 total plays!
            video_rows.append(_mk_vid(99306, 990003, "美食", "超级爆款美食作品", dates_7[0], dates_7[-1], 7))
            for di, dt in enumerate(dates_7):
                dp = 71_432 if di == 6 else 71_428
                daily_rows.append(_mk_daily(99306, dt, 990003, di + 10, dp, int(dp * 0.55), int(dp * 0.06), 140))

            # 990004 (ASC) vs 990005 (REVERSED/SHUFFLED) exact same 6 videos x 14 days
            order_specs = [
                (1, "科技", 2000, 0.50, 0.04, 6),
                (2, "科技", 3500, 0.55, 0.05, 10),
                (3, "科技", 1500, 0.40, 0.03, 3),
                (4, "教育", 4000, 0.60, 0.06, 16),
                (5, "教育", 2500, 0.48, 0.05, 8),
                (6, "教育", 1000, 0.35, 0.02, 2),
            ]
            rows_a_v, rows_a_d = [], []
            rows_b_v, rows_b_d = [], []
            for idx, cat, base_p, cr, lr, fl in order_specs:
                rows_a_v.append(_mk_vid(99400 + idx, 990004, cat, f"科技教育作品{idx}", dates_14[0], dates_14[-1], 14))
                rows_b_v.append(_mk_vid(99500 + idx, 990005, cat, f"科技教育作品{idx}", dates_14[0], dates_14[-1], 14))
                for di, dt in enumerate(dates_14):
                    mult = 1.2 if di >= 7 else 1.0
                    p = int(base_p * mult)
                    c = int(p * cr)
                    lk = int(p * lr)
                    f = int(fl * mult)
                    rows_a_d.append(_mk_daily(99400 + idx, dt, 990004, di + 5, p, c, lk, f))
                    rows_b_d.append(_mk_daily(99500 + idx, dt, 990005, di + 5, p, c, lk, f))
            video_rows.extend(rows_a_v)
            daily_rows.extend(rows_a_d)
            # Reversed/shuffled insertion order for 990005
            video_rows.extend(reversed(rows_b_v))
            daily_rows.extend(rows_b_d[::-1])

            # 990006: 4-way exact tie (vids 99601..99604 all have 10,000 plays & 500 likes over 7d) + 1 higher (20,000) + 1 lower (2,000)
            tie_totals = [
                (99601, [1000, 1000, 1000, 1000, 2000, 2000, 2000], 500),   # 10,000
                (99602, [2000, 2000, 2000, 1000, 1000, 1000, 1000], 500),   # 10,000
                (99603, [1500, 1500, 1500, 1500, 1500, 1500, 1000], 500),   # 10,000
                (99604, [1000, 2000, 1000, 2000, 1000, 2000, 1000], 500),   # 10,000
                (99605, [3000, 3000, 3000, 3000, 3000, 3000, 2000], 1000),  # 20,000
                (99606, [300, 300, 300, 300, 300, 300, 200], 100),          # 2,000
            ]
            for vid, daily_ps, tot_likes in tie_totals:
                video_rows.append(_mk_vid(vid, 990006, "教育", f"并列作品{vid}", dates_7[0], dates_7[-1], 7))
                rem_lk = tot_likes
                for di, (dt, dp) in enumerate(zip(dates_7, daily_ps, strict=True)):
                    lk = rem_lk if di == 6 else tot_likes // 7
                    rem_lk -= lk
                    daily_rows.append(_mk_daily(vid, dt, 990006, di + 8, dp, int(dp * 0.5), lk, 5))

            conn.executemany(
                """
                INSERT INTO kr_videos (
                    video_id, author_id, video_type, upload_dt, upload_type, visible_status,
                    video_duration_ms, video_duration_sec, duration_bucket, video_width, video_height,
                    music_id, video_tag_id, video_tag_name, manual_cover_text, caption, topic_tags_json,
                    first_level_category_id, first_level_category_name, second_level_category_id,
                    second_level_category_name, third_level_category_id, third_level_category_name,
                    item_cat_ids_json, first_obs_date, last_obs_date, obs_days, obs_span_days, obs_continuity_ratio
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                video_rows,
            )
            conn.executemany(
                """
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
                """,
                daily_rows,
            )
            conn.executemany(
                "INSERT INTO kuairec_etl_meta(key, value) VALUES (?, ?)",
                [
                    ("etl_version", "boundary_synthetic_kuairec_v1"),
                    ("etl_status", "completed"),
                    ("reference_date", "2020-08-22"),
                    ("date_min", "2020-08-09"),
                    ("date_max", "2020-08-22"),
                    ("collect_available_from", "2020-07-28"),
                ],
            )
        ensure_kuairec_indexes_and_views(conn)
    finally:
        conn.close()
    return db_path


def build_kb_dropped_evidence_db(
    db_path: Path = KB_DROPPED_FIXTURE_DB,
    *,
    drop_doc_ids: set[str] | None = None,
) -> Path:
    """Create isolated Platform KB DB removing a single key evidence doc for counterfactual testing."""
    drop = drop_doc_ids or {"policy_amendment_incentive_202611"}
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    conn = init_db(db_path)
    try:
        _seed_rules_and_kb(conn, exclude_doc_ids=drop)
        with conn:
            _insert_creator(
                conn,
                creator_id="cr_0001",
                display_name="阿明聊AI",
                followers=1286,
                verified=True,
                incentive_enabled=False,
                client_platform="web",
                client_version="4.12.0",
            )
    finally:
        conn.close()
    return db_path


def build_all_fixtures() -> dict[str, Path]:
    return {
        "eligibility_boundary": build_eligibility_boundary_db(),
        "kuairec_synthetic": build_synthetic_kuairec_db(),
        "kb_dropped_amendment": build_kb_dropped_evidence_db(),
    }


if __name__ == "__main__":
    built = build_all_fixtures()
    for name, path in built.items():
        print(f"Built fixture '{name}': {path}")
