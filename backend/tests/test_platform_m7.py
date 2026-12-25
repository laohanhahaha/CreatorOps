"""Comprehensive M7 tests for CreatorOps simulated video platform schema, seed, and repository."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from creator_ops.api.main import create_app
from creator_ops.config import Settings
from creator_ops.db import PLATFORM_TABLES, init_db
from creator_ops.platform import (
    DEFAULT_ANCHOR_DATE,
    PlatformRepository,
    TenantAccessError,
    seed_platform_data,
    verify_reconciliation,
)


def test_platform_full_scale_seed_reconciliation_and_determinism(tmp_path: Path) -> None:
    db1 = tmp_path / "p1.sqlite"
    db2 = tmp_path / "p2.sqlite"
    c1 = init_db(db1)
    c2 = init_db(db2)
    try:
        tables = {
            r["name"]
            for r in c1.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        assert set(PLATFORM_TABLES).issubset(tables)

        r1 = seed_platform_data(c1, reset=True)
        assert r1.seeded is True
        assert r1.skipped_existing is False
        assert r1.creators == 100
        assert r1.videos == 3000
        assert r1.creator_daily_rows == 9000
        assert r1.traffic_source_rows == 30000
        assert r1.rule_rows == 5
        assert r1.scenario_rows >= 45

        # Legacy tutorial KB tables remain untouched
        assert c1.execute("SELECT COUNT(*) FROM videos").fetchone()[0] == 0

        # Idempotent skip on second call without reset
        r1_again = seed_platform_data(c1, reset=False)
        assert r1_again.seeded is False
        assert r1_again.skipped_existing is True
        assert r1_again.videos == 3000

        # Every mathematical reconciliation invariant passes with zero mismatches
        report = verify_reconciliation(c1)
        assert report.ok is True, f"Reconciliation failed: {report.details}"

        # Determinism check across two fresh DBs with identical seed
        r2 = seed_platform_data(c2, reset=True)
        assert r2.video_daily_rows == r1.video_daily_rows
        assert r2.retention_rows == r1.retention_rows
        assert r2.audience_segment_rows == r1.audience_segment_rows

        sum1 = c1.execute(
            "SELECT SUM(views), SUM(impressions), SUM(likes), SUM(new_followers) FROM creator_daily_metrics"
        ).fetchone()
        sum2 = c2.execute(
            "SELECT SUM(views), SUM(impressions), SUM(likes), SUM(new_followers) FROM creator_daily_metrics"
        ).fetchone()
        assert tuple(sum1) == tuple(sum2)
    finally:
        c1.close()
        c2.close()


def test_flagship_scenarios_match_business_specifications(tmp_path: Path) -> None:
    conn = init_db(tmp_path / "scenarios.sqlite")
    try:
        seed_platform_data(conn, reset=True)
        repo = PlatformRepository(conn)

        # 1. cr_0001 eligibility near-miss (exact figures from spec)
        p1 = repo.get_creator_profile("cr_0001")
        assert p1 is not None
        assert p1["follower_count"] == 1286
        assert p1["is_real_name_verified"] is True
        assert p1["is_incentive_enabled"] is False
        roll1 = p1["rolling_30d"]
        assert roll1["window_end"] == DEFAULT_ANCHOR_DATE.isoformat()
        assert roll1["rolling_valid_views"] == 76432
        assert 100000 - roll1["rolling_valid_views"] == 23568
        assert roll1["original_uploads"] == 8
        assert roll1["active_high_violations_90d"] == 0
        assert roll1["expiring_views_next_3d"] > 4000

        # 2. cr_0001 flagship CTR-drop video vs prior 10 peers
        ctr_scns = repo.list_scenarios(scenario_type="ctr_drop", flagship_only=True)
        assert len(ctr_scns) == 1
        ctr_vid = ctr_scns[0]["video_id"]
        assert ctr_vid is not None
        detail = repo.get_video_detail(ctr_vid, creator_id="cr_0001", baseline_limit=10)
        assert detail is not None
        snap = detail["snapshot_24h"]
        base = detail["baseline_similar_videos"]["means"]
        assert detail["baseline_similar_videos"]["sample_size"] == 10
        assert snap["impressions"] == 52000
        assert snap["clicks"] == 1456
        assert snap["views"] == 1456
        assert abs(snap["ctr"] - 0.028) < 1e-4
        assert abs(snap["completion_rate"] - 0.43) < 1e-3
        assert abs(snap["like_rate"] - 0.062) < 0.002
        assert abs(snap["favorite_rate"] - 0.048) < 0.002
        assert abs(base["impressions"] - 58000) <= 50
        assert abs(base["ctr"] - 0.065) < 0.001
        assert abs(base["views"] - 3770) <= 20
        assert abs(base["completion_rate"] - 0.45) < 0.005

        rec_split = {
            row["segment_value"]: row
            for row in detail["audience_segments"]
            if row["segment_dim"] == "recommend_follower_split"
        }
        assert rec_split["new_viewer"]["ctr"] < rec_split["returning_follower"]["ctr"] * 0.5

        # 3. cr_0002 traffic collapse
        tc = repo.list_scenarios(scenario_type="traffic_collapse", flagship_only=True)[0]
        tc_d = repo.get_video_detail(tc["video_id"], creator_id="cr_0002")
        assert tc_d is not None
        assert tc_d["snapshot_24h"]["impressions"] < tc_d["baseline_similar_videos"]["means"]["impressions"] * 0.45
        assert abs(tc_d["snapshot_24h"]["ctr"] - tc_d["baseline_similar_videos"]["means"]["ctr"]) < 0.015

        # 4. cr_0003 early 5s hook retention drop
        rh = repo.list_scenarios(scenario_type="retention_hook_drop", flagship_only=True)[0]
        rh_d = repo.get_video_detail(rh["video_id"], creator_id="cr_0003")
        assert rh_d is not None
        assert rh_d["snapshot_24h"]["retention_5s"] < 0.42
        assert rh_d["snapshot_24h"]["retention_5s"] < rh_d["baseline_similar_videos"]["means"]["retention_5s"] - 0.20

        # 5. cr_0004 mid-video retention cliff (30% -> 50%)
        rm = repo.list_scenarios(scenario_type="retention_mid_drop", flagship_only=True)[0]
        rm_d = repo.get_video_detail(rm["video_id"], creator_id="cr_0004")
        assert rm_d is not None
        pct_map = {
            p["checkpoint_value"]: p["retention_rate"]
            for p in rm_d["retention_curve"]
            if p["checkpoint_type"] == "pct"
        }
        assert pct_map[30] - pct_map[50] >= 0.22

        # 6. cr_0005 follower churn spike
        series5 = repo.get_creator_daily_series("cr_0005", days=40)
        assert sum(r["net_follower_change"] for r in series5[-10:]) < 0
        assert sum(r["net_follower_change"] for r in series5[:-10]) > 0

        # 7. cr_0006 violation-blocked eligibility
        p6 = repo.get_creator_profile("cr_0006")
        assert p6 is not None
        assert p6["follower_count"] >= 1000
        assert p6["rolling_30d"]["rolling_valid_views"] >= 100000
        assert p6["rolling_30d"]["original_uploads"] >= 5
        assert p6["is_real_name_verified"] is True
        assert p6["rolling_30d"]["active_high_violations_90d"] == 1

        # 8. cr_0007 unverified account
        p7 = repo.get_creator_profile("cr_0007")
        assert p7 is not None
        assert p7["follower_count"] >= 1000
        assert p7["rolling_30d"]["rolling_valid_views"] >= 100000
        assert p7["is_real_name_verified"] is False
        assert p7["client_platform"] == "android"
        assert p7["client_version"] == "4.10.2"

        # 9. cr_0008 viral outlier
        vo = repo.list_scenarios(scenario_type="viral_outlier", flagship_only=True)[0]
        vo_d = repo.get_video_detail(vo["video_id"], creator_id="cr_0008")
        assert vo_d is not None
        assert vo_d["snapshot_24h"]["views"] > vo_d["baseline_similar_videos"]["means"]["views"] * 5.0

        # 10. cr_0009 search evergreen
        se = repo.list_scenarios(scenario_type="search_evergreen", flagship_only=True)[0]
        se_t90 = repo.get_video_traffic_sources(se["video_id"], window_type="total_90d", creator_id="cr_0009")
        search_row = next(r for r in se_t90 if r["source_channel"] == "search")
        assert search_row["view_share"] >= 0.55

        # 11. cr_0010 off-peak publish drop
        op = repo.list_scenarios(scenario_type="schedule_drop_offpeak", flagship_only=True)[0]
        op_d = repo.get_video_detail(op["video_id"], creator_id="cr_0010")
        assert op_d is not None
        assert op_d["video"]["publish_hour"] == 3
        assert op_d["snapshot_24h"]["impressions"] < op_d["baseline_similar_videos"]["means"]["impressions"] * 0.55

        # Strict tenant isolation
        with pytest.raises(TenantAccessError):
            repo.get_video_detail(ctr_vid, creator_id="cr_0002")

        # Rules versioning (v1 superseded, v2 current)
        current_rules = {r["rule_id"] for r in repo.list_eligibility_rules(status="current")}
        all_rules = {r["rule_id"] for r in repo.list_eligibility_rules(status=None)}
        assert "creator_incentive_v2" in current_rules
        assert "creator_incentive_v1" not in current_rules
        assert "creator_incentive_v1" in all_rules
    finally:
        conn.close()


def test_platform_api_endpoints_and_tenant_guard(tmp_path: Path) -> None:
    settings = Settings(
        sqlite_path=tmp_path / "api_m7.sqlite",
        milvus_uri="http://127.0.0.1:19599",
    )
    app = create_app(settings, enable_dynamic_batching=False)
    with TestClient(app) as client:
        seed_resp = client.post(
            "/api/platform/seed",
            json={"reset": True, "creators": 20, "videos": 240, "days": 90},
        )
        assert seed_resp.status_code == 200
        assert seed_resp.json()["creators"] == 20
        assert seed_resp.json()["videos"] == 240

        summary = client.get("/api/platform/summary?include_reconciliation=true")
        assert summary.status_code == 200
        s_json = summary.json()
        assert s_json["seeded"] is True
        assert s_json["reconciliation"]["ok"] is True

        creators = client.get("/api/platform/creators?category=ai_tech")
        assert creators.status_code == 200
        assert any(c["creator_id"] == "cr_0001" for c in creators.json())

        c1 = client.get("/api/platform/creators/cr_0001")
        assert c1.status_code == 200
        assert c1.json()["follower_count"] == 1286

        vids = client.get("/api/platform/creators/cr_0001/videos?limit=5")
        assert vids.status_code == 200
        assert len(vids.json()) == 5
        vid = vids.json()[0]["video_id"]

        ok_v = client.get(f"/api/platform/videos/{vid}?creator_id=cr_0001")
        assert ok_v.status_code == 200
        assert ok_v.json()["video"]["video_id"] == vid

        forbidden_v = client.get(f"/api/platform/videos/{vid}?creator_id=cr_0002")
        assert forbidden_v.status_code == 403

        missing_c = client.get("/api/platform/creators/cr_9999")
        assert missing_c.status_code == 404

        rules = client.get("/api/platform/rules?status=all")
        assert rules.status_code == 200
        assert len(rules.json()) == 5

        scns = client.get("/api/platform/scenarios?flagship_only=true")
        assert scns.status_code == 200
        assert len(scns.json()) >= 10
