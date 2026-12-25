"""M10 tests for multi-dimensional video diagnosis, follower trends, content insights, and Skills."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from creator_ops.api.main import create_app
from creator_ops.config import Settings
from creator_ops.db import init_db
from creator_ops.domain import (
    compute_audience_retention,
    compute_content_strategy_insights,
    compute_conversion_funnel,
    compute_follower_trends,
    compute_similar_videos_comparison,
    compute_traffic_sources,
    evaluate_eligibility,
)
from creator_ops.graphs import CreatorAssistantService
from creator_ops.models import MockChatClient, mock_tool_response
from creator_ops.platform import PlatformRepository, TenantAccessError, seed_platform_data
from creator_ops.platform_kb import PlatformRAGPipeline, seed_platform_kb
from creator_ops.skills import discover_platform_skills
from tests.test_platform_kb_m8 import _FakeEmbedder, _FakeReranker, _InMemoryPlatformVectorStore


def _setup_env(tmp_path: Path):
    conn = init_db(tmp_path / "m10.sqlite")
    seed_platform_data(conn, reset=True, creator_count=15, video_count=340)
    store = _InMemoryPlatformVectorStore()
    emb = _FakeEmbedder()
    rr = _FakeReranker()
    seed_platform_kb(conn, vector_store=store, embedder=emb, reset=True)
    repo = PlatformRepository(conn)
    pipe = PlatformRAGPipeline(conn, vector_store=store, embedder=emb, reranker=rr)
    return conn, repo, pipe


def test_discover_all_six_creator_ops_skills() -> None:
    reg = discover_platform_skills()
    names = {s.name for s in reg.list_skills()}
    assert names == {
        "platform-guide",
        "policy-consult",
        "goal-assessment",
        "video-diagnosis",
        "account-analysis",
        "content-strategy",
    }
    for s in reg.list_skills():
        assert len(s.resources) >= 1
        assert reg.load_skill(s.name).instructions


def test_multi_dimensional_diagnosis_across_flagship_scenarios(tmp_path: Path) -> None:
    conn, repo, _ = _setup_env(tmp_path)
    try:
        e6 = evaluate_eligibility(repo, "cr_0006", rule_id="creator_incentive_v2")
        assert any("存在 1次" in b for b in e6.active_blockers)

        ctr_vid = repo.list_scenarios(scenario_type="ctr_drop", flagship_only=True)[0]["video_id"]
        funnel1 = compute_conversion_funnel(repo, "cr_0001", ctr_vid)
        assert "low_ctr" in funnel1["signals"]
        assert "high_engagement_despite_low_ctr" in funnel1["signals"]
        what_if = funnel1["what_if_ctr_recovery"]
        assert what_if is not None
        assert what_if["target_ctr"] == 0.05
        assert what_if["expected_clicks"] == 2600
        assert what_if["additional_clicks"] == 1144
        assert funnel1["data_facts"] and funnel1["possible_causes"] and funnel1["hypotheses_to_verify"]
        assert len(funnel1["charts"]) == 3

        comp1 = compute_similar_videos_comparison(repo, "cr_0001", ctr_vid)
        assert comp1["peer_sample_size"] == 10
        assert "52,000" in comp1["markdown_table"]

        ts1 = compute_traffic_sources(repo, "cr_0001", ctr_vid)
        split = {r["segment_value"]: r for r in ts1["recommend_follower_split"]}
        assert split["new_viewer"]["ctr"] < split["returning_follower"]["ctr"] * 0.5

        tc_vid = repo.list_scenarios(scenario_type="traffic_collapse", flagship_only=True)[0]["video_id"]
        assert "low_impressions" in compute_conversion_funnel(repo, "cr_0002", tc_vid)["signals"]

        rh_vid = repo.list_scenarios(scenario_type="retention_hook_drop", flagship_only=True)[0]["video_id"]
        assert "early_5s_retention_drop" in compute_conversion_funnel(repo, "cr_0003", rh_vid)["signals"]

        rm_vid = repo.list_scenarios(scenario_type="retention_mid_drop", flagship_only=True)[0]["video_id"]
        ret4 = compute_audience_retention(repo, "cr_0004", rm_vid)
        assert ret4["steepest_body_drop"]["segment"] == "30%-50%"
        assert "mid_video_retention_cliff" in compute_conversion_funnel(repo, "cr_0004", rm_vid)["signals"]

        ft5 = compute_follower_trends(repo, "cr_0005", days=30)
        assert "follower_churn_spike" in ft5["signals"]
        assert ft5["recent_10d"]["net_change"] < 0
        assert any(e["event_type"] == "topic_pivot" for e in ft5["correlated_events"])

        vo_vid = repo.list_scenarios(scenario_type="viral_outlier", flagship_only=True)[0]["video_id"]
        assert "viral_breakout" in compute_conversion_funnel(repo, "cr_0008", vo_vid)["signals"]

        se_vid = repo.list_scenarios(scenario_type="search_evergreen", flagship_only=True)[0]["video_id"]
        assert "search_evergreen_tail" in compute_conversion_funnel(repo, "cr_0009", se_vid)["signals"]

        op_vid = repo.list_scenarios(scenario_type="schedule_drop_offpeak", flagship_only=True)[0]["video_id"]
        op_sigs = compute_conversion_funnel(repo, "cr_0010", op_vid)["signals"]
        assert "low_impressions" in op_sigs and "offpeak_publish_hour" in op_sigs

        ins = compute_content_strategy_insights(repo, "cr_0001", days=90)
        assert ins["sample_videos"] >= 10
        assert ins["by_topic"] and ins["top_videos"] and ins["charts"]

        with pytest.raises(TenantAccessError):
            compute_conversion_funnel(repo, "cr_0002", ctr_vid)
    finally:
        conn.close()


async def test_video_diagnosis_agent_loop_and_overclaim_guard(tmp_path: Path) -> None:
    conn, repo, pipe = _setup_env(tmp_path)
    try:
        ctr_vid = repo.list_scenarios(scenario_type="ctr_drop", flagship_only=True)[0]["video_id"]
        llm = MockChatClient(
            [
                mock_tool_response(("d1", "skill_load", {"name": "video-diagnosis"})),
                mock_tool_response(
                    (
                        "d2",
                        "submit_assistant_answer",
                        {"intent": "video_diagnosis", "answer_markdown": "感觉是流量不好。"},
                    )
                ),
                mock_tool_response(("d3", "list_creator_videos", {"limit": 5})),
                mock_tool_response(("d4", "compare_similar_videos", {"video_id": ctr_vid})),
                mock_tool_response(("d5", "analyze_conversion_funnel", {"video_id": ctr_vid})),
                mock_tool_response(
                    (
                        "d6",
                        "submit_assistant_answer",
                        {
                            "intent": "video_diagnosis",
                            "answer_markdown": "根据分析，你的封面一定有问题，导致点击率降到了 2.8%。",
                        },
                    )
                ),
                mock_tool_response(
                    (
                        "d7",
                        "submit_assistant_answer",
                        {
                            "intent": "video_diagnosis",
                            "answer_markdown": (
                                "### 数据事实\n曝光 52,000，点击率 2.8%，播放 1,456，完播 43%，收藏率 4.8%。\n"
                                "### 可能原因\n新访客 CTR 偏低，可能与封面信息传达或泛推荐受众匹配有关。\n"
                                "### 待验证假设\n建议开启封面 A/B 测试，验证实机演示封面是否提升点击率。"
                            ),
                        },
                    )
                ),
            ]
        )
        svc = CreatorAssistantService(repo, pipe, llm_client=llm)
        res = await svc.ask("为什么我昨天发的那期 AI Agent 视频数据这么惨淡？", creator_id="cr_0001")
        assert res.used_fallback is False
        assert res.intent == "video_diagnosis"
        assert res.skills_loaded == ("video-diagnosis",)
        assert res.search_rounds == 0  # Pure analytics query does NOT enter KB retrieval!
        assert len(res.diagnosis_reports) == 1
        assert len(res.charts) == 3
        rules = {b["rule"] for b in res.hook_blocks}
        assert {"missing_video_diagnosis_tool", "causal_overclaim_blocked"}.issubset(rules)
    finally:
        conn.close()


def test_m10_diagnosis_and_analytics_api_endpoints(tmp_path: Path) -> None:
    settings = Settings(
        sqlite_path=tmp_path / "api_m10.sqlite",
        milvus_uri="http://127.0.0.1:19599",
    )
    app = create_app(
        settings,
        platform_vector_store=_InMemoryPlatformVectorStore(),
        embedder=_FakeEmbedder(),
        reranker=_FakeReranker(),
        enable_dynamic_batching=False,
    )
    with TestClient(app) as client:
        assert (
            client.post(
                "/api/platform/seed", json={"reset": True, "creators": 15, "videos": 340, "days": 90}
            ).status_code
            == 200
        )
        ctr_vid = client.get(
            "/api/platform/scenarios?scenario_type=ctr_drop&flagship_only=true"
        ).json()[0]["video_id"]

        diag = client.get(f"/api/platform/videos/{ctr_vid}/diagnosis?creator_id=cr_0001")
        assert diag.status_code == 200
        d_json = diag.json()
        assert "low_ctr" in d_json["signals"]
        assert d_json["what_if_ctr_recovery"]["expected_clicks"] == 2600
        assert len(d_json["charts"]) == 3

        forbidden = client.get(f"/api/platform/videos/{ctr_vid}/diagnosis?creator_id=cr_0002")
        assert forbidden.status_code == 403

        ft = client.get("/api/platform/creators/cr_0005/follower-trends?days=30")
        assert ft.status_code == 200
        assert "follower_churn_spike" in ft.json()["signals"]

        ins = client.get("/api/platform/creators/cr_0001/content-insights?days=90")
        assert ins.status_code == 200
        assert ins.json()["sample_videos"] >= 10

        skills = client.get("/api/assistant/skills")
        assert skills.status_code == 200
        assert len(skills.json()) == 6
