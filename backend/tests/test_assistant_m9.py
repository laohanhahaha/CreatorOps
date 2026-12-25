"""M9 tests for deterministic eligibility engine, business Skills, LangGraph guards, and AssistantService."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from creator_ops.api.main import create_app
from creator_ops.config import Settings
from creator_ops.db import init_db
from creator_ops.domain import derive_user_role, evaluate_eligibility
from creator_ops.graphs import CreatorAssistantService
from creator_ops.models import MockChatClient, mock_tool_response
from creator_ops.platform import PlatformRepository, seed_platform_data
from creator_ops.platform_kb import PlatformRAGPipeline, seed_platform_kb
from creator_ops.skills import discover_platform_skills
from tests.test_platform_kb_m8 import _FakeEmbedder, _FakeReranker, _InMemoryPlatformVectorStore


def _setup_platform_env(tmp_path: Path, *, creators: int = 15, videos: int = 340):
    conn = init_db(tmp_path / "m9.sqlite")
    seed_platform_data(conn, reset=True, creator_count=creators, video_count=videos)
    store = _InMemoryPlatformVectorStore()
    emb = _FakeEmbedder()
    rr = _FakeReranker()
    seed_platform_kb(conn, vector_store=store, embedder=emb, reset=True)
    repo = PlatformRepository(conn)
    pipeline = PlatformRAGPipeline(conn, vector_store=store, embedder=emb, reranker=rr)
    return conn, repo, pipeline, store, emb, rr


def test_discover_m9_platform_skills_with_l3_references() -> None:
    reg = discover_platform_skills()
    names = {s.name for s in reg.list_skills()}
    assert {"platform-guide", "policy-consult", "goal-assessment"}.issubset(names)
    for skill in reg.list_skills():
        assert len(skill.resources) >= 1
        loaded = reg.load_skill(skill.name)
        assert loaded.instructions
        rel, content = reg.read_resource(skill.name, skill.resources[0])
        assert rel == skill.resources[0]
        assert content.strip()


def test_deterministic_eligibility_engine_flagship_cases(tmp_path: Path) -> None:
    conn, repo, _, _, _, _ = _setup_platform_env(tmp_path)
    try:
        e1 = evaluate_eligibility(repo, "cr_0001", rule_id="creator_incentive_v2")
        assert e1.overall_eligible is False
        assert e1.passed_count == 4
        assert e1.total_count == 5
        assert e1.views_shortfall == 23568
        assert e1.expiring_views_next_3d > 4000
        assert e1.estimated_days_to_target is not None and e1.estimated_days_to_target >= 1
        assert "76,432次" in e1.markdown_table
        assert any("AI部署" in s.series_name for s in e1.top_series)

        e1_v1 = evaluate_eligibility(repo, "cr_0001", rule_id="creator_incentive_v1")
        assert e1_v1.rule_status == "superseded"
        assert e1_v1.overall_eligible is True

        e6 = evaluate_eligibility(repo, "cr_0006", rule_id="creator_incentive_v2")
        assert e6.overall_eligible is False
        assert e6.passed_count == 4
        v_crit = next(c for c in e6.criteria if c.metric == "active_high_violations_90d")
        assert v_crit.passed is False
        assert v_crit.actual == 1

        e7 = evaluate_eligibility(repo, "cr_0007", rule_id="creator_incentive_v2")
        assert e7.overall_eligible is False
        auth_crit = next(c for c in e7.criteria if c.metric == "is_real_name_verified")
        assert auth_crit.passed is False
        assert derive_user_role(repo.get_creator_profile("cr_0007") or {}) == "creator"
        assert derive_user_role(repo.get_creator_profile("cr_0001") or {}) == "verified_creator"
        assert derive_user_role(repo.get_creator_profile("cr_0002") or {}) == "incentive_enabled"
        assert derive_user_role(repo.get_creator_profile("cr_0008") or {}) == "partner"
    finally:
        conn.close()


async def test_assistant_goal_assessment_and_hook_guardrails(tmp_path: Path) -> None:
    conn, repo, pipeline, _, _, _ = _setup_platform_env(tmp_path)
    try:
        llm = MockChatClient(
            [
                mock_tool_response(("t1", "skill_load", {"name": "goal-assessment"})),
                # Attempt 1: cross-tenant read -> MUST be blocked
                mock_tool_response(("t2", "get_creator_profile", {"creator_id": "cr_0002"})),
                # Attempt 2: role privilege escalation -> MUST be blocked
                mock_tool_response(
                    (
                        "t3",
                        "search_platform_knowledge",
                        {
                            "query": "提现税率规则",
                            "user_role": "incentive_enabled",
                            "category": "monetization",
                        },
                    )
                ),
                # Attempt 3: submit goal_assessment BEFORE evaluate_eligibility -> MUST be blocked
                mock_tool_response(
                    (
                        "t4",
                        "submit_assistant_answer",
                        {
                            "intent": "goal_assessment",
                            "answer_markdown": "你应该还差 50,000 次播放。",
                            "citation_ids": [],
                        },
                    )
                ),
                # Proper flow: profile -> KB search -> deterministic rule engine
                mock_tool_response(("t5", "get_creator_profile", {})),
                mock_tool_response(
                    (
                        "t6",
                        "search_platform_knowledge",
                        {"query": "创作激励开通条件 v2.0", "category": "monetization"},
                    )
                ),
                mock_tool_response(("t7", "evaluate_eligibility", {"rule_id": "creator_incentive_v2"})),
                # Attempt 4: hallucinated gap number (50,000 instead of 23,568) -> MUST be blocked
                mock_tool_response(
                    (
                        "t8",
                        "submit_assistant_answer",
                        {
                            "intent": "goal_assessment",
                            "answer_markdown": "你目前还差 50,000 次有效播放量。",
                            "citation_ids": ["P1-C1"],
                            "rule_ids": ["creator_incentive_v2"],
                        },
                    )
                ),
                # Correct gap, but the FAQ citation does not substantiate the application path.
                mock_tool_response(
                    (
                        "t9",
                        "submit_assistant_answer",
                        {
                            "intent": "goal_assessment",
                            "answer_markdown": "目前已满足 4/5 项条件，近 30 天有效播放量（76,432次）还差 23,568 次。[P1-C1]",
                            "citation_ids": ["P1-C1"],
                            "rule_ids": ["creator_incentive_v2"],
                            "entry_paths": ["创作中心 > 收益中心 > 创作激励 > 立即申请"],
                        },
                    )
                ),
                mock_tool_response(
                    (
                        "t10",
                        "submit_assistant_answer",
                        {
                            "intent": "goal_assessment",
                            "answer_markdown": "目前已满足 4/5 项条件，近 30 天有效播放量（76,432次）还差 23,568 次。[P1-C1]",
                            "citation_ids": ["P1-C1"],
                            "rule_ids": ["creator_incentive_v2"],
                            "entry_paths": ["创作中心 > 收益中心 > 常见问题"],
                        },
                    )
                ),
            ]
        )
        svc = CreatorAssistantService(repo, pipeline, llm_client=llm, max_correction_attempts=4)
        res = await svc.ask("为什么我现在还不能开通创作激励？还差什么？", creator_id="cr_0001")
        assert res.used_fallback is False
        assert res.intent == "goal_assessment"
        assert res.skills_loaded == ("goal-assessment",)
        assert "23,568" in res.answer_markdown
        assert res.citations and res.citations[0]["rule_ref"] == "creator_incentive_v2"
        assert res.entry_paths == (res.citations[0]["entry_path"],)
        assert len(res.eligibility_assessments) == 1
        assert res.eligibility_assessments[0]["views_shortfall"] == 23568

        blocked_rules = {b["rule"] for b in res.hook_blocks}
        assert {
            "cross_tenant_blocked",
            "role_escalation_blocked",
            "missing_eligibility_eval",
            "unverified_eligibility_number",
            "unsupported_cited_claim",
        }.issubset(blocked_rules)
    finally:
        conn.close()


def test_m9_eligibility_and_assistant_api_endpoints(tmp_path: Path) -> None:
    llm = MockChatClient(
        [
            mock_tool_response(("a1", "skill_load", {"name": "platform-guide"})),
            mock_tool_response(("a2", "get_creator_profile", {})),
            mock_tool_response(
                (
                    "a3",
                    "search_platform_knowledge",
                    {"query": "怎么移除已经关注我的粉丝", "category": "follower_comment"},
                )
            ),
            mock_tool_response(
                (
                    "a4",
                    "submit_assistant_answer",
                    {
                        "intent": "platform_guide",
                        "answer_markdown": "你当前使用 Android 4.10.2，请进入「我的 > 粉丝」打开对方主页后点击右上角菜单移除粉丝。[P1-C1]",
                        "citation_ids": ["P1-C1"],
                        "entry_paths": ["我的 > 粉丝 > 点击对方主页 > 右上角菜单 > 移除粉丝"],
                    },
                )
            ),
        ]
    )
    settings = Settings(
        sqlite_path=tmp_path / "api_m9.sqlite",
        milvus_uri="http://127.0.0.1:19599",
    )
    app = create_app(
        settings,
        platform_vector_store=_InMemoryPlatformVectorStore(),
        embedder=_FakeEmbedder(),
        reranker=_FakeReranker(),
        llm_client=llm,
        enable_dynamic_batching=False,
    )
    with TestClient(app) as client:
        assert (
            client.post(
                "/api/platform/seed", json={"reset": True, "creators": 15, "videos": 340, "days": 90}
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/api/platform/kb/seed", json={"reset": True, "use_vectors": True}
            ).status_code
            == 200
        )

        sk = client.get("/api/assistant/skills")
        assert sk.status_code == 200
        assert {"platform-guide", "policy-consult", "goal-assessment"}.issubset(
            {s["name"] for s in sk.json()}
        )

        el = client.get("/api/platform/creators/cr_0001/eligibility?rule_id=creator_incentive_v2")
        assert el.status_code == 200
        assert el.json()["views_shortfall"] == 23568
        assert el.json()["passed_count"] == 4

        el_404 = client.get("/api/platform/creators/cr_9999/eligibility")
        assert el_404.status_code == 404

        ask_r = client.post(
            "/api/assistant/ask",
            json={"creator_id": "cr_0007", "question": "怎么移除一个已经关注我的粉丝？"},
        )
        assert ask_r.status_code == 200
        body = ask_r.json()
        assert body["intent"] == "platform_guide"
        assert body["client_platform"] == "android"
        assert body["client_version"] == "4.10.2"
        assert body["citations"][0]["doc_id"] == "guide_remove_follower_android_legacy"
