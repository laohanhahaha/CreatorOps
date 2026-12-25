"""Comprehensive tests for CreatorOps native LangGraph architecture & all subgraphs."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path

import pytest

from creator_ops.graphs import (
    CreatorAssistantService,
    get_analytics_subgraph,
    get_eligibility_subgraph,
    get_rag_subgraph,
)
from creator_ops.memory import ContextManager, TenantScopedCheckpointer
from creator_ops.models import (
    MockChatClient,
    TransientLLMError,
    mock_tool_response,
)
from creator_ops.observability import GraphTraceRecorder
from creator_ops.skills import discover_platform_skills
from creator_ops.state import StudioRuntimeContext
from tests.test_assistant_m9 import _setup_platform_env
from tests.test_m15 import citation


def _make_runtime_ctx(repo, pipe, *, creator_id: str = "cr_0001", llm: MockChatClient | None = None):
    profile = repo.get_creator_profile(creator_id)
    assert profile is not None
    return StudioRuntimeContext(
        creator_id=creator_id,
        creator_name=str(profile["display_name"]),
        client_platform=str(profile["client_platform"]),
        client_version=str(profile["client_version"]),
        user_role="verified_creator" if creator_id == "cr_0001" else "creator",
        as_of_date=repo.get_anchor_date(),
        repo=repo,
        pipeline=pipe,
        llm=llm or MockChatClient([]),
        skills=discover_platform_skills(),
        tracer=GraphTraceRecorder(),
        context_manager=ContextManager(),
    )


async def test_rag_subgraph_compound_question_auto_followup_targets_missing_subquestion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When Round 1 covers subquestion 1 only, rag_subgraph automatically targets subquestion 2."""
    conn, repo, pipe, *_ = _setup_platform_env(tmp_path)
    try:
        question = "如何举报并删除评论？字幕文件能上传什么格式？"
        seen_queries: list[str] = []
        original = pipe.retrieve

        def staged_retrieve(query, **kwargs):
            seen_queries.append(query)
            base = original(query, **kwargs)
            if len(seen_queries) == 1:
                return replace(base, citations=(citation(16),), has_sufficient_evidence=True)
            return replace(base, citations=(citation(17),), has_sufficient_evidence=True)

        monkeypatch.setattr(pipe, "retrieve", staged_retrieve)
        ctx = _make_runtime_ctx(repo, pipe, creator_id="cr_0001")
        out = await get_rag_subgraph().ainvoke(
            {
                "question": question,
                "requested_query": "举报评论 字幕格式",
                "requested_extras": [],
                "requested_filter": {},
                "search_rounds": 0,
                "max_search_rounds": 3,
                "subgraph_steps": 0,
            },
            context=ctx,
        )
        assert out["search_rounds"] == 2
        assert seen_queries[0] == question
        assert "字幕文件能上传什么格式" in seen_queries[1]
        assert out["retrieval_traces"][0]["strategy"] == "fusion"
        assert out["retrieval_traces"][1]["strategy"] == "focus"
        assert all(item["refs"] for item in out["subquestion_coverage"])
        assert "P1-C1" in out["tool_output_text"] and "P2-C1" in out["tool_output_text"]
    finally:
        conn.close()


async def test_eligibility_and_analytics_subgraphs_standalone_and_tenant_isolated(
    tmp_path: Path,
) -> None:
    conn, repo, pipe, *_ = _setup_platform_env(tmp_path)
    try:
        ctx = _make_runtime_ctx(repo, pipe, creator_id="cr_0001")
        # 1. Eligibility subgraph enforces tenant isolation & evaluates hypothetical follower premise
        denied = await get_eligibility_subgraph().ainvoke(
            {"question": "还能开通吗？", "rule_id": "creator_incentive_v2", "requested_creator_id": "cr_0002"},
            context=ctx,
        )
        assert denied["error_message"] and "Access denied" in denied["error_message"]

        ok_el = await get_eligibility_subgraph().ainvoke(
            {"question": "假如粉丝只有四百，还差多少？", "rule_id": "creator_incentive_v2"},
            context=ctx,
        )
        assert ok_el["error_message"] is None
        assert ok_el["assessment"]["views_shortfall"] == 23568
        assert "hypothetical_follower_check" in ok_el["assessment"]
        assert 400 in ok_el["verified_numbers"]

        # 2. Analytics subgraph computes funnel, emits signal drilldown hints, and enforces isolation
        ctr_vid = repo.list_scenarios(scenario_type="ctr_drop", flagship_only=True)[0]["video_id"]
        ana_out = await get_analytics_subgraph().ainvoke(
            {"tool_name": "analyze_conversion_funnel", "arguments": {"video_id": ctr_vid}},
            context=ctx,
        )
        assert ana_out["error_message"] is None
        assert len(ana_out["new_charts"]) == 3
        assert "get_traffic_sources" in ana_out["drilldown_hints"]

        other_ctx = _make_runtime_ctx(repo, pipe, creator_id="cr_0007")
        ana_denied = await get_analytics_subgraph().ainvoke(
            {"tool_name": "analyze_conversion_funnel", "arguments": {"video_id": ctr_vid}},
            context=other_ctx,
        )
        assert ana_denied["error_message"] and "not authorized" in ana_denied["error_message"]
    finally:
        conn.close()


async def test_composite_single_request_combines_rag_eligibility_and_video_diagnosis(
    tmp_path: Path,
) -> None:
    """One user question invokes RAG + Eligibility + Analytics subgraphs without any rigid pre-router."""
    conn, repo, pipe, *_ = _setup_platform_env(tmp_path)
    try:
        ctr_vid = repo.list_scenarios(scenario_type="ctr_drop", flagship_only=True)[0]["video_id"]
        llm = MockChatClient(
            [
                mock_tool_response(
                    ("s1", "skill_load", {"name": "goal-assessment"}),
                    ("s2", "skill_load", {"name": "video-diagnosis"}),
                ),
                mock_tool_response(
                    ("q1", "search_platform_knowledge", {"query": "创作激励计划 v2.0 门槛"}),
                    ("e1", "evaluate_eligibility", {"rule_id": "creator_incentive_v2"}),
                    ("a1", "analyze_conversion_funnel", {"video_id": ctr_vid}),
                ),
                mock_tool_response(
                    (
                        "sub",
                        "submit_assistant_answer",
                        {
                            "intent": "goal_assessment",
                            "answer_markdown": (
                                "1. 规则与差距：创作激励需满足 5 项条件，当前满足 4/5 项，有效播放量（76,432次）还差 23,568 次。[P1-C1]\n"
                                "2. 作品诊断：数据事实显示该视频 24h 曝光 52,000、CTR 2.8% 偏低；可能原因涉及新访客点击意愿偏弱；建议待验证假设通过封面 A/B 测试核实。"
                            ),
                            "citation_ids": ["P1-C1"],
                            "rule_ids": ["creator_incentive_v2"],
                        },
                    )
                ),
            ]
        )
        svc = CreatorAssistantService(repo, pipe, llm_client=llm)
        res = await svc.ask(
            "创作激励需要什么条件？我还差多少？顺便帮我看看昨天那期视频为什么播放低？",
            creator_id="cr_0001",
        )
        assert not res.used_fallback
        assert res.search_rounds >= 1
        assert res.citations
        assert len(res.eligibility_assessments) == 1
        assert len(res.diagnosis_reports) == 1
        assert len(res.charts) == 3
        assert set(res.skills_loaded) == {"goal-assessment", "video-diagnosis"}
        assert res.verification.get("outcome") == "approved"
    finally:
        conn.close()


async def test_retry_policy_recovers_from_transient_llm_error(tmp_path: Path) -> None:
    """LangGraph RetryPolicy retries transient LLM errors transparently."""
    conn, repo, pipe, *_ = _setup_platform_env(tmp_path)
    try:
        llm = MockChatClient(
            [
                TransientLLMError("HTTP 429 rate limited", status_code=429),
                mock_tool_response(("f1", "get_follower_trends", {"days": 30})),
                mock_tool_response(
                    (
                        "s1",
                        "submit_assistant_answer",
                        {
                            "intent": "account_analysis",
                            "answer_markdown": "近 10 天取关上升，与近期题材切换重合。",
                        },
                    )
                ),
            ]
        )
        svc = CreatorAssistantService(repo, pipe, llm_client=llm)
        res = await svc.ask("我最近为什么掉粉？", creator_id="cr_0005")
        assert not res.used_fallback
        assert res.intent == "account_analysis"
        assert len(llm.requests) == 3  # 1 failed + 1 retry succeeded + 1 submit
    finally:
        conn.close()


async def test_persistent_model_timeout_streams_only_safe_answer(tmp_path: Path) -> None:
    conn, repo, pipe, *_ = _setup_platform_env(tmp_path)
    try:
        llm = MockChatClient([TransientLLMError("internal upstream 504") for _ in range(3)])
        svc = CreatorAssistantService(repo, pipe, llm_client=llm)
        events = [event async for event in svc.ask_stream("粉丝情况如何？", creator_id="cr_0005")]
        assert len(llm.requests) == 3
        assert [e["event"] for e in events[-2:]] == ["result", "done"]
        result = events[-2]["data"]
        text = "".join(e["data"]["delta"] for e in events if e["event"] == "token")
        assert result["used_fallback"] and text == result["answer_markdown"]
        assert "稍后重试" in text and "internal upstream" not in str(events)
    finally:
        conn.close()


async def test_verification_never_streams_rejected_draft_and_caps_correction_loop(
    tmp_path: Path,
) -> None:
    """Unverified rejected drafts are never emitted as token deltas; loop terminates safely on budget."""
    conn, repo, pipe, *_ = _setup_platform_env(tmp_path)
    try:
        bad_submit = mock_tool_response(
            (
                "bad",
                "submit_assistant_answer",
                {
                    "intent": "goal_assessment",
                    "answer_markdown": "未经核算的虚假结论：你差 999,999 次播放。",
                },
            )
        )
        llm = MockChatClient([bad_submit, bad_submit, bad_submit])
        svc = CreatorAssistantService(
            repo, pipe, llm_client=llm, max_correction_attempts=2, max_turns=6
        )
        events = [ev async for ev in svc.ask_stream("我还差多少开通激励？", creator_id="cr_0001")]
        token_text = "".join(
            str(ev["data"].get("delta") or "") for ev in events if ev["event"] == "token"
        )
        result = next(ev["data"] for ev in events if ev["event"] == "result")
        assert result["used_fallback"] is True
        assert "999,999" not in token_text
        assert "999,999" not in result["answer_markdown"]
        assert len(result["hook_blocks"]) == 2
        assert result["hook_blocks"][0]["rule"] == "missing_eligibility_eval"
    finally:
        conn.close()


async def test_checkpointer_tenant_isolation_session_continuity_and_kb_invalidation(
    tmp_path: Path,
) -> None:
    conn, repo, pipe, *_ = _setup_platform_env(tmp_path)
    try:
        cp = TenantScopedCheckpointer(ttl_seconds=600)
        t1, is_new1 = cp.resolve_thread_id("cr_0001", session_id="shared_name")
        t2, is_new2 = cp.resolve_thread_id("cr_0002", session_id="shared_name")
        assert t1 != t2 and is_new1 and is_new2
        assert t1.startswith("cr_0001:") and t2.startswith("cr_0002:")

        llm = MockChatClient(
            [
                mock_tool_response(("f1", "get_follower_trends", {"days": 30})),
                mock_tool_response(
                    (
                        "s1",
                        "submit_assistant_answer",
                        {"intent": "account_analysis", "answer_markdown": "首轮分析完成。"},
                    )
                ),
                mock_tool_response(("f2", "get_follower_trends", {"days": 30})),
                mock_tool_response(
                    (
                        "s2",
                        "submit_assistant_answer",
                        {"intent": "account_analysis", "answer_markdown": "二轮追问完成。"},
                    )
                ),
            ]
        )
        svc = CreatorAssistantService(repo, pipe, llm_client=llm, checkpointer=cp)
        r1 = await svc.ask("近30天掉粉吗？", creator_id="cr_0005", session_id="sess_a")
        r2 = await svc.ask("那最差三天是哪几天？", creator_id="cr_0005", session_id="sess_a")
        assert r1.thread_id == r2.thread_id == "cr_0005:sess_a"
        # Turn 2 sees Turn 1 in carried conversation history!
        assert any("近30天掉粉吗" in m.content for m in llm.requests[2].messages)

        # Simulate KB version bump -> next turn detects staleness cleanly
        with conn:
            conn.execute("UPDATE platform_kb_versions SET kb_version = kb_version + 1")
        assert cp.is_kb_stale("cr_0005:sess_a", 999) is True
    finally:
        conn.close()


async def test_cancellation_stops_workflow_cleanly(tmp_path: Path) -> None:
    conn, repo, pipe, *_ = _setup_platform_env(tmp_path)
    try:
        cancel = asyncio.Event()
        cancel.set()
        svc = CreatorAssistantService(repo, pipe, llm_client=MockChatClient([]))
        with pytest.raises(asyncio.CancelledError):
            await svc.ask("怎么移除粉丝？", creator_id="cr_0007", cancel_event=cancel)
    finally:
        conn.close()
