"""Offline tests for LangGraph ContextManager, tool preview truncation, deduplication, and tracing."""

from __future__ import annotations

import json
from collections.abc import Iterator
from unittest.mock import patch

import pytest

from creator_ops.domain import compute_conversion_funnel, compute_similar_videos_comparison
from creator_ops.graphs import CreatorAssistantService
from creator_ops.memory import ContextManager, estimate_text_tokens
from creator_ops.models import ChatMessage, MockChatClient, mock_text_response, mock_tool_response
from creator_ops.platform import PlatformRepository
from creator_ops.platform_kb import PlatformRAGPipeline
from tests.test_diagnosis_m10 import _setup_env

Studio = tuple[PlatformRepository, PlatformRAGPipeline]


@pytest.fixture(scope="module")
def studio(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Studio]:
    conn, repo, pipeline = _setup_env(tmp_path_factory.mktemp("studio_context"))
    try:
        yield repo, pipeline
    finally:
        conn.close()


async def test_native_compaction_runs_at_budget_threshold() -> None:
    llm = MockChatClient(
        [
            mock_text_response("## Goal\n已核实的账号信息\n## Progress\n已确认\n## Next Steps\n继续"),
        ]
    )
    mgr = ContextManager(context_token_budget=4000, compaction_trigger_ratio=0.5, keep_recent_messages=2)
    old_history = [
        ChatMessage(role="user", content="old-turn-" + "x" * 12000).to_dict(),
        ChatMessage(role="assistant", content="上轮结束").to_dict(),
        ChatMessage(role="user", content="当前提问").to_dict(),
    ]
    res = await mgr.prepare_for_llm(
        old_history,
        system_prompt="系统提示",
        tools=(),
        llm=llm,
    )
    assert res.compacted is True
    assert res.compacted_history is not None
    assert len(llm.requests) == 1
    assert not llm.requests[0].tools and "old-turn-" in llm.requests[0].messages[0].content
    assert "已核实的账号信息" in res.projected_messages[0].content
    assert res.projected_messages[-1].content == "当前提问"
    assert all("old-turn-" not in m.content for m in res.projected_messages)


async def test_tool_preview_truncates_oversized_payload_preserving_head_and_tail(
    studio: Studio,
) -> None:
    repo, pipe = studio
    llm = MockChatClient(
        [
            mock_tool_response(("v1", "list_creator_videos", {}), ("v2", "list_creator_videos", {})),
            mock_text_response("完成"),
        ]
    )
    svc = CreatorAssistantService(repo, pipe, llm_client=llm, tool_preview_max_tokens=2048)
    title = "开头" + "x" * 40_000 + "中段标记" + "x" * 40_000 + "结尾"
    with patch.object(repo, "list_creator_videos", return_value=[{"title": title}]):
        await svc.ask("列出视频", creator_id="cr_0001")
    assert len(llm.requests) == 2
    previews = [m for m in llm.requests[-1].messages if m.role == "tool"]
    assert [m.tool_call_id for m in previews] == ["v1", "v2"]
    for msg in previews:
        assert msg.metadata.get("truncated") is True
        assert estimate_text_tokens(msg.content) <= 2048
        assert "开头" in msg.content and "结尾" in msg.content and "中段标记" not in msg.content


async def test_funnel_reuses_report_within_run_and_preserves_sse_evidence(studio: Studio) -> None:
    repo, pipe = studio
    vid = repo.list_scenarios(scenario_type="ctr_drop", flagship_only=True)[0]["video_id"]
    args = {"video_id": vid}
    llm = MockChatClient(
        [
            mock_tool_response(("load", "skill_load", {"name": "video-diagnosis"})),
            mock_tool_response(("first", "analyze_conversion_funnel", args)),
            mock_tool_response(("repeat", "analyze_conversion_funnel", {**args, "baseline_limit": 10})),
            mock_tool_response(("denied", "compare_similar_videos", {**args, "creator_id": "cr_0002"})),
            mock_tool_response(("raw", "compare_similar_videos", args)),
            mock_tool_response(("other", "analyze_conversion_funnel", {**args, "baseline_limit": 3})),
            mock_tool_response(("traffic", "get_traffic_sources", args)),
            mock_tool_response(("retention", "get_audience_retention", args)),
            mock_tool_response(
                (
                    "submit",
                    "submit_assistant_answer",
                    {"intent": "video_diagnosis", "answer_markdown": "数据事实：曝光 52,000。"},
                )
            ),
        ]
    )
    svc = CreatorAssistantService(repo, pipe, llm_client=llm)
    with (
        patch(
            "creator_ops.nodes.analytics_nodes.compute_conversion_funnel",
            wraps=compute_conversion_funnel,
        ) as funnel,
        patch(
            "creator_ops.nodes.analytics_nodes.compute_similar_videos_comparison",
            wraps=compute_similar_videos_comparison,
        ) as compare,
    ):
        events = [ev async for ev in svc.ask_stream("分析这期视频", creator_id="cr_0001")]
        assert funnel.call_count == 2
        compare.assert_not_called()

    result = next(ev["data"] for ev in events if ev["event"] == "result")
    assert not result["used_fallback"]
    report, other = result["diagnosis_reports"]
    assert report == compute_conversion_funnel(repo, "cr_0001", vid)
    assert other["peer_sample_size"] == 3
    assert (
        [ev["data"] for ev in events if ev["event"] == "chart"]
        == result["charts"]
        == report["charts"]
    )
    assert [b["rule"] for b in result["hook_blocks"]] == ["cross_tenant_blocked"]
    messages = {
        msg.tool_call_id: msg
        for msg in llm.requests[-1].messages
        if msg.role == "tool" and msg.tool_call_id
    }
    first = json.loads(messages["first"].content)
    assert first == {k: v for k, v in report.items() if k not in {"charts", "comparison_rows"}}
    assert "52,000" in first["comparison_table"]
    assert first["what_if_ctr_recovery"]["additional_clicks"] == 1144
    # Identical repeat call is deduplicated in projected LLM context
    assert "first" in messages["repeat"].content and "comparison_table" not in messages["repeat"].content
    assert json.loads(messages["other"].content)["peer_sample_size"] == 3
    assert json.loads(messages["raw"].content)["rows"] == report["comparison_rows"]
    assert messages["denied"].is_error
    assert json.loads(messages["traffic"].content)["recommend_follower_split"]
    assert json.loads(messages["retention"].content)["pct_curve"]
    assert all('"chart_spec"' not in m.content and '"charts"' not in m.content for m in messages.values())


async def test_guide_uses_authenticated_defaults_without_profile_roundtrip(studio: Studio) -> None:
    repo, pipe = studio
    llm = MockChatClient(
        [
            mock_tool_response(("guide", "skill_load", {"name": "platform-guide"})),
            mock_tool_response(
                (
                    "search",
                    "search_platform_knowledge",
                    {"query": "怎么移除已经关注我的粉丝", "category": "follower_comment"},
                )
            ),
            mock_tool_response(
                (
                    "submit",
                    "submit_assistant_answer",
                    {
                        "intent": "platform_guide",
                        "citation_ids": ["P1-C1"],
                        "answer_markdown": "从粉丝列表进入对方主页。[P1-C1]",
                    },
                )
            ),
        ]
    )
    svc = CreatorAssistantService(repo, pipe, llm_client=llm)
    result = await svc.ask("怎么移除一个粉丝？", creator_id="cr_0007")
    assert not result.used_fallback and not result.hook_blocks
    assert result.client_version == "4.10.2"
    assert result.citations[0]["doc_id"] == "guide_remove_follower_android_legacy"


async def test_terminal_submit_corrects_denied_and_mixed_batches(studio: Studio) -> None:
    repo, pipe = studio
    submission = {
        "intent": "platform_guide",
        "answer_markdown": "可添加 13 个词。",
        "citation_ids": ["P1-C1"],
    }
    llm = MockChatClient(
        [
            mock_tool_response(
                ("search", "search_platform_knowledge", {"query": "管理评论和屏蔽词"}),
                ("too_early", "submit_assistant_answer", submission),
            ),
            mock_tool_response(("bad", "submit_assistant_answer", submission)),
            mock_tool_response(
                (
                    "ok",
                    "submit_assistant_answer",
                    {"intent": "clarification", "answer_markdown": "平台没有说明上限，无法确认。"},
                )
            ),
        ]
    )
    svc = CreatorAssistantService(repo, pipe, llm_client=llm, auto_rag_followup=False)
    r = await svc.ask("评论屏蔽词最多能添加几个？", creator_id="cr_0001")
    assert r.answer_markdown == "平台没有说明上限，无法确认。"
    assert [b["rule"] for b in r.hook_blocks] == ["mixed_submission", "verify_missing_field"]
    assert len(llm.requests) == 3 and not r.used_fallback
    events = r.timing["events"]
    assert [e["turn"] for e in events if e["kind"] == "llm_call"] == [0, 1, 2]
    assert [e["status"] for e in events if e["name"] == "submit_assistant_answer"] == [
        "blocked",
        "blocked",
        "ok",
    ]
    assert r.timing["submitted_ms"] is not None
    assert all("arguments" not in e and "error" not in e for e in events)
    assert "13 个词" not in json.dumps(r.timing, ensure_ascii=False)
