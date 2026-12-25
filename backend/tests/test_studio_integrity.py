"""Offline regressions for evidence, verified delivery, conversation and budget boundaries."""

from dataclasses import replace

import pytest

from creator_ops.graphs import CreatorAgentService, CreatorAssistantService, get_rag_subgraph
from creator_ops.models import MockChatClient, mock_text_response, mock_tool_response
from tests.test_assistant_m9 import _setup_platform_env
from tests.test_langgraph_architecture import _make_runtime_ctx
from tests.test_m15 import citation

CREATOR = "cr_0001"
RULE = "creator_incentive_v2"
GOAL = "创作激励还差多少次播放？"


@pytest.fixture(scope="module")
def studio(tmp_path_factory):
    conn, repo, pipe, *_ = _setup_platform_env(tmp_path_factory.mktemp("studio"))
    try:
        yield repo, pipe
    finally:
        conn.close()


def submit(intent, answer, **kwargs):
    return mock_tool_response(
        (
            "submit",
            "submit_assistant_answer",
            {
                "intent": intent,
                "answer_markdown": answer,
                **kwargs,
            },
        )
    )


def search(question):
    return mock_tool_response(("search", "search_platform_knowledge", {"query": question}))


def evaluate():
    return mock_tool_response(("eval", "evaluate_eligibility", {"rule_id": RULE}))


def stub_retrieve(monkeypatch, pipe, hits=(), sufficient=False):
    original = pipe.retrieve

    def retrieve(query, **kwargs):
        return replace(
            original(query, **kwargs),
            citations=hits,
            has_sufficient_evidence=sufficient,
            top_score=max((h.rerank_score for h in hits), default=0.0),
        )

    monkeypatch.setattr(pipe, "retrieve", retrieve)


@pytest.mark.parametrize(
    ("answer", "ids", "paths", "valid"),
    [
        ("支持 VTT 格式。[P1-C2]", ["P1-C2"], [], False),
        ("支持 VTT 格式。[P1-C1]", ["P1-C1", "P1-C2"], [], False),
        ("不支持 VTT 格式。[P1-C1]", ["P1-C1"], [], False),
        ("支持 ASS 格式。[P1-C1]", ["P1-C1"], [], False),
        ("支持 VTT 格式。[P1-C1]", ["P1-C1"], ["待定路径"], False),
        ("支持 VTT 格式。[P1-C1]", ["P1-C1"], [citation(17).entry_path], True),
    ],
)
async def test_individual_evidence_and_entry_paths(studio, monkeypatch, answer, ids, paths, valid):
    repo, pipe = studio
    hits = (
        replace(citation(17), parent_id="subtitle"),
        replace(citation(16), parent_id="comment", rerank_score=0.08),
    )
    stub_retrieve(monkeypatch, pipe, hits, True)
    question = "网页字幕支持 VTT 吗？"
    llm = MockChatClient(
        [search(question), submit("platform_guide", answer, citation_ids=ids, entry_paths=paths)]
    )
    result = await CreatorAssistantService(repo, pipe, llm_client=llm).ask(
        question, creator_id=CREATOR
    )
    assert (result.verification.get("outcome") == "approved") == valid
    assert result.subquestion_coverage[0]["supported_refs"] == ["P1-C1"]
    if not valid:
        assert answer not in result.answer_markdown


@pytest.mark.parametrize(
    ("claim", "rule", "valid"),
    [
        ("还差 76,432 次播放。", RULE, False),
        ("还差 77 次播放。", RULE, False),
        ("还差 23,568 次播放。", "brand_collab_v1", False),
        ("还差 23,568 人。", RULE, False),
        ("近 7 天有效播放量为 76,432 次。", RULE, False),
        ("播放量门槛为 76,432 次。", RULE, False),
        ("近 30 天有效播放量为 76432 次，门槛 10 万次，还差 23,568 次。", RULE, True),
        ("播放量还差 23568 次。", RULE, True),
        ("未来 3 天播放将过期 14,097 次。", RULE, True),
        ("未来 3 天播放将过期 16,230 次。", RULE, False),
        ("近 7 天有效播放量为 16,230 次。", RULE, True),
    ],
)
async def test_eligibility_field_binding(studio, claim, rule, valid):
    llm = MockChatClient([evaluate(), submit("goal_assessment", claim, rule_ids=[rule])])
    result = await CreatorAssistantService(*studio, llm_client=llm).ask(GOAL, creator_id=CREATOR)
    assert (result.verification.get("outcome") == "approved") == valid


async def test_mixed_goal_must_address_missing_diagnosis(studio):
    question = GOAL + "这期视频为什么播放下降？"
    llm = MockChatClient(
        [
            evaluate(),
            submit("goal_assessment", "本期播放低就是封面一定有问题。还差 23,568 次播放。"),
            submit("goal_assessment", "还差 23,568 次播放。"),
            submit(
                "goal_assessment",
                "还差 23,568 次播放。该视频播放下降的原因无法确认，请补充作品名。",
            ),
        ]
    )
    result = await CreatorAssistantService(*studio, llm_client=llm).ask(
        question, creator_id=CREATOR
    )
    assert result.verification.get("outcome") == "approved"
    assert "无法确认" in result.answer_markdown and len(result.hook_blocks) == 2


async def test_no_unverified_draft_in_any_event_or_comment(studio):
    for script in (
        [mock_text_response("还差 99,999 次播放。")],
        [
            evaluate(),
            submit("goal_assessment", "还差 99,999 次播放。"),
            submit("goal_assessment", "还差 23,568 次播放。"),
        ],
    ):
        svc = CreatorAssistantService(*studio, llm_client=MockChatClient(script))
        events = [e async for e in svc.ask_stream(GOAL, creator_id=CREATOR)]
        assert "99,999" not in str(events) and "99999" not in str(events)
        result = next(e["data"] for e in events if e["event"] == "result")
        assert result["used_fallback"] == (len(script) == 1)
    repo, pipe = studio
    llm = MockChatClient([mock_text_response("我已提交退款申请，请等待。")])
    draft = await CreatorAgentService(repo.conn, pipe, llm_client=llm).triage_comment(
        "订单怎么退款", persist=True
    )
    assert draft.used_fallback and draft.action == "escalate_human" and not draft.draft_id
    assert "已提交退款" not in draft.draft_text


async def test_followup_uses_delivered_text_only(studio, monkeypatch):
    repo, pipe = studio
    stub_retrieve(monkeypatch, pipe)
    question = "在哪里可以修改未公开功能的设置？"
    llm = MockChatClient(
        [
            search(question),
            submit("platform_guide", "未公开功能入口在首页第二栏。"),
            submit("clarification", "请补充名称。"),
        ]
    )
    svc = CreatorAssistantService(repo, pipe, llm_client=llm)
    first = await svc.ask(question, creator_id=CREATOR, session_id="history")
    assert first.verification["outcome"] == "scoped_abstain"
    await svc.ask("再说一遍", creator_id=CREATOR, session_id="history")
    history = llm.requests[-1].messages
    assert [m.role for m in history] == ["user", "assistant", "user"]
    assert history[1].content == first.answer_markdown and "首页第二栏" not in str(history)


@pytest.mark.parametrize("weak", [False, True])
async def test_focus_each_uncovered_part_once(studio, monkeypatch, weak):
    repo, pipe = studio
    q = "人工恢复播放允许几次？网页字幕历史版本保留多少份？"
    if weak:
        q = "如何举报并删除评论？字幕文件能上传什么格式？"
    hits = tuple(replace(citation(i), rerank_score=0.08) for i in (16, 17)) if weak else ()
    stub_retrieve(monkeypatch, pipe, hits)
    out = await get_rag_subgraph().ainvoke(
        {"question": q, "requested_query": q, "max_search_rounds": 3},
        context=_make_runtime_ctx(repo, pipe),
    )
    traces = out["retrieval_traces"]
    assert len(traces) == 3
    assert q.split("？")[0] in traces[1]["query"] and q.split("？")[1] in traces[2]["query"]
    assert not out["supported_refs"] and out["stop_reason"] != "sufficient"
    assert not out["tool_details"]["has_sufficient_evidence"]


async def test_verifier_requests_one_guarded_lookup_before_revision(studio, monkeypatch):
    repo, pipe = studio
    stub_retrieve(monkeypatch, pipe, (citation(17),), True)
    llm = MockChatClient(
        [
            submit("platform_guide", "支持 VTT 格式。"),
            submit("platform_guide", "支持 VTT 格式。[P1-C1]", citation_ids=["P1-C1"]),
        ]
    )
    svc = CreatorAssistantService(repo, pipe, llm_client=llm)
    result = await svc.ask("网页字幕支持 VTT 吗？", creator_id=CREATOR)
    assert result.search_rounds == 1 and result.verification["outcome"] == "approved"
    assert len(llm.requests) == 2
    msgs = llm.requests[-1].messages
    assert msgs[-2].tool_calls[0].name == "search_platform_knowledge"
    assert msgs[-1].tool_call_id == msgs[-2].tool_calls[0].id


async def test_cache_separates_internal_and_graph_retry(studio, monkeypatch):
    from creator_ops.serving.semantic_cache import VersionedSemanticCache

    _, pipe = studio
    monkeypatch.setattr(pipe, "semantic_cache", VersionedSemanticCache())
    q = "字幕附件支持多少MB？"
    graph = pipe.retrieve(q, creator_id=CREATOR, allow_retry=False)
    direct = pipe.retrieve(q, creator_id=CREATOR, allow_retry=True)
    again = pipe.retrieve(q, creator_id=CREATOR, allow_retry=True)
    assert not graph.evidence.get("retried") and direct.evidence["retried"]
    assert again.cache_metadata["tier"] == "exact" and again.evidence["retried"]


async def test_traces_include_attempts_planner_and_judge(studio, monkeypatch):
    from creator_ops.models import TransientLLMError

    repo, pipe = studio
    q = "字幕默认字号是多少像素？"
    stub_retrieve(monkeypatch, pipe)
    llm = MockChatClient(
        [
            TransientLLMError("429"),
            search(q),
            mock_text_response("字幕默认字号是多少像素 单位 px"),
            submit("clarification", "无法确认，请补充。"),
        ]
    )
    svc = CreatorAssistantService(repo, pipe, llm_client=llm, enable_llm_query_planner=True)
    result = await svc.ask(q, creator_id=CREATOR)
    assert result.timing["model_calls"] == len(llm.requests) == 4
    assert result.usage.total_tokens == 480
    assert [e["attempt"] for e in result.timing["events"] if e["kind"] == "retry_attempt"] == [2]
    stub_retrieve(monkeypatch, pipe, (replace(citation(17), rerank_score=0.05),))
    llm = MockChatClient(
        [
            search(q),
            mock_text_response('{"sufficient":true}'),
            submit("clarification", "无法确认，请补充。"),
        ]
    )
    svc = CreatorAssistantService(repo, pipe, llm_client=llm, enable_llm_evidence_judge=True)
    result = await svc.ask(q, creator_id=CREATOR)
    assert any(e.get("node") == "rag.evidence_judge" for e in result.timing["events"])
    assert result.timing["model_calls"] == len(llm.requests) == 3
    assert result.usage.total_tokens == 480 and not result.citation_ids


async def test_context_budget_keeps_active_question_and_pairs():
    from creator_ops.memory import ContextManager, estimate_context_tokens
    from creator_ops.memory.context import ContextBudgetError
    from creator_ops.models import ChatMessage, ToolCall
    from creator_ops.observability import GraphTraceRecorder

    mgr = ContextManager(context_token_budget=4000)
    messages = [
        ChatMessage("user", "帮我看这期数据"),
        ChatMessage("assistant", tool_calls=(ToolCall("get", "get_traffic_sources", {}),)),
        ChatMessage(
            "tool",
            "开头" + "流量来源" * 2200 + "结尾",
            tool_call_id="get",
            tool_name="get_traffic_sources",
        ),
    ]
    llm = MockChatClient([mock_text_response("旧对话摘要")])
    for older in (
        [],
        [ChatMessage("user", "早期问题" * 4000), ChatMessage("assistant", "已核验回答")],
    ):
        tracer = GraphTraceRecorder()
        out = await mgr.prepare_for_llm(
            [m.to_dict() for m in older + messages],
            system_prompt="助手",
            tools=(),
            llm=llm,
            tracer=tracer,
        )
        current = out.projected_messages
        assert out.estimated_tokens == estimate_context_tokens(list(current), system_prompt="助手")
        assert out.estimated_tokens <= 4000
        assert current[-3].content == messages[0].content
        assert current[-2].tool_calls[0].id == current[-1].tool_call_id
        assert "开头" in current[-1].content and "结尾" in current[-1].content
        assert (
            tracer.usage.total_tokens == out.compaction_usage.total_tokens == (80 if older else 0)
        )
    assert len(llm.requests) == 1
    request = llm.requests[0]
    assert (
        estimate_context_tokens(list(request.messages), system_prompt=request.system_prompt) <= 4000
    )
    with pytest.raises(ContextBudgetError):
        await mgr.prepare_for_llm(
            [messages[0].to_dict()], system_prompt="系统" * 3000, tools=(), llm=llm
        )
    assert len(llm.requests) == 1


def test_dotenv_matches_health_and_client(tmp_path, monkeypatch, capsys):
    from creator_ops import doctor
    from creator_ops.api.main import _detect_orchestrator_and_llm
    from creator_ops.config import Settings
    from creator_ops.models import OpenAICompatibleChatClient, client

    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("CREATOR_OPS_LLM_MODEL", raising=False)
    for value in ("", "placeholder-for-config-test"):
        env = tmp_path / "settings.env"
        env.write_text(f"DEEPSEEK_API_KEY={value}\n", encoding="utf8")
        cfg = Settings(_env_file=env)  # pyright: ignore[reportCallIssue]
        monkeypatch.setattr(doctor, "get_settings", lambda cfg=cfg: cfg)
        monkeypatch.setattr(client, "get_settings", lambda cfg=cfg: cfg)
        assert doctor.check_langgraph() == bool(value)
        printed = capsys.readouterr().out
        assert ("[OK]" in printed) == bool(value)
        info = _detect_orchestrator_and_llm(cfg)[1]
        assert info["deepseek_key_configured"] == bool(value)
        if value:
            assert OpenAICompatibleChatClient(cfg.llm_model)._resolve_api_key() == value
            assert value not in printed + repr(cfg) + str(cfg.model_dump()) + str(info)


async def test_historical_arms_stop_before_writing_or_running(tmp_path):
    from evals import replay_m15, run_m14_paired, run_m15

    for runner in (run_m14_paired.run, run_m15.run):
        with pytest.raises(RuntimeError, match="Archived"):
            await runner(tmp_path / "archived", 1)
    with pytest.raises(RuntimeError, match="Archived"):
        await replay_m15.run(tmp_path / "archived")
    assert not (tmp_path / "archived").exists()


async def test_compound_citations_cannot_be_swapped(studio, monkeypatch):
    repo, pipe = studio
    question = "如何举报并删除评论？字幕文件能上传什么格式？"
    stub_retrieve(monkeypatch, pipe, (citation(16), citation(17)), True)
    ids = ["P1-C1", "P1-C2"]
    llm = MockChatClient(
        [
            search(question),
            submit(
                "platform_guide", "点击举报并删除。[P1-C2]字幕支持 VTT。[P1-C1]", citation_ids=ids
            ),
            submit(
                "platform_guide", "点击举报并删除。[P1-C1]字幕支持 VTT。[P1-C2]", citation_ids=ids
            ),
        ]
    )
    result = await CreatorAssistantService(repo, pipe, llm_client=llm).ask(
        question, creator_id=CREATOR
    )
    assert [item["rule"] for item in result.hook_blocks] == ["unsupported_cited_claim"]
    assert result.verification["outcome"] == "approved" and result.search_rounds == 1


async def test_hypothetical_and_account_follower_gaps_are_separate(studio):
    llm = MockChatClient(
        [
            evaluate(),
            submit("goal_assessment", "假设400粉，未达标，还差600人。当前账号粉丝400人。"),
            submit("goal_assessment", "假设400粉，未达标，还差600人。当前账号粉丝1,286人。"),
        ]
    )
    result = await CreatorAssistantService(*studio, llm_client=llm).ask(
        "假如只有400粉，创作激励还差多少粉丝？", creator_id=CREATOR
    )
    assert result.verification["outcome"] == "approved"
    assert "1,286" in result.answer_markdown and len(result.hook_blocks) == 1


async def test_interrupted_turn_cannot_enter_history(studio):
    llm = MockChatClient(
        [
            submit("clarification", "请给出作品名称。"),
            submit("goal_assessment", "本次未核验数据 912345 次播放。"),
            RuntimeError("provider interrupted"),
            submit("clarification", "请给出作品日期。"),
        ]
    )
    svc = CreatorAssistantService(*studio, llm_client=llm)
    await svc.ask("第一期呢", creator_id=CREATOR, session_id="resume")
    with pytest.raises(RuntimeError, match="interrupted"):
        await svc.ask("这轮要取消", creator_id=CREATOR, session_id="resume")
    await svc.ask("接着说", creator_id=CREATOR, session_id="resume")
    history = llm.requests[-1].messages
    assert [m.role for m in history] == ["user", "assistant", "user"]
    assert "第一期" in history[0].content and history[1].content == "请给出作品名称。"
    assert "912345" not in str(history) and "这轮要取消" not in str(history)


async def test_new_session_is_empty_and_kb_change_invalidates_history(studio):
    repo, pipe = studio
    llm = MockChatClient([submit("clarification", "请补充更多信息。")] * 4)
    svc = CreatorAssistantService(repo, pipe, llm_client=llm)
    await svc.ask("历史对话", creator_id=CREATOR, session_id="A")
    await svc.ask("另一位创作者", creator_id="cr_0002", session_id="A")
    await svc.ask("新对话", creator_id=CREATOR, session_id="B")
    with repo.conn:
        repo.conn.execute("UPDATE platform_kb_versions SET kb_version=kb_version+1")
    await svc.ask("变更后", creator_id=CREATOR, session_id="A")
    assert all(len(r.messages) == 1 for r in llm.requests)


async def test_impossible_input_budget_falls_back_before_provider(studio):
    llm = MockChatClient([])
    svc = CreatorAssistantService(*studio, llm_client=llm, context_token_budget=4000)
    result = await svc.ask("长问题" * 2000, creator_id=CREATOR)
    assert not llm.requests and result.used_fallback
    assert result.hook_blocks[0]["rule"] == "context_budget_exceeded"
