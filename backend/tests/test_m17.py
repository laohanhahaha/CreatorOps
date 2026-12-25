"""Regression tests for scoped cross-encoder rewrite and conditional submission in LangGraph."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from creator_ops.graphs import CreatorAssistantService
from creator_ops.models import MockChatClient, mock_tool_response
from creator_ops.retrieval import (
    check_conditional_answer,
    plan_search_step,
    suggest_collaborator_rewrite,
    verify_rewrite_support,
)
from tests.test_assistant_m9 import _setup_platform_env
from tests.test_m15 import SCOPE, citation

QUESTION = "剪辑助手同时能加四个吗？"
VARIANT = "团队里负责剪辑上传的协作者人数上限"


def test_single_scoped_retry_and_rerank_extra() -> None:
    first = plan_search_step(
        original_question=QUESTION,
        requested_query=VARIANT,
        requested_extras=[],
        locked_scope=SCOPE,
        search_rounds=0,
        max_search_rounds=3,
        first_scope=None,
        supported_refs=set(),
        has_any_citations=False,
        coverage_matrix=[],
        focused_parts=set(),
    )
    assert first.query == QUESTION and first.extras == (VARIANT,)

    new = plan_search_step(
        original_question=QUESTION,
        requested_query=QUESTION,
        requested_extras=[VARIANT],
        locked_scope=SCOPE,
        search_rounds=1,
        max_search_rounds=3,
        first_scope=first.scope,
        supported_refs=set(),
        has_any_citations=False,
        coverage_matrix=[{"part": QUESTION, "refs": []}],
        focused_parts=set(),
    )
    assert new.method == "rewrite" and new.query == VARIANT and new.scope == first.scope
    assert QUESTION in new.extras

    alternative = plan_search_step(
        original_question=QUESTION,
        requested_query="辅助剪辑软件任务并发数",
        requested_extras=[],
        locked_scope=SCOPE,
        search_rounds=1,
        max_search_rounds=3,
        first_scope=first.scope,
        supported_refs=set(),
        has_any_citations=False,
        coverage_matrix=[{"part": QUESTION, "refs": []}],
        focused_parts=set(),
    )
    assert alternative.query == suggest_collaborator_rewrite(QUESTION)
    assert "辅助剪辑软件任务并发数" in alternative.extras

    assert (
        plan_search_step(
            original_question="导出工具在哪里？",
            requested_query="导出工具在哪里",
            requested_extras=[],
            locked_scope=SCOPE,
            search_rounds=1,
            max_search_rounds=3,
            first_scope=first.scope,
            supported_refs=set(),
            has_any_citations=False,
            coverage_matrix=[{"part": "导出工具在哪里", "refs": []}],
            focused_parts=set(),
        ).method
        == "focus"
    )
    assert (
        plan_search_step(
            original_question=QUESTION,
            requested_query=VARIANT,
            requested_extras=[],
            locked_scope=replace(SCOPE, user_role="creator"),
            search_rounds=1,
            max_search_rounds=3,
            first_scope=first.scope,
            supported_refs=set(),
            has_any_citations=False,
            coverage_matrix=[{"part": QUESTION, "refs": []}],
            focused_parts=set(),
        ).method
        != "rewrite"
    )
    assert (
        plan_search_step(
            original_question=QUESTION,
            requested_query=VARIANT,
            requested_extras=[],
            locked_scope=SCOPE,
            search_rounds=1,
            max_search_rounds=3,
            first_scope=first.scope,
            supported_refs={"P1-C1"},
            has_any_citations=True,
            coverage_matrix=[{"part": QUESTION, "refs": ["P1-C1"]}],
            focused_parts=set(),
        ).method
        != "rewrite"
    )


@pytest.mark.parametrize(
    "text", ["数据助理可以授权几名？", "评论小编能邀请两位吗？", "剪辑帮手可以加几个？"]
)
def test_role_synonyms(text: str) -> None:
    assert "协作者" in (suggest_collaborator_rewrite(text) or "")


@pytest.mark.parametrize(
    "text",
    [
        "剪辑助手软件可以加几个？",
        "AI剪辑助手能加两个吗？",
        "评论助手可以添加几条评论？",
        "剪辑助手添加四个素材收费吗？",
        "剪辑助手邀请链接几小时过期？",
    ],
)
def test_no_role_alias(text: str) -> None:
    assert suggest_collaborator_rewrite(text) is None


def test_rule_must_cover_original_and_explicit_subject() -> None:
    doc = citation(21)
    assert verify_rewrite_support(QUESTION, doc)
    for text in [
        "剪辑助手这个 AI 工具能同时添加四个吗？",
        "邀请链接有效期几天？",
        "一台设备可以登几次？",
    ]:
        assert not verify_rewrite_support(text, doc)

    cits = {"P2-C1": doc}
    assert not check_conditional_answer(
        question=QUESTION,
        citation_ids=["P2-C1"],
        answer_markdown="如果你指的是剪辑助手，最多3名。",
        retrieved_citations=cits,
        rewrite_refs={"P2-C1"},
    )
    assert not check_conditional_answer(
        question=QUESTION,
        citation_ids=["P2-C2"],
        answer_markdown="若指团队协作者，最多3名。",
        retrieved_citations=cits,
        rewrite_refs={"P2-C1"},
    )
    assert check_conditional_answer(
        question=QUESTION,
        citation_ids=["P2-C1"],
        answer_markdown="如果你指的是团队协作者，最多3名。",
        retrieved_citations=cits,
        rewrite_refs={"P2-C1"},
    )


@pytest.mark.parametrize("mode", ["conditional", "clarify", "weak", "wrong_subject"])
async def test_rewrite_submission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    conn, repo, pipe, *_ = _setup_platform_env(tmp_path)
    try:
        question = QUESTION if mode != "wrong_subject" else "剪辑助手这个软件能加四个吗？"
        queries: list[str] = []
        original = pipe.retrieve

        def retrieve(query, **kwargs):
            queries.append(query)
            base = original(query, **kwargs)
            hit = query == VARIANT
            doc = replace(citation(21), rerank_score=0.08 if mode == "weak" else 0.93)
            return replace(base, citations=(doc,) if hit else (), has_sufficient_evidence=hit)

        monkeypatch.setattr(pipe, "retrieve", retrieve)
        # Single search_platform_knowledge call with VARIANT as agent query:
        # rag_subgraph executes Round 1 (original question) -> misses -> automatically runs Round 2 (rewrite=VARIANT)!
        calls = [
            mock_tool_response(("0", "search_platform_knowledge", {"query": VARIANT})),
        ]
        draft = dict(
            intent="platform_guide", answer_markdown="只能加 3 名。", citation_ids=["P2-C1"]
        )
        calls.append(mock_tool_response(("2", "submit_assistant_answer", draft)))
        if mode == "conditional":
            revised = dict(draft, answer_markdown="如果你指的是团队协作者，最多 3 名。[P2-C1]")
            calls.append(mock_tool_response(("3", "submit_assistant_answer", revised)))
        if mode == "clarify":
            revised = dict(
                intent="clarification", answer_markdown="最多 999 人。", entry_paths=["bad"]
            )
            calls.append(mock_tool_response(("3", "submit_assistant_answer", revised)))

        service = CreatorAssistantService(
            repo,
            pipe,
            llm_client=MockChatClient(calls),
        )
        result = await service.ask(question, creator_id="cr_0007")
        assert queries == [question, VARIANT] and not result.used_fallback
        assert result.retrieval_traces[1]["strategy"] == "rewrite"
        if mode in {"conditional", "clarify"}:
            assert [b["rule"] for b in result.hook_blocks] == ["rewrite_condition"]
        if mode == "conditional":
            assert result.citation_ids == ("P2-C1",) and result.answer_markdown.startswith("如果")
        elif mode == "clarify":
            assert "请确认" in result.answer_markdown and "999" not in result.answer_markdown
            assert not result.entry_paths and not result.citations
        else:
            assert "无法确认" in result.answer_markdown and not result.citations
    finally:
        conn.close()
