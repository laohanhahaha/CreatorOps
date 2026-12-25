"""Offline tests of LangGraph search planning, in-turn reuse, guarded premises, and API parity."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from creator_ops.api.main import create_app
from creator_ops.config import Settings
from creator_ops.guards import check_citations_and_rewrite, check_grounding_numbers_and_claims
from creator_ops.models import MockChatClient, mock_tool_response
from creator_ops.platform_kb import PLATFORM_KB_CORPUS, PlatformChunkFilter
from creator_ops.platform_kb.types import PlatformCitation
from creator_ops.retrieval import (
    assess_followers,
    check_redundant_search,
    compute_subquestion_coverage,
    deadline_error,
    follower_input,
    lock_search_scope,
    mentioned_refs,
    normalize,
    plan_search_step,
    time_condition,
    violation,
)
from tests.test_platform_kb_m8 import _FakeEmbedder, _FakeReranker, _InMemoryPlatformVectorStore
from tests.test_stream_m11 import _parse_sse

SCOPE = PlatformChunkFilter(
    category="monetization",
    client_platform="web",
    client_version="4.12.0",
    user_role="verified_creator",
    effective_on="2026-12-18",
)


def citation(idx: int) -> PlatformCitation:
    d = PLATFORM_KB_CORPUS[idx]
    return PlatformCitation(
        "c",
        "child",
        "parent",
        d.doc_id,
        d.title,
        d.category,
        d.source_type,
        d.status,
        "",
        d.client_platform,
        d.min_client_version,
        d.max_client_version,
        d.user_role,
        d.effective_from,
        d.effective_to,
        d.entry_path,
        d.deep_link,
        d.rule_ref,
        d.content,
        d.content,
        1.0,
        1,
        1,
        0.02,
        0.95,
        0.95,
    )


def test_fusion_and_last_chance_original_query() -> None:
    question = "删稿后怎么扣播放？"
    locked = lock_search_scope(
        question,
        replace(
            SCOPE,
            user_role="partner",
            effective_on="2025-07-01",
            client_platform="all",
            client_version="9.9.0",
            include_superseded_for_history=True,
        ),
        trusted_platform="web",
        trusted_version="4.12.0",
        trusted_role="verified_creator",
        trusted_date="2026-12-18",
    )
    first = plan_search_step(
        original_question=question,
        requested_query="模型改写",
        requested_extras=["补充", "补充"],
        locked_scope=locked,
        search_rounds=0,
        max_search_rounds=3,
        first_scope=None,
        supported_refs=set(),
        has_any_citations=False,
        coverage_matrix=[],
        focused_parts=set(),
    )
    assert first.method == "fusion"
    assert first.query == question
    assert first.extras == ("模型改写", "补充")
    assert first.scope == replace(SCOPE, category=None)

    last = plan_search_step(
        original_question=question,
        requested_query="模型改写",
        requested_extras=[],
        locked_scope=locked,
        search_rounds=2,
        max_search_rounds=3,
        first_scope=first.scope,
        supported_refs=set(),
        has_any_citations=True,
        coverage_matrix=[{"part": question, "refs": ["P1-C1"]}],
        focused_parts=set(),
    )
    assert last.method == "original"
    assert last.scope == replace(SCOPE, category=None)
    assert last.query == question


def test_dated_historical_rules_do_not_depend_on_model_setting_a_history_flag():
    def scoped(q):
        return lock_search_scope(
            q, replace(SCOPE, effective_on="2026-06-30"), trusted_date="2026-06-30",
            trusted_platform="web", trusted_version="4.12.0", trusted_role="creator",
        )

    assert scoped("按2026-06-30生效的历史规则，门槛是多少？").include_superseded_for_history
    assert not scoped("我历史作品的现行激励标准是什么？").include_superseded_for_history
    assert not scoped("2026-06-30 的总播放量是多少？").include_superseded_for_history


def test_explicit_device_date_but_never_elevate_role() -> None:
    q = "我问安卓 4.10.2 在 2026-02-01 的旧版规则"
    f = replace(
        SCOPE,
        user_role="partner",
        effective_on="2026-02-01",
        client_platform="android",
        client_version="4.10.2",
        include_superseded_for_history=True,
    )
    locked = lock_search_scope(
        q,
        f,
        trusted_platform="web",
        trusted_version="4.12.0",
        trusted_role="verified_creator",
        trusted_date="2026-12-18",
    )
    assert locked == replace(f, user_role="verified_creator")
    assert (
        lock_search_scope(
            q,
            replace(f, client_platform="all", client_version="4.11.0", effective_on="2025-04-01"),
            trusted_platform="web",
            trusted_version="4.12.0",
            trusted_role="verified_creator",
            trusted_date="2026-12-18",
        ).client_platform
        == "web"
    )
    assert (
        lock_search_scope(
            q,
            replace(f, user_role="creator"),
            trusted_platform="web",
            trusted_version="4.12.0",
            trusted_role="verified_creator",
            trusted_date="2026-12-18",
        ).user_role
        == "creator"
    )


def test_focus_uncovered_part_and_reuse_same_scope_only() -> None:
    q = "如何举报并删除评论？字幕文件能上传什么格式？"
    first = plan_search_step(
        original_question=q,
        requested_query="操作",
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
    assert first.extras == ("如何举报并删除评论", "字幕文件能上传什么格式")
    cits = {"P1-C1": citation(16)}
    prior = {first.key: ["P1-C1"]}
    cov = compute_subquestion_coverage(q, cits)
    assert check_redundant_search(
        first,
        prior_searches=prior,
        search_rounds=1,
        last_new_parents=1,
        coverage_matrix=cov,
        supported_refs=set(),
    ) == ("reuse_search", ["P1-C1"])
    assert (
        check_redundant_search(
            replace(first, scope=SCOPE),
            prior_searches=prior,
            search_rounds=1,
            last_new_parents=1,
            coverage_matrix=cov,
            supported_refs=set(),
        )
        is None
    )
    assert not cov[1]["refs"]
    focus = plan_search_step(
        original_question=q,
        requested_query="评论",
        requested_extras=[],
        locked_scope=SCOPE,
        search_rounds=1,
        max_search_rounds=3,
        first_scope=first.scope,
        supported_refs={"P1-C1"},
        has_any_citations=True,
        coverage_matrix=cov,
        focused_parts=set(),
    )
    assert focus.method == "focus" and focus.query == "字幕文件能上传什么格式"


def test_no_gain_requires_coverage_and_passed_evidence() -> None:
    q = "如何举报并删除评论？"
    first = plan_search_step(
        original_question=q,
        requested_query="评论",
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
    cits = {"P1-C1": citation(16)}
    prior = {first.key: ["P1-C1"]}
    cov = compute_subquestion_coverage(q, cits)
    last = plan_search_step(
        original_question=q,
        requested_query="另一个改写",
        requested_extras=[],
        locked_scope=SCOPE,
        search_rounds=2,
        max_search_rounds=3,
        first_scope=first.scope,
        supported_refs=set(),
        has_any_citations=True,
        coverage_matrix=cov,
        focused_parts=set(),
    )
    assert (
        check_redundant_search(
            last,
            prior_searches=prior,
            search_rounds=2,
            last_new_parents=0,
            coverage_matrix=cov,
            supported_refs=set(),
        )
        is None
    )
    assert check_redundant_search(
        last,
        prior_searches=prior,
        search_rounds=2,
        last_new_parents=0,
        coverage_matrix=cov,
        supported_refs={"P1-C1"},
    ) == ("no_gain_stop", ["P1-C1"])
    assert (
        check_redundant_search(
            last,
            prior_searches=prior,
            search_rounds=2,
            last_new_parents=1,
            coverage_matrix=cov,
            supported_refs={"P1-C1"},
        )
        is None
    )


@pytest.mark.parametrize(
    ("query", "value"),
    [
        ("粉丝只有四百能开封面实验吗？", 400),
        ("假如粉丝有四百五十，还差多少？", 450),
        ("现在是1.2万粉", 12000),
        ("粉丝数为9,800人", 9800),
        ("还差400粉", None),
        ("涨了200粉", None),
        ("新增2,000个粉丝", None),
        ("粉丝30天的趋势", None),
        ("我有400粉或500粉", None),
        ("超过500粉", None),
    ],
)
def test_follower_premise(query: str, value: int | None) -> None:
    assert follower_input(query) == value
    assert normalize("满足这一项") == "满足这一项"


def test_hypothetical_not_overwritten_by_real_profile() -> None:
    data = {"criteria": [dict(metric="follower_count", actual=8950, threshold=500, op=">=")]}
    q = "假如粉丝只有四百，还差多少？"
    p = assess_followers(q, data)
    assert p and not p.passed and p.gap == 100 and data["criteria"][0]["actual"] == 8950
    assert violation(p, "当前账号粉丝8,950人，满足条件。", q)
    assert violation(p, "400 粉未达标，还差 90 人。", q)
    assert violation(p, "400 粉不满足，还差100人。现在账号8,950人达标。", q) is None
    equal = assess_followers("有500粉时呢？", data)
    assert equal and equal.passed and equal.gap == 0
    assert violation(equal, "500人不达标。", "")
    assert violation(equal, "500人达到门槛。", "") is None


@pytest.mark.parametrize(("minutes", "ok"), [(29, False), (30, False), (31, True)])
def test_strict_schedule_boundary_from_cited_text(minutes: int, ok: bool) -> None:
    q = f"定时还剩{minutes}分钟，能取消吗？"
    refs = [citation(4)]
    p = time_condition(q, refs)
    assert p and p.passed == ok
    assert not time_condition(q, [citation(16)])
    assert p.gap is None and "还差" not in p.explain()
    assert (violation(p, f"{minutes}分钟可以取消。", q) is None) == ok
    assert violation(p, f"剩{minutes}分钟不能取消，还差1分钟。", q)
    if ok:
        assert violation(p, "## 不能取消了\n还剩31分钟，可以取消。", q)
    assert bool(violation(p, f"剩{minutes}分钟不能取消。", q)) == ok
    assert deadline_error(q, "剩余30分钟以上就能取消", refs)
    assert not deadline_error(q, "必须超过30分钟才可以取消", refs)


def test_verifier_disallows_unsubmitted_inline_references_and_wrong_time() -> None:
    q = "网页定时还剩30分钟，允许取消吗？"
    cits = {"P1-C1": citation(4)}
    assert mentioned_refs("原文[P1-C1]、P1-C1、P2-C1") == ["P1-C1", "P2-C1"]
    for answer, rule in [
        ("30分钟不可以取消[P2-C1]", "inline_reference_mismatch"),
        ("30分钟可以取消", "time_condition"),
        ("30分钟不能取消[P1-C1]", None),
    ]:
        sub = dict(intent="platform_guide", answer_markdown=answer, citation_ids=["P1-C1"])
        issues = check_citations_and_rewrite(
            question=q,
            submission=sub,
            citations_map=cits,
            supported_refs={"P1-C1"},
            rewrite_refs=set(),
        )
        if not issues:
            issues = check_grounding_numbers_and_claims(
                question=q,
                submission=sub,
                citations_map=cits,
                eligibility_assessments=[],
                verified_numbers=set(),
            )
        if rule:
            assert issues and issues[0]["rule"] == rule
        else:
            assert not issues


def test_api_and_sse_share_unified_langgraph_workflow(tmp_path: Path) -> None:
    question = "怎么移除一个已经关注我的粉丝？"
    llm = MockChatClient(
        [
            mock_tool_response(
                (
                    "a1",
                    "search_platform_knowledge",
                    {"query": "移除粉丝", "category": "follower_comment"},
                )
            ),
            mock_tool_response(
                (
                    "a2",
                    "submit_assistant_answer",
                    {
                        "intent": "platform_guide",
                        "answer_markdown": "点击主页右上角菜单移除粉丝。[P1-C1]",
                        "citation_ids": ["P1-C1"],
                    },
                )
            ),
        ]
        * 2
    )
    cfg = Settings(
        sqlite_path=tmp_path / "api_m15.sqlite",
        milvus_uri="http://127.0.0.1:19599",
    )
    app = create_app(
        cfg,
        platform_vector_store=_InMemoryPlatformVectorStore(),
        embedder=_FakeEmbedder(),
        reranker=_FakeReranker(),
        llm_client=llm,
        enable_dynamic_batching=False,
    )
    with TestClient(app) as client:
        assert client.post(
            "/api/platform/seed", json=dict(reset=True, creators=15, videos=340, days=90)
        ).is_success
        assert client.post(
            "/api/platform/kb/seed", json=dict(reset=True, use_vectors=True)
        ).is_success
        args = dict(question=question, creator_id="cr_0007")
        regular = client.post("/api/assistant/ask", json=args).json()
        stream = client.post("/api/assistant/stream", json=args)
        sse = next(data for event, data in _parse_sse(stream.text) if event == "result")
        for body in (regular, sse):
            assert not body["used_fallback"]
            assert body["search_rounds"] == 1
            trace = body["retrieval_traces"][0]
            assert trace["query"] == question and trace["strategy"] == "fusion"
            assert trace["extra_queries"] == ["移除粉丝"]
            assert body["citation_ids"] == ["P1-C1"]


def test_deadline_guard_distinguishes_rule_from_scenario() -> None:
    refs = [citation(4)]
    q = "网页定时还剩30分钟可以取消吗？"
    p = time_condition(q, refs)
    assert p is not None
    assert not violation(p, "超过30分钟可以取消。你还剩30分钟，不能取消。", q)
    assert violation(p, "不能取消了。还剩30分钟可以取消。", q)
    assert time_condition("定时还剩30分钟01秒，允许取消吗？", refs) is None
    assert time_condition("预约还剩1小时30分钟，允许改期吗？", refs) is None
    q = "网页定时还剩29分钟允许取消吗？"
    p = time_condition(q, refs)
    assert p and not violation(p, "## 不能再撤销了\n仅剩29分钟，已越过了操作时间。", q)
