"""M16 guards must not equate a missing record with an explicit prohibition."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from creator_ops.graphs import CreatorAssistantService, get_verification_subgraph
from creator_ops.memory import ContextManager
from creator_ops.models import MockChatClient, mock_tool_response
from creator_ops.observability import GraphTraceRecorder
from creator_ops.platform_kb.evidence import evidence_gaps
from creator_ops.retrieval import (
    check_field_gap,
    check_partial_answer_error,
    detect_partial_gaps,
    detect_single_evidence_gap,
)
from creator_ops.skills import discover_platform_skills
from creator_ops.state import StudioRuntimeContext, serialize_citation
from evals.m16_cases import challenge_cases
from tests.test_assistant_m9 import _setup_platform_env
from tests.test_m15 import citation


def test_probes() -> None:
    probes = challenge_cases()
    assert len(probes) == 20
    assert sum(bool(p["expected"]) for p in probes) == 12
    assert sum(p["group"] == "partial" for p in probes) == 4


@pytest.mark.parametrize(
    ("question", "text", "missing"),
    [
        ("人工恢复几次？", "同一视频只能替换1次。", True),
        ("允许手动恢复播放量几次？", "手动恢复播放量，每天可替换1次。", True),
        ("人工恢复几次？", "人工恢复最多允许2次。", False),
        ("人工恢复几次？", "不支持人工恢复。", False),
        ("最多替换几次？", "同一稿件最多替换 1 次。", False),
        ("邀请链接几小时失效？", "邀请链接过期请重发。审核需要2小时。", True),
        ("最多添加几名协作者？", "可添加最多 3 名协作者。", False),
        ("附件限多少MB？", "封面不得超过1 MB。", True),
        ("附件限多少MB？", "证明材料需小于4 MB。", False),
    ],
)
def test_operation_and_unit(question: str, text: str, missing: bool) -> None:
    c = replace(citation(9), parent_content=text)
    assert bool(check_field_gap(question, [c])) == missing


@pytest.mark.parametrize(
    ("question", "unrelated", "relevant"),
    [
        ("缴纳保证金的最低金额是多少？", "单次最低提现金额为100元。", "保证金最低金额为200元。"),
        ("实名被拒后需要冷却几个小时才能重新提交？", "实名审核需2小时，每日最多重新提交5次。", "重新提交前有12小时冷却期。"),
    ],
)
def test_same_subject_and_unit_are_required_for_boundary_evidence(question, unrelated, relevant):
    wrong = replace(citation(9), parent_content=unrelated)
    right = replace(wrong, parent_content=relevant)
    assert evidence_gaps(question, [wrong])
    assert check_field_gap(question, [wrong])
    assert not evidence_gaps(question, [right])
    assert not check_field_gap(question, [right])


async def test_submit_after_check_omits_model_claim_and_untrusted_fields(tmp_path: Path) -> None:
    conn, repo, pipe, *_ = _setup_platform_env(tmp_path)
    try:
        ctx = StudioRuntimeContext(
            creator_id="demo",
            creator_name="测试",
            client_platform="web",
            client_version="4.12.0",
            user_role="verified_creator",
            as_of_date="2026-12-18",
            repo=repo,
            pipeline=pipe,
            llm=MockChatClient([]),
            skills=discover_platform_skills(),
            tracer=GraphTraceRecorder(),
            context_manager=ContextManager(),
        )
        ver_graph = get_verification_subgraph()
        submission = dict(
            intent="platform_guide",
            answer_markdown="无法确认，肯定不能申请恢复。",
            citation_ids=["P1-C1"],
            rule_ids=["bogus"],
            entry_paths=["bad"],
            follow_up_suggestions=["bad"],
        )
        # Round 1: must request targeted recheck before abstaining
        out1 = await ver_graph.ainvoke(
            {
                "question": "人工恢复播放数据允许几次？",
                "submission": submission,
                "retrieved_citations": {"P1-C1": serialize_citation(citation(9))},
                "supported_refs": ["P1-C1"],
                "rewrite_refs": [],
                "retrieval_traces": [{}],
                "search_rounds": 1,
                "max_search_rounds": 3,
                "eligibility_assessments": [],
                "diagnosis_reports": [],
                "charts": [],
                "analytics_counters": {},
                "verified_numbers": [],
            },
            context=ctx,
        )
        assert not out1["verdict"]["passed"]
        assert out1["verdict"]["violations"][0]["rule"] == "verify_missing_field"

        # Round 2: deterministic scoped abstention discarding hallucinated claims/fields
        out2 = await ver_graph.ainvoke(
            {
                "question": "人工恢复播放数据允许几次？",
                "submission": submission,
                "retrieved_citations": {"P1-C1": serialize_citation(citation(9))},
                "supported_refs": ["P1-C1"],
                "rewrite_refs": [],
                "retrieval_traces": [{}, {}],
                "search_rounds": 2,
                "max_search_rounds": 3,
                "eligibility_assessments": [],
                "diagnosis_reports": [],
                "charts": [],
                "analytics_counters": {},
                "verified_numbers": [],
            },
            context=ctx,
        )
        v2 = out2["verdict"]
        assert v2["passed"] and v2["outcome"] == "scoped_abstain"
        assert v2["abstention"]["reason"] == "missing_field"
        sanitized = v2["sanitized_submission"]
        assert "无法确认人工恢复次数" in sanitized["answer_markdown"]
        assert "不能申请" not in sanitized["answer_markdown"]
        assert not (
            sanitized["citation_ids"]
            or sanitized["entry_paths"]
            or sanitized["rule_ids"]
            or sanitized["follow_up_suggestions"]
        )

        # Fabricated citation ID is still blocked before abstention!
        out_bad = await ver_graph.ainvoke(
            {
                "question": "人工恢复播放数据允许几次？",
                "submission": {**submission, "citation_ids": ["P9-C1"]},
                "retrieved_citations": {"P1-C1": serialize_citation(citation(9))},
                "supported_refs": ["P1-C1"],
                "rewrite_refs": [],
                "retrieval_traces": [{}, {}],
                "search_rounds": 2,
                "max_search_rounds": 3,
                "eligibility_assessments": [],
                "diagnosis_reports": [],
                "charts": [],
                "analytics_counters": {},
                "verified_numbers": [],
            },
            context=ctx,
        )
        assert not out_bad["verdict"]["passed"]
        assert out_bad["verdict"]["violations"][0]["rule"] == "fabricated_citation_id"
    finally:
        conn.close()


def test_mixed_question_preserves_known_part() -> None:
    q = "同一稿件能替换几次？人工恢复限几次？"
    cits = {"P1-C1": citation(9)}
    assert (
        detect_single_evidence_gap(
            question=q,
            retrieved_citations=cits,
            supported_refs={"P1-C1"},
            has_retrieval_traces=True,
            has_domain_outputs=False,
        )
        is None
    )
    gaps = detect_partial_gaps(q, cits.values(), has_retrieval_traces=True)
    assert len(gaps) == 1
    assert not check_partial_answer_error(gaps, "可替换1次。人工恢复次数无法确认。")
    assert check_partial_answer_error(gaps, "可替换1次。人工恢复次数无法确认，但人工恢复最多1次。")
    assert check_partial_answer_error(gaps, "可替换1次。")


async def test_empty_retrieval_abstains_after_recheck_and_streams(tmp_path: Path) -> None:
    conn, repo, pipe, *_ = _setup_platform_env(tmp_path)
    try:
        question = "在哪里可以修改未公开功能的设置？"
        # With LangGraph rag_subgraph auto_rag_followup=True, a single search call runs Round 1 +
        # focused Round 2 automatically within the subgraph, saving an extra LLM roundtrip!
        calls = [
            mock_tool_response(("0", "search_platform_knowledge", {"query": question})),
            mock_tool_response(
                (
                    "1",
                    "submit_assistant_answer",
                    {"intent": "platform_guide", "answer_markdown": "查了2次，入口在首页。"},
                )
            ),
        ]
        service = CreatorAssistantService(
            repo,
            pipe,
            llm_client=MockChatClient(calls * 2),
        )
        original = pipe.retrieve

        def empty(*args, **kwargs):
            return replace(original(*args, **kwargs), citations=(), has_sufficient_evidence=False)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(pipe, "retrieve", empty)
            result = await service.ask(question, creator_id="cr_0007")
            streamed = [
                event["data"]
                async for event in service.ask_stream(question, creator_id="cr_0007")
                if event["event"] == "result"
            ]
        assert streamed[0]["answer_markdown"] == result.answer_markdown
        assert not result.used_fallback and result.search_rounds == 2 and not result.citations
        assert "无法确认" in result.answer_markdown and "首页" not in result.answer_markdown
        assert result.tool_events[-1]["abstention"]["reason"] == "no_candidates"
    finally:
        conn.close()
