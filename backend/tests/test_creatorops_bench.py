"""Offline regressions for the benchmark, correction paths and strict accounting."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from contextlib import closing
from typing import Any

import pytest

from creator_ops.data_sources import KuaiRecRepository
from creator_ops.graphs import CreatorAssistantService
from creator_ops.guards.citation_claims import check_cited_claims
from creator_ops.guards.data_evidence_claims import check_data_evidence_claims
from creator_ops.models import ChatMessage, LLMRequest, MockChatClient, mock_tool_response
from creator_ops.nodes.eligibility_nodes import current_account_submission
from creator_ops.platform import PlatformRepository
from creator_ops.platform_kb import PlatformChunkFilter, PlatformRAGPipeline
from evals.creatorops_bench import verification
from evals.creatorops_bench.judge import hybrid, parse
from evals.creatorops_bench.live import Recorder, schedule
from evals.creatorops_bench.offline import component, confusion
from evals.creatorops_bench.recovery import replay
from evals.creatorops_bench.reference import gold
from evals.creatorops_bench.report import pair, reliable, summarize
from evals.creatorops_bench.runtime import DBS, Row, allowed, cases, readonly
from evals.creatorops_bench.scoring import (
    clean,
    exact_number,
    score_session,
    selected_ids,
    signed_value,
    supported,
)

local_data = pytest.mark.skipif(
    not all(p.exists() for p in DBS), reason="Local CreatorOps snapshots unavailable"
)


def test_dataset_is_frozen_and_schedule_is_paired():
    tasks = cases()
    assert len(tasks) == len({c["id"] for c in tasks}) == 100
    assert Counter(c["id"][0] for c in tasks) == {
        "K": 20,
        "Q": 15,
        "D": 15,
        "A": 20,
        "M": 10,
        "B": 10,
        "C": 10,
    }
    assert len({(c["creator"], tuple(t["q"] for t in c["turns"])) for c in tasks}) == 100
    assert sum(len(c["turns"]) for c in tasks) == 120
    jobs = schedule(tasks, "subset", True)
    assert len(jobs) == len({(c["id"], v, a) for c, v, a in jobs}) == 158
    assert Counter(v for _, v, _ in jobs) == {"full": 124, "fixed": 20, "single": 14}
    assert [v for c, v, _a in jobs if c["id"] == "C02"] == ["single", "full"]


def test_dense_governance_is_applied_before_ranking():
    row = dict(
        status="current",
        category="public",
        source_type="guide",
        client_platform="android",
        min_version_code=4010000,
        max_version_code=4012000,
        user_role="verified_creator",
        effective_from_int=20260401,
        effective_to_int=20261218,
    )
    f = PlatformChunkFilter(
        client_platform="android",
        client_version="4.12",
        user_role="partner",
        effective_on="2026-12-18",
        categories=("public",),
        source_types=("guide",),
    )
    assert allowed(row, f)
    for k, v in {
        "status": "superseded",
        "client_platform": "web",
        "max_version_code": 4000000,
        "effective_to_int": 20261217,
        "user_role": "admin",
        "source_type": "other",
        "category": "internal",
    }.items():
        assert not allowed({**row, k: v}, f)


@pytest.mark.parametrize(
    ("answer", "valid"),
    [
        ("每千次播放新增关注下降29.45%", True),
        ("每千次播放新增关注增长29.45%", False),
        ("每千次播放新增关注下降5.50%", False),
        ("每千次播放新增关注下降29.45个百分点", False),
        ("千播涨粉−29.45％", True),
        ("千播涨粉29.45%", False),
        ("千播涨粉上升-29.45%", False),
    ],
)
def test_sign_population_and_unit(answer, valid):
    assert signed_value(clean(answer), -29.453927, percent=True, label="千播|千次播放") is valid


def test_eligibility_binding_and_evidence_selection():
    assert exact_number(clean("需求缺口 23,568 次"), 23568, "次", "播放", marker="缺口")
    for invalid in ["有效播放还差76432次", "有效播放为76432人", "播放量为176432次"]:
        assert not exact_number(invalid, 76432, "次", "播放")
    submission = {"name": "submit_assistant_answer", "params": {"evidence_ids": ["E2"]}}
    r = {
        "requests": [{"calls": [submission]}],
        "answer_markdown": "[E1]",
        "data_evidences": [{"evidence_id": "E1"}, {"evidence_id": "E2"}],
    }
    assert not selected_ids(r)
    assert selected_ids({**r, "answer_markdown": "[E2]"}) == {"E2"}
    assert not selected_ids({**r, "answer_markdown": "[E2][E5]"})


def test_scope_check_cannot_be_rescued_by_correct_value():
    t = {"metric": "plays", "exclude": ["9"]}
    ref = {"current": dict(start_date="2020-08-16", end_date="2020-08-29", value=120, videos=5)}
    s = dict(
        scope="creator",
        creator_id="author",
        excluded_video_ids=["9"],
        totals={"plays": 120},
        sample_videos=5,
    )
    ev = dict(data_source="kuairec_real", summary=s, time_range=ref["current"])
    assert supported([ev], "author", t, ref)
    for change in [
        {"scope": "public_benchmark"},
        {"creator_id": "other"},
        {"excluded_video_ids": []},
        {"sample_videos": 6},
    ]:
        assert not supported([{**ev, "summary": {**s, **change}}], "author", t, ref)


def test_no_success_credit_for_missing_turn():
    r = {"id": "M01", "variant": "full", "session": "s1", "attempt": 1, "turns": []}
    with closing(sqlite3.connect(":memory:")) as db:
        assert not score_session({"turns": [{"q": "q"}]}, [{}], r, db)["passed"]


def test_stability_is_not_best_of_three():
    examples = [
        dict(id="a", attempt=i, variant="full", passed=i == 1, session=str(i)) for i in range(1, 4)
    ]
    data = reliable(examples)
    assert data["pass@3"]["rate"] == 1 and data["pass^3"]["rate"] == 0
    assert reliable(examples[:2])["pass^3"]["rate"] is None
    with pytest.raises(ValueError):
        reliable([*examples, examples[0]])
    with pytest.raises(ValueError):
        reliable([examples[0], {**examples[1], "session": "1"}])


def test_counts_failures_in_cost_and_ignores_unpaired_rows():
    r: Row = dict(
        id="a",
        attempt=1,
        variant="full",
        passed=False,
        hybrid=False,
        turns=[],
        checks=[],
        elapsed_ms=100,
        followup=True,
        usage=dict(
            cost_usd=0.2, total_tokens=6, input_tokens=4, output_tokens=2, cache_read_tokens=1
        ),
    )
    good = {**r, "passed": True, "hybrid": True, "id": "b"}
    assert summarize([r])["usd_per_success"] is None
    assert summarize([r, good])["usd_per_success"] == 0.4
    diff = pair([r, good, {**good, "passed": False, "variant": "single"}], "single")
    assert diff["wins"] == ["b"] and diff["n"] == 1 and diff["exact_mcnemar_p"] == 1


def test_rubric_never_overrides_a_veto():
    high = {"scores": parse('{"action":4,"limits":4,"explanation":4,"reason":"好"}')}
    assert hybrid(False, True, high) is False
    assert hybrid(True, True, high) is True
    assert hybrid(True, True, None) is None
    with pytest.raises(ValueError):
        parse('{"action":true,"limits":4,"explanation":4,"reason":"好"}')


async def test_recorder_never_writes_draft_or_prompt():
    draft = mock_tool_response(
        (
            "t",
            "submit_assistant_answer",
            {"answer_markdown": "private draft", "evidence_ids": ["E2"]},
        )
    )
    recorder = Recorder(MockChatClient([draft]))
    await recorder.complete(
        LLMRequest(
            model=recorder.model,
            system_prompt="private prompt",
            messages=(ChatMessage("user", "private question"),),
        )
    )
    assert "private" not in json.dumps(recorder.calls)
    assert recorder.calls[0]["calls"][0]["params"] == {"evidence_ids": ["E2"]}


def test_bound_changes_use_local_citation_and_handle_disclaimers():
    def ev(i, pct):
        return dict(
            evidence_id=i,
            data_source="kuairec_real",
            summary={
                "comparison": {"metric_changes": {"follows_per_1000_plays": {"delta_pct": pct}}}
            },
        )

    def check(text: str):
        return {
            e["rule"]
            for e in check_data_evidence_claims(
                question="",
                submission={"answer_markdown": text, "evidence_ids": ["E1", "E2"]},
                data_evidences=[ev("E1", 16.23), ev("E2", -4.11)],
                hypotheses=[],
                has_kb_citations=False,
                verified_numbers=set(),
                active_data_source="kuairec_real",
            )
        }

    assert not check("千播涨粉上涨16.23% [E1]。千播涨粉下降4.11% [E2]。不代表当前实时运营数据。")
    assert "follow_change_mismatch" in check("千播涨粉下降4.11% [E1]。")
    assert "follow_change_mismatch" in check("千播涨粉下降4.12% [E2]。")
    assert "historical_data_as_realtime" in check("不代表当前实时数据。这是当前实时数据。")
    assert check_cited_claims({"answer_markdown": "「2.3 → 1.1」"}, {}, check_limits=False) is None
    assert check_cited_claims({"answer_markdown": "「我的 → 设置」"}, {}, check_limits=False)


@local_data
def test_independent_sql_and_read_only_snapshots():
    refs = gold()
    assert sum(bool(r) for turns in refs.values() for r in turns) == 82
    assert refs["Q01"][0]["criteria"]["rolling_30d_valid_views"]["gap"] == 23568
    assert refs["Q03"][0]["criteria"]["active_high_violations_90d"]["gap"] == 1
    assert round(refs["M01"][0]["delta_pct"], 2) == -5.50
    assert round(refs["M01"][1]["delta_pct"], 2) == -29.45
    assert round(refs["A01"][0]["mix"], 3) == -1.238
    with closing(readonly(0)) as db, pytest.raises(sqlite3.OperationalError):
        db.execute("CREATE TABLE should_not_exist(id INTEGER)")


@local_data
async def test_verification_and_scope_replays():
    with closing(readonly(0)) as p, closing(readonly(1)) as k:
        result = await verification.run(p, k)
    items = result["first_submissions"]
    assert confusion(items, verify=False)["missed"] == 4
    assert confusion(items, verify=True)["correct"] == 8
    for group in result["context_branches"]:
        assert all(t["scope_matches"] for t in group["turns"])
        assert group["turns"][2]["stale_exclusion_in_turn_3_prompt"] is False


@local_data
async def test_exact_changes_before_rounding_and_controlled_drilldown():
    refs = gold()
    with closing(readonly(0)) as p, closing(readonly(1)) as k:
        tasks = {c["id"]: c for c in cases()}
        assert round(refs["A15"][0]["delta_pct"], 2) == 0.04
        assert (await component(p, k, tasks["A15"], refs["A15"][0], 1))["period_ok"]
        fixed, dynamic = [
            await component(p, k, tasks["A01"], refs["A01"][0], cap) for cap in (1, 3)
        ]
        assert fixed["plans"][0] == dynamic["plans"][0]
        assert fixed["category_ok"] is False and dynamic["category_ok"] is True


@local_data
async def test_recovery_with_fresh_verification_is_not_a_generic_success():
    rows = await replay()
    assert len(rows) == 17
    for r in rows:
        assert r["stream_safe"] and r["verdicts"][:3] == ["revise"] * 3
        if r["id"].startswith("Q"):
            assert r["passed"] and r["recovered"] and r["verdicts"][3:] == ["approved"]
        else:
            assert not r["recovered"] and not r["passed"]


@local_data
def test_current_account_recovery_rejects_other_tasks():
    with closing(readonly(0)) as p, closing(readonly(1)) as k:
        svc = CreatorAssistantService(
            PlatformRepository(p),
            PlatformRAGPipeline(p),
            kuairec_repo=KuaiRecRepository(k),
            llm_client=MockChatClient([]),
        )
        ctx, _, _ = svc._prepare_runtime(
            "我是否满足创作激励资格", creator_id="cr_0001", as_of_date="2026-12-18"
        )
        data: dict[str, Any] = dict(
            creator_id=ctx.creator_id,
            as_of_date=ctx.as_of_date,
            rule_id="creator_incentive_v2",
            rule_status="current",
            criteria=[{}],
        )
        for q in [
            "假设我只有400粉，创作激励还差多少？",
            "我和其他账号是否满足创作激励资格？",
            "我同时满足创作激励和商单吗？",
            "我符合创作激励资格吗，补发历史播放吗？",
            "我何时满足创作激励？",
        ]:
            assert current_account_submission(q, [data], ctx) is None
        for mismatch in [
            {"creator_id": "cr_0012"},
            {"rule_status": "superseded"},
            {"rule_id": "brand_collab_v1"},
            {"as_of_date": "2025-01-01"},
        ]:
            assert (
                current_account_submission("我满足创作激励资格吗？", [{**data, **mismatch}], ctx)
                is None
            )
