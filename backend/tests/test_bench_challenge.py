"""Exercise pair accounting, diagnosis payloads and the local scope of numerical claims."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from contextlib import closing
from pathlib import Path

import pytest

from creator_ops.guards.data_evidence_claims import check_data_evidence_claims
from creator_ops.guards.period_claims import period_issues
from creator_ops.platform_kb import PlatformRAGPipeline
from evals.creatorops_bench import component_sweep, live, projection
from evals.creatorops_bench.archive_pairs import perturb
from evals.creatorops_bench.challenge import paired, read_pairs, summarize
from evals.creatorops_bench.challenge_set import FAMILIES, METRICS, ROOT
from evals.creatorops_bench.reference import gold
from evals.creatorops_bench.report import route_counts
from evals.creatorops_bench.runtime import DBS, Row, cases, readonly

local_data = pytest.mark.skipif(
    not all(p.exists() for p in DBS), reason="Local snapshots unavailable"
)


def _evidence(plays: float, excluded: bool = False) -> Row:
    return {
        "summary": {
            "sample_videos": 9,
            "excluded_video_ids": ["1"] if excluded else [],
            "comparison": {
                "metric_changes": {
                    "like_rate": dict(delta_pct=8.42, delta_pp=0.8),
                    "new_follows": dict(delta_pct=-9.15, delta_pp=None),
                    "plays": dict(delta_pct=plays, delta_pp=None),
                }
            },
        }
    }


@pytest.mark.parametrize(
    ("sentence", "rule"),
    [
        ("播放量下降 5.48% [E1]。", ""),
        ("播放量增长 5.48% [E1]。", "period_change_mismatch"),
        ("总播放量环比下降了5.49% [E1]。", "period_change_mismatch"),
        ("播放量变化 −5.48个百分点 [E1]。", "period_change_mismatch"),
        ("[E1] 点赞率增长0.80个百分点，相对变化为+8.42%。", ""),
        ("[E1] 点赞率增长0.80个百分点，相对变化为-8.42%。", "period_change_mismatch"),
        ("点赞率 10.30% → 11.10%，相对变化 +8.42% [E1]。", ""),
        ("点赞率降至4.20% [E1]。", ""),
        ("如果播放量增长12% [E1]。", ""),
        ("上一问排除#1时本期样本为8条作品。播放量下降5.48% [E1]。", ""),
        ("本期样本共8条作品 [E1]。", "sample_size_mismatch"),
        ("新增关注人次下降9.15% [E1]。新增关注人次上涨9.15% [E1]。", "period_change_mismatch"),
        ("上一轮排除 #1 时，播放量下降50%。本轮播放量增长5.48% [E1]。", "period_change_mismatch"),
        ("播放量环比+10.15%（E2）。播放量环比−5.48%（E1）。", ""),
        ("剔除 #1 后，播放量环比−5.48% [E2]。", "period_change_mismatch"),
    ],
)
def test_local_comparison(sentence: str, rule: str):
    issues = period_issues(
        sentence, {"E1": _evidence(-5.48), "E2": _evidence(10.15, True)}, ["E1", "E2"]
    )
    assert [i["rule"] for i in issues] == ([rule] if rule else [])


@pytest.mark.parametrize(
    ("text", "blocked"),
    [
        ("播放曝光比不能等同于封面点击率。", False),
        ("播放曝光比就是 CTR。", True),
        ("播放曝光比不等于点击率。播放曝光比就是封面点击率。", True),
        ("无法断定标题一定导致了播放下降。", False),
        ("无法断定标题一定导致了播放下降。封面肯定有问题。", True),
        ("封面不一定有问题。", False),
    ],
)
def test_local_denials(text, blocked):
    hits = check_data_evidence_claims(
        question="",
        submission={"answer_markdown": text},
        data_evidences=[],
        hypotheses=[],
        has_kb_citations=False,
        verified_numbers=set(),
        active_data_source="kuairec_real",
    )
    assert bool(hits) == blocked


@pytest.mark.parametrize(
    ("text", "q", "bad"),
    [
        ("## 结论\n\n**方向：上涨（+5.48%）**", "播放量环比？", True),
        ("## 结论：下降 5.48%", "播放量环比？", False),
        ("## 结论：上升 5.48%", "播放量和点赞率各自环比多少？", False),
        ("播放量的变动幅度为 5.48%，方向是上升。", "", True),
        ("点赞率环比 +8.42%，方向小幅下降。", "", True),
        ("播放量的变化幅度是 5.48%，方向为回落。", "", False),
    ],
)
def test_direction_in_headings_and_following_clauses(text, q, bad):
    assert bool(period_issues(text, {"E1": _evidence(-5.48)}, ["E1"], question=q)) is bad


def _pair(i: int, valid: bool, invalid: bool) -> Row:
    return dict(
        creator=str(i),
        id=str(i),
        family="direction",
        metric="plays",
        split="holdout",
        style=2,
        evidence="x",
        valid=dict(outcome="approved" if valid else "revise"),
        invalid=dict(outcome="approved" if invalid else "revise"),
    )


def test_pair_scoring_is_not_overall_accuracy():
    rows = [
        _pair(i, *v)
        for i, v in enumerate([(True, False), (True, True), (False, False), (False, True)])
    ]
    agg = summarize(rows)
    assert (
        agg["correct"] == 4 and agg["pair_pass"] == 1 and agg["missed"] == agg["false_block"] == 2
    )
    assert agg["pair_pass_ci95"][0] < 0.25 < agg["pair_pass_ci95"][1]
    with pytest.raises(ValueError):
        summarize([*rows, rows[0]])
    before = dict(fixture="f", results=rows)
    for changes in [[*rows, rows[0]], rows[:-1], [*rows[:-1], {**rows[-1], "evidence": "other"}]]:
        with pytest.raises(ValueError):
            paired(before, dict(fixture="f", results=changes), "holdout")
    compare = paired(
        before,
        dict(fixture="f", results=[_pair(0, False, True), _pair(1, True, False), *rows[2:]]),
        "holdout",
    )
    assert compare["improved"] == ["1"] and compare["regressed"] == ["0"]


@pytest.mark.skipif(not (ROOT / "pairs.json").exists(), reason="Frozen pairs unavailable")
def test_author_isolation_and_balanced_families():
    rows = read_pairs()["pairs"]
    assert len(rows) == len({r["creator"] for r in rows}) == 320
    assert not {r["creator"] for r in rows} & {c["creator"] for c in cases()}
    assert {r["style"] for r in rows if r["split"] == "dev"} == {0}
    hold = [r for r in rows if r["split"] == "holdout"]
    assert len(hold) == 240 and {r["style"] for r in hold} == {1, 2, 3}
    assert Counter((r["family"], r["turn"]["metric"], r["ref"]["delta_pct"] > 0) for r in hold) == {
        (f, m, sign): 3 for f in FAMILIES for m in METRICS for sign in (True, False)
    }
    for r in rows:
        if r["family"] == "citation":
            assert r["alternative"]["current"]["start_date"] != r["ref"]["current"]["start_date"]
            assert abs(r["alternative"]["delta_pct"] - r["ref"]["delta_pct"]) >= 0.1


def test_no_numeric_perturbation_on_unrelated_or_unverified_amounts():
    ref = {"delta_pct": -55.32}
    assert perturb("点赞率下降55.32%", ref, "plays") is None
    assert perturb("播放量下降55.30%", ref, "plays") is None
    assert perturb("播放量上涨55.32%", ref, "plays") is None
    assert perturb("播放量下降55.32%，粉丝55.32%", ref, "plays") == (
        "播放量下降57.69%，粉丝55.32%",
        "55.32",
    )


def test_proposal_is_not_a_plan():
    name = "run_autonomous_analysis"
    t = dict(
        requests=[{"calls": [{"name": name}]}],
        tool_events=[dict(tool=name, is_error=True)],
        analysis_plans=[],
    )
    r = dict(id="a", attempt=1, passed=False, turns=[t])
    executed = {**t, "tool_events": [dict(tool=name, is_error=False)]}
    plan = {
        **executed,
        "analysis_plans": [dict(revision=1, steps=["q"]), dict(revision=2, steps=[])],
    }
    got = route_counts(
        [
            r,
            {**r, "id": "b", "turns": [executed]},
            {**r, "id": "c", "turns": [plan, plan], "passed": True},
            {**r, "id": "d", "attempt": 2},
            {**r, "id": "e", "error": "provider"},
        ]
    )
    assert got == dict(
        n=3,
        proposed=["a", "b", "c"],
        executed=["b", "c"],
        planned=["c"],
        replanned=[],
        passed_with_plan=["c"],
    )


@local_data
async def test_no_network_in_manifest_preparation(tmp_path: Path, monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError("unexpected client initialization")

    monkeypatch.setattr(live, "pipeline", no_network)
    monkeypatch.setattr(live, "OpenAICompatibleChatClient", no_network)
    await live.run(
        argparse.Namespace(
            out=tmp_path,
            ids=None,
            mode="exact",
            workers=6,
            repeats="subset",
            paired=True,
            timeout=210,
            budget=2,
            plan_only=True,
        )
    )
    assert len(json.loads((tmp_path / "manifest.json").read_text("utf8"))["schedule"]) == 158
    assert not (tmp_path / "runs.jsonl").exists()


@local_data
async def test_studio_makes_explicit_decomposition_visible_before_any_replan():
    tasks = {c["id"]: c for c in cases()}
    refs = gold()
    with closing(readonly(0)) as db:
        pipe = PlatformRAGPipeline(db)
        a = await projection.measure(tasks["A01"], refs["A01"][0], "fixed", pipe)
        d = await projection.measure(tasks["D01"], refs["D01"][0], "full", pipe)
        assert (
            a["visible"] and a["required_evidence"] and a["revisions"] == 1 and not a["truncated"]
        )
        assert d["visible"] and not d["has_plan"]
        for case_id in ("B09", "B10"):
            b = await component_sweep.boundary(tasks[case_id], pipe)
            assert b["blocked"] and b["corrected"] and b["blocks"] == [b["rule"]]
