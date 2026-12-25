"""Unit checks for audit arithmetic and the blind rubric. No remote dependencies."""

import pytest

from evals.creatorops_business.carbon import batches, packet, unpack
from evals.creatorops_business.cross_judge import agreement, paired_interval, rank_agreement
from evals.creatorops_business.impact import summarize
from evals.creatorops_business.judge import parse, prepare
from evals.creatorops_business.report import audit_loss, audit_weekly, missing, perf


def test_correct_selection_can_still_explain_share_incorrectly():
    refs = [dict(video_id=45, p0=160, p1=40), dict(video_id=8, p0=30, p1=50)]
    record = dict(answer_markdown="优先复盘视频 ID 45。贡献了总播放降幅的 100%。")
    check = audit_loss(record, refs)
    assert check["correct_id"] and not check["correct_share"]
    assert check["share_for_chosen_pct"] == 120


def test_missing_requires_the_requested_numbers_and_rejects_partial_matches():
    job = dict(
        task="weekly",
        truth={
            "上周播放": 1281,
            "本周播放": 5231,
            "上周千播新增关注": 2.855489,
            "本周千播新增关注": 0.987251,
        },
    )
    assert not missing(job, "上周 **1,281** 次，2.855。本周 5,231 次，0.987。")
    assert missing(job, "12,815，5,231，2.855%，0.987") == ["上周播放", "上周千播新增关注"]


def test_rubric_rejects_booleans_out_of_range_and_missing_fields():
    good = '{"decision":4,"action":3,"explanation":2,"limits":1,"reason":"有事实，缺限制","conflict":""}'
    assert parse(good)["action"] == 3
    for invalid in [
        "{}",
        good.replace("4", "5"),
        good.replace("3", "true"),
        good.replace('"conflict"', '"info"'),
    ]:
        with pytest.raises(ValueError):
            parse(invalid)
    with pytest.raises(ValueError, match="duplicate"):
        prepare({"jobs": [{"id": "weekly-01"}]}, [{"id": "weekly-01", "workers": 3}] * 2)


def test_response_rate_and_delivered_rate_are_separate():
    rows = [
        dict(
            requests=[dict(elapsed_s=1, usage={"total_tokens": 20})],
            elapsed_s=3,
            answer_markdown="答复",
            used_fallback=flag,
        )
        for flag in (False, True)
    ]
    stats = perf(rows, wall=5)
    assert stats["completed_per_min"] == 24 and stats["delivered_per_min"] == 12
    assert stats["total_tokens"] == 40 and stats["fallbacks_tokens"] == 20


def test_macro_and_volume_weighted_loss_coverage_differ():
    rows = [
        dict(
            gross_loss=n,
            current_loss=x,
            previous_loss=x,
            selected_loss=n,
            current_id=1,
            previous_id=1,
            chosen=2,
            verified=True,
        )
        for n, x in ((100, 50), (900, 90))
    ]
    ret = summarize(rows)
    assert ret["current"]["macro_pct"] == pytest.approx(30)
    assert ret["current"]["volume_pct"] == pytest.approx(14)


def test_anon_batches_separate_creator_and_repeats():
    labels = [f"{i:02}/{a}" for i in range(9) for a in ("c3", "c6", "card", "enhanced", "repeat")]
    groups = batches(labels)
    assert groups == batches(reversed(labels))
    assert sorted(x for group in groups for x in group) == sorted(labels)
    assert all(len({x.split("/")[0] for x in group}) == len(group) == 9 for group in groups)
    assert all(
        x not in packet({k: {"匿名答复": "示例"} for k in labels}, groups[0]) for x in labels
    )


def test_rejects_invalid_batch_ids_and_duplicate_keys():
    rating = '{"decision":4,"action":3,"explanation":2,"limits":1,"reason":"完整","conflict":""}'
    with pytest.raises(ValueError, match="identifiers"):
        unpack('{"R2":' + rating + "}", ["A"])
    with pytest.raises(ValueError, match="Duplicate"):
        unpack('{"R1":' + rating + ',"R1":' + rating + "}", ["A"])
    assert unpack('{"R2":' + rating + ',"R1":' + rating + "}", ["A", "B"])["A"]["limits"] == 1


def test_crossjudge_distinguishes_axis_from_average_and_paired_comparisons():
    a = dict(decision=4, explanation=3, action=1, limits=2)
    b = dict(decision=2, explanation=3, action=3, limits=2)
    stats = agreement([(a, b)])
    assert stats["exact_axes"] == 2 and stats["mad"] == 1 and stats["mean_absolute_score_gap"] == 0
    assert stats["identical"] == 0 and stats["by_axis"]["decision"]["change"] == -2
    first = {"x/c3": a, "x/c6": b, "x/card": dict(a, action=2)}
    second = dict(first, **{"x/card": dict(a, limits=1)})
    assert rank_agreement([{"id": "x"}], first, second, "card")["opposite"] == 1


def test_interval_keeps_same_author_and_both_runs_together():
    cases = [dict(id="a", task="loss"), dict(id="b", task="weekly")]
    data = {}
    for prefix, g in [("a", 1), ("b", 3)]:
        for key, level in [("c3", g), ("c6", g + 1), ("card", 2)]:
            data[prefix + "/" + key] = dict.fromkeys(
                ("decision", "explanation", "action", "limits"), level
            )
    bounds = paired_interval(cases, data, "card", 100)
    assert bounds["low"] == bounds["high"] == bounds["delta"] == 0.5


def test_weekly_contribution_does_not_confuse_volume_with_change():
    refs = [dict(video_id=1, p0=110, p1=70), dict(video_id=2, p0=20, p1=30)]
    r = dict(answer_markdown="作品 #1 占播放的 70%，它贡献了总播放降幅的 85.1%。")
    result = audit_weekly(r, refs)
    assert len(result) == 1 and not result[0]["correct_share"]
    assert result[0]["calculated_pct"] == pytest.approx(400 / 3)
    r["answer_markdown"] = "作品 #1 贡献了整体播放降幅的 133.3%。"
    assert audit_weekly(r, refs)[0]["correct_share"]
    r["answer_markdown"] = "播放增量的80%来自《无记录的作品》"
    assert audit_weekly(r, refs)[0]["correct_share"] is None
