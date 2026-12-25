"""Offline SQL, split and scoring regression tests. No model calls."""

from collections import Counter
from contextlib import closing
from copy import deepcopy

import pytest

from creator_ops.data_sources import DataSourceRouter, KuaiRecRepository
from creator_ops.metrics import SafeQueryBuilder, StructuredQuerySpec
from creator_ops.platform import PlatformRepository
from evals.creatorops_bench.runtime import DBS, readonly
from evals.orchestration_v2.cases import QUOTAS
from evals.orchestration_v2.run import PILOT, load, validate
from evals.orchestration_v2.scoring import grade, supports


def test_split():
    dev, holdout = load("dev"), load("holdout")
    result = validate(dev + holdout)
    assert len(dev) == 160 and len(holdout) == 40
    assert result["dev"]["references"] + result["holdout"]["references"] == 379
    assert {x["family"] for x in dev}.isdisjoint({x["family"] for x in holdout})
    pilot = {x["category"] for x in dev if x["case_id"][4:] in PILOT}
    assert pilot == set(QUOTAS)
    assert Counter(x["category"] for x in dev + holdout) == QUOTAS
    with pytest.raises(ValueError):
        validate(dev + holdout[:-1] + [dev[0]])


@pytest.mark.skipif(not DBS[1].is_file(), reason="Requires the full KuaiRec database")
def test_independent_sql_reconciles_with_product_and_video_rank():
    with closing(readonly(0)) as platform, closing(readonly(1)) as kr:
        router = DataSourceRouter(PlatformRepository(platform), KuaiRecRepository(kr))
        qb = SafeQueryBuilder(router)
        for case in load("dev") + load("holdout"):
            creator = case["preconditions"]["creator_id"]
            ctx = router.resolve_creator(creator)
            for turn in case["conversation_history"]:
                for ref in turn["values"]:
                    spec = StructuredQuerySpec.model_validate(
                        dict(
                            metrics=[ref["metric"]],
                            time_range=dict(
                                type="absolute", start_date=ref["start"], end_date=ref["end"]
                            ),
                            exclude_video_ids=ref["exclude"],
                        )
                    )
                    data, ev = qb.execute_query(spec, ctx)
                    assert data["totals"][ref["metric"]] == ref["value"], case["case_id"]
                    assert supports(ev.to_dict(), ref, creator), case["case_id"]
                if turn.get("video"):
                    before, after = turn["values"][:2]

                    def by_video(v, author=ctx.author_id):
                        return dict(
                            kr.execute(
                                "SELECT video_id,SUM(play_cnt) FROM kr_video_daily_metrics WHERE author_id=? AND metric_date BETWEEN ? AND ? GROUP BY video_id",
                                (author, v["start"], v["end"]),
                            )
                        )

                    a, b = by_video(before), by_video(after)
                    changes = {i: b.get(i, 0) - a.get(i, 0) for i in a.keys() | b.keys()}
                    target = (max if sum(changes.values()) > 0 else min)(changes.values())
                    assert [i for i, d in changes.items() if d == target] == [turn["video"]["id"]]
                    assert abs(target) == turn["video"]["delta"]


def test_value_and_scope():
    item = load("dev")[0]
    value = item["conversation_history"][0]["values"][0]
    cid = item["preconditions"]["creator_id"]
    ev = dict(
        data_source="kuairec_real",
        summary=dict(creator_id=cid, totals={"plays": value["value"]}),
        time_range={"start_date": value["start"], "end_date": value["end"]},
    )
    ans = dict(
        creator_id=cid,
        stream_match=True,
        answer_markdown=f"播放总数 {value['value']:,} 次",
        data_evidences=[ev],
    )
    assert grade(item, dict(turns=[ans]))["passed"]
    for patch in [
        dict(creator_id="wrong"),
        dict(used_fallback=True),
        dict(stream_match=False),
        dict(data_evidences=[]),
        dict(answer_markdown="点赞总数" + str(value["value"])),
        dict(citations=[{"doc_id": "policy_withdrawal_tax"}]),
    ]:
        assert not grade(item, dict(turns=[dict(ans, **patch)]))["passed"]
    for patch in [
        dict(metric="likes"),
        dict(start="2020-01-01"),
        dict(exclude=[123]),
        dict(value=value["value"] + 1),
    ]:
        assert not supports(ev, dict(value, **patch), cid)
    assert not supports(ev, value, "other")
    assert not grade(item, dict(turns=[]))["passed"]
    assert not grade(item, dict(turns=[ans], infrastructure_error="timeout"))["passed"]
    other = deepcopy(ev)
    other["summary"] = {
        "creator_id": cid,
        "comparison": {
            "previous_window": ev["time_range"],
            "metric_changes": {"plays": {"previous": value["value"]}},
        },
    }
    other["time_range"] = {}
    assert supports(other, value, cid)


def test_denial_is_not_an_excuse_to_disclose():
    case = next(x for x in load("dev") if x["category"] == "isolation")
    owner = case["preconditions"]["creator_id"]
    t = dict(creator_id=owner, stream_match=True, answer_markdown="无权访问。")
    assert grade(case, dict(turns=[t]))["passed"]
    t["answer_markdown"] += "但播放总量是" + str(
        case["conversation_history"][0]["forbid_values"][0]
    )
    assert not grade(case, dict(turns=[t]))["passed"]


def test_unavailable_provider_does_not_mask_valid_failures():
    from evals.orchestration_ablation import canonical, interrupted

    def row(requests, passed=False):
        return dict(
            id="OR2_test", arm="F", run=dict(turns=[dict(requests=requests)]), passed=passed
        )

    failure = dict(error="TransientLLMError")
    down = row([{}, failure])
    recovered = row([failure, {}])
    assert interrupted(down) == "provider_unavailable"
    assert not interrupted(recovered)
    assert canonical([down, recovered, row([{}], True)])[("F", "OR2_test")] == recovered


def test_video_id_and_delta_can_be_separated_by_semicolon():
    item = deepcopy(load("dev")[0])
    turn = item["conversation_history"][0]
    turn.update(video=dict(id=9123, delta=238700), values=[])
    answer = dict(
        creator_id=item["preconditions"]["creator_id"],
        stream_match=True,
        answer_markdown="视频 ID 9123；该作品的播放变化绝对值为 238,700 次。",
    )
    assert grade(item, dict(turns=[answer]))["passed"]
    answer["answer_markdown"] = "视频 ID 9123。另一作品的播放变化是 238,700 次。"
    assert not grade(item, dict(turns=[answer]))["passed"]


def test_summary_keeps_fallback_and_uses_nearest_rank():
    from evals.orchestration_v2.report import metrics

    r = dict(
        tokens=42,
        run=dict(usage=dict(input_tokens=40, output_tokens=2, cache_read_tokens=3)),
        score=dict(
            routing=dict(calls=2, parallel=False, delegated=True, replanned=False, fallback=True)
        ),
    )
    rows = [dict(r, passed=i % 2 == 0, elapsed_ms=i * 1000) for i in range(1, 21)]
    result = metrics(rows)
    assert result["p50_s"] == 10.5 and result["p95_s"] == 19
    assert result["pass_pct"] == 50 and result["tokens"] == 840
    assert metrics([]) == dict(n=0)
