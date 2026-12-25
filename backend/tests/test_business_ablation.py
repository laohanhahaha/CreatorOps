"""No live providers needed to check the paired experiment's invariants."""

import itertools
import json
from copy import deepcopy

import httpx
import pytest

from creator_ops.models import ChatMessage
from creator_ops.nodes.studio_nodes import STUDIO_SYSTEM_PROMPT, STUDIO_TOOL_REGISTRY
from evals.creatorops_bench.runtime import digest
from evals.creatorops_business import direct_review as direct
from evals.creatorops_business.ablation import (
    ARMS,
    AUTO,
    SKILLS,
    checked_rows,
    intervention,
    prefix_for,
)
from evals.creatorops_business.ablation_report import costs, render, verify_trace
from evals.creatorops_business.ablation_review import assemble, packets, protocol, validate
from evals.creatorops_business.ablation_stats import (
    compare,
    holm,
    identify,
    interval,
    randomization,
    score_summary,
    sides,
)
from evals.creatorops_business.cross_judge import agreement
from evals.creatorops_business.judge import AXES


def test_visible_controls_preserve_underlying_request_and_all_other_tools():
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class Req:
        tools: tuple
        messages: tuple
        system_prompt: str

    original = Req(
        STUDIO_TOOL_REGISTRY.openai_schemas(),
        (ChatMessage("user", "问题"), ChatMessage("tool", "方法\n" + AUTO, tool_name="skill_load")),
        STUDIO_SYSTEM_PROMPT + "\n\n目录",
    )
    frozen = deepcopy(original)
    for arm in ("fixed", "no_retry", "repeat", "full"):
        assert intervention(original, arm) is original

    def names(req):
        return {t["function"]["name"] for t in req.tools}

    for arm in ("window", "action"):
        var = intervention(original, arm)
        assert var.system_prompt.startswith(original.system_prompt + "\n")
        assert var.tools is original.tools and var.messages is original.messages
    no_skill = intervention(original, "no_skill")
    assert names(no_skill) == names(original) - SKILLS
    assert "目录" not in no_skill.system_prompt and "skill_load" not in no_skill.system_prompt
    no_auto = intervention(original, "no_auto")
    assert names(no_auto) == names(original) - {AUTO}
    assert AUTO not in no_auto.system_prompt and no_auto.messages[1].content == "方法"
    assert no_auto.messages[0] is original.messages[0]
    assert frozen == original


def test_forks_stop_before_switch_can_change_model_inputs():
    submit = "submit_assistant_answer"
    tape = [
        (None, {"tools": row})
        for row in (["skill_load"], [AUTO], [submit, "query_metrics"], [submit], [submit])
    ]
    assert prefix_for(tape, "fixed") == tape[:2]
    assert prefix_for(tape, "no_retry") == tape[:4]
    assert not prefix_for(tape[:1], "fixed")


def test_prefix_and_billing_are_checked_separately():
    first = dict(tools=[AUTO], usage={"total_tokens": 23})
    second = dict(tools=["submit_assistant_answer"], usage={"total_tokens": 41})
    full = dict(requests=[first, second])
    fixed = dict(requests=[dict(first, replay=True), second])
    no_retry = dict(full, shared="full")
    rows = dict(full=full, fixed=fixed, no_retry=no_retry)
    verify_trace(rows)
    totals = costs(rows)
    assert totals["tokens"] == 23 + 41 * 2
    assert totals["shared"] == totals["branch_dispatches"] == totals["unique_dispatches"] == 1
    fixed["requests"][0]["usage"] = {"total_tokens": 1}
    with pytest.raises(ValueError, match="prefix"):
        verify_trace(rows)


def test_bundles_reject_modified_or_duplicate_forks(tmp_path):
    data = {a: {"id": "a"} for a in ("full", "fixed", "no_retry")}
    row = dict(label="a/full", records=data, hash=digest(data))
    meta = dict(schedule=["a/full"])
    path = tmp_path / "bundles.jsonl"
    line = json.dumps(row) + "\n"
    path.write_text(line, encoding="utf8")
    assert len(checked_rows(tmp_path, meta)) == 3
    for edit in [line + line, line.replace('"fixed"', '"no_skill"')]:
        path.write_text(edit, encoding="utf8")
        with pytest.raises(ValueError):
            checked_rows(tmp_path, meta)


def test_blinding_same_author_dedup_does_not_pool_different_questions():
    jobs = [
        dict(id=str(i), creator=f"kr_author_{i}", question="问题", truth={}, repeat=False)
        for i in range(12)
    ]
    refs = {j["creator"]: [] for j in jobs}
    rows = {
        f"{j['id']}/{arm}": dict(
            creator_id=j["creator"],
            data_source="kuairec_real",
            answer_markdown=f"{j['creator']} 正文 [E7]" + ("2" if arm == "action" else ""),
        )
        for j in jobs
        for arm in ARMS
    }
    docs, aliases = assemble(jobs, rows, refs)
    assert len(docs) == 24 and len(aliases) == 84
    assert aliases["0/fixed"] == "0/full" and aliases["0/action"] == "0/action"
    assert "kr_author" not in str(docs) and "E7" not in str(docs)
    assert all(set(v) == {"问题", "独立汇总", "逐作明细", "匿名答复"} for v in docs.values())
    batches = packets(docs, 1)
    assert batches == packets(dict(reversed(list(docs.items()))), 1)
    assert all(len({k.split("/")[0] for k in b}) == len(b) for b in batches)
    assert sorted(itertools.chain.from_iterable(batches)) == sorted(docs)


def test_judge_logs_reject_duplicate_foreign_and_changed_material():
    docs = {"a/full": {"匿名答复": "回答"}}
    m = protocol(docs, {}, 0)
    rating = dict.fromkeys(AXES, 3) | dict(reason="证据充分", conflict="")
    good = dict(group=0, batch=0, hash=m["prompts"][0], ratings={"a/full": rating})
    assert validate(m, [good], "carbon") == good["ratings"]
    for records in [
        [good, good],
        [dict(good, hash="mismatch")],
        [dict(good, ratings={"other": rating})],
    ]:
        with pytest.raises(ValueError):
            validate(m, records, "carbon")
    sol = dict(group=0, label="a/full", hash=m["hashes"]["a/full"], ratings=good["ratings"])
    assert validate(m, [sol], "sol") == good["ratings"]
    with pytest.raises(ValueError):
        validate(m, [dict(sol, hash="wrong")], "sol")


def test_effect_direction_and_paired_denominator():
    assert sides("no_skill") == ("full", "no_skill")
    assert sides("action") == ("action", "full")
    assert sides("no_retry") == ("full", "no_retry")
    low, high = (dict.fromkeys(AXES, 50) | {"overall": v} for v in (76, 79))
    result = compare(
        [("loss", high, low), ("weekly", low, low), ("exclude", high, high)], primary=True
    )
    assert result and result["n"] == 3 and result["win"] == 1 and result["tie"] == 2
    assert result["low"] == result["high"] == result["delta"] == 1
    assert result["p"] == 1
    assert interval([0, 0, 0], ["a", "a", "b"])["high"] == 0


def sample_direct(overall=83, diagnostic=52):
    return dict.fromkeys(AXES, diagnostic) | dict(overall=overall, reason="说明", conflict="")


def test_overall_is_not_computed_from_diagnostics_or_rounded_into_levels():
    high, low = sample_direct(83, 31), sample_direct(66, 98)
    ratings = [dict(carbon=high), dict(carbon=high), dict(carbon=low)]
    result = score_summary(ratings, "carbon")
    assert result["avg"] == pytest.approx((83 + 83 + 66) / 3)
    assert result["axes"]["decision"] == pytest.approx((31 + 31 + 98) / 3)
    # The diagnostics favor the other arm. All primary statistics must use the overall field.
    direct_result = compare([("loss", high, low)] * 8, primary=True)
    assert direct_result
    assert direct_result["delta"] == direct_result["low"] == direct_result["high"] == 17
    assert direct_result["win"] == 8 and direct_result["p"] == 2 / 256
    assert direct_result["axes"]["action"] == -67
    assert agreement([(high, low)], direct=True)["mean_absolute_score_gap"] == 17
    assert high == sample_direct(83, 31)
    with pytest.raises(KeyError):
        score_summary([dict(carbon=dict.fromkeys(AXES, 4))], "carbon")


@pytest.mark.parametrize("score", (0, 1, 36, 77, 99, 100))
def test_direct_parser_allows_any_integer(score):
    record = sample_direct(score, 100 - score)
    parsed = direct.unpack(json.dumps({"R1": record}), ["a/full"])
    assert parsed["a/full"] == record


@pytest.mark.parametrize("bad", (-1, 101, False, "91", 76.5, None))
def test_direct_parser_rejects_out_of_range_or_noninteger_scores(bad):
    for field in direct.SCORES:
        with pytest.raises(ValueError):
            direct.validate_rating(sample_direct() | {field: bad})


def test_direct_packets_are_anonymous_and_never_mix_same_creator_variants():
    docs = {
        name: {"问题": "如何判断？", "匿名答复": str(i)}
        for i, name in enumerate(("a/full", "a/action", "b/fixed"))
    }
    meta = direct.protocol(docs, dict(zip(docs, docs, strict=True)), {"model": "original"})
    for mode, batches in meta["batches"].items():
        assert sorted(itertools.chain.from_iterable(batches)) == sorted(docs)
        for i, b in enumerate(batches):
            assert len({v.split("/")[0] for v in b}) == len(b)
            prompt = direct.packet(docs, b)
            assert all(label not in prompt for label in docs)
            assert "overall" in prompt and "0 至 100" in prompt and "不划档" in prompt
            assert meta["prompts"][mode][i] == digest(prompt)
    assert all(len(b) == 1 for b in meta["batches"]["sol"])
    with pytest.raises(ValueError, match="Duplicate"):
        direct.unpack('{"R1":{},"R1":{}}', ["one"])


def test_direct_logs_reject_repeated_or_wrong_judge_and_old_schema(tmp_path):
    docs = {"a/full": {"匿名答复": "x"}}
    meta = direct.protocol(docs, {"a/full": "a/full"}, {"model": "original"})
    good = dict(
        batch=0,
        model=direct.SOL,
        returned_model=direct.SOL,
        hash=meta["prompts"]["sol"][0],
        ratings={"a/full": sample_direct()},
    )

    def load(records):
        (tmp_path / "sol.jsonl").write_text(
            chr(10).join(json.dumps(r) for r in records), encoding="utf8"
        )
        return direct.checked_reviews(tmp_path, meta, "sol", final=True)

    assert load([good]) == good["ratings"]
    for bad in (
        [],
        [good, good],
        [dict(good, returned_model="gpt-6.1-sol")],
        [dict(good, hash="wrong")],
        [dict(good, ratings={"a/full": dict.fromkeys(AXES, 4)})],
    ):
        with pytest.raises(ValueError):
            load(bad)


@pytest.mark.parametrize("served_model", [direct.SOL, "gpt-6.1-sol"])
async def test_direct_sol_records_the_actual_served_model(served_model, monkeypatch):
    monkeypatch.setattr(direct, "BASE", "https://gateway.test/v1")
    label = "weekly-01/action"
    prompt = direct.packet({label: {"匿名答复": "核对两周数据"}}, [label])

    def respond(request):
        req = json.loads(request.content)
        assert req["model"] == "gpt-6.2-sol"
        assert req["messages"] == [{"role": "user", "content": prompt}]
        assert label not in prompt and "gpt-6.1-sol" not in prompt
        return httpx.Response(
            200,
            json={
                "model": served_model,
                "usage": {"total_tokens": 42},
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": json.dumps({"R1": sample_direct(73)})},
                    }
                ],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        result = await direct.rate_sol(client, prompt, [label])
    assert result["returned_model"] == served_model and result["tokens"] == 42
    if served_model == direct.SOL:
        assert result["ratings"][label] == sample_direct(73)
    else:
        assert result["error"] == "unexpected_model" and "ratings" not in result


def test_exact_sign_flip_and_familywise_adjustment():
    diffs = [7, -15, 0, 13, 9]
    signs = list(itertools.product([-1, 1], repeat=5))
    extreme = sum(
        abs(sum(s * x for s, x in zip(direction, diffs, strict=True))) >= abs(sum(diffs))
        for direction in signs
    )
    assert randomization(diffs) == extreme / len(signs)
    assert randomization([13] * 8) == 2 / 256
    assert holm({"one": 0.01, "two": 0.012, "three": 0.8}) == pytest.approx(
        {"one": 0.03, "two": 0.03, "three": 0.8}
    )


def test_extract_id_keeps_ambiguous_answer_unset():
    refs = [{"video_id": 325}, {"video_id": 101}, {"video_id": 5892}]
    assert identify("视频 **#5892** 减少最多，其他作品 325 只作参照", refs) == 5892
    assert identify("作品 101,065 次播放", refs) is None
    assert identify("| 排名 | 视频ID |\n|---|---|\n| 1 | **5892** | 801次 |", refs) == 5892
    assert identify("播放第一的是 **325**，播放 501 次", refs) == 325
    assert identify("我不知道ID", refs) is None


def test_technical_failure_changes_primary_but_is_excluded_as_a_whole_pair_in_sensitivity():
    from evals.creatorops_business.ablation_stats import contrasts

    def answer(score, tokens, *, zero=False):
        return dict(
            carbon=sample_direct(score),
            tokens=tokens,
            material=str(score),
            errors=None,
            upstream_error=False,
            zero_usage=zero,
            shared=False,
            missing=["数字"] if zero else [],
            query_error=False,
            union=False,
        )

    sample = [
        dict(task="loss", answers=dict(full=answer(75, 20), window=answer(25, 0, zero=True))),
        dict(task="loss", answers=dict(full=answer(75, 40), window=answer(100, 30))),
    ]
    result = contrasts(sample, "window", "carbon")
    assert result["delta"] == -12.5 and result["n"] == 2
    assert result["clean"]["delta"] == 25 and result["clean"]["n"] == 1
    assert result["token_delta"] == -15
    assert result["clean_token_means"] == dict(window=30, full=40)
    assert result["diagnostics"]["numbers_present"]["lost"] == 1


def test_first_rejection_cannot_make_another_model_call_without_retry():
    submit = dict(tools=["submit_assistant_answer"], usage={"total_tokens": 8})
    full = dict(requests=[submit, submit])
    no_retry = dict(requests=[dict(submit, replay=True)], used_fallback=True)
    arms = dict(full=full, fixed=dict(full, shared="full"), no_retry=no_retry)
    verify_trace(arms)
    altered = dict(requests=[dict(submit, replay=True), submit], used_fallback=True)
    with pytest.raises(ValueError, match="No-retry"):
        verify_trace({**arms, "no_retry": altered})


def test_viewer_escapes_answer_text(tmp_path):
    render(tmp_path, {}, [{"answer": "</script><div>"}])
    html = (tmp_path / "index.html").read_text("utf8")
    assert "rating.overall" in html and "GPT-6.2 Sol" in html
    assert "</script><div>" not in html and "/*DATA*/null" not in html
