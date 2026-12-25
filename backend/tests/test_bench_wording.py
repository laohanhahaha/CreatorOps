"""The wording probe must keep task, evidence, cost and outcome accounting separate."""

import argparse
import json
from pathlib import Path

import pytest

from creator_ops.models import LLMRequest, LLMResponse, MockChatClient, TokenUsage
from evals.creatorops_bench.dashboard import attach_wording
from evals.creatorops_bench.live import Recorder, run
from evals.creatorops_bench.runtime import HERE, Row, cases, digest, run_cases


def questions() -> Row:
    return json.loads((HERE / "wording.json").read_text("utf8"))


def test_question_changes_are_single_turn_and_do_not_touch_sql_or_grades():
    original = {c["id"]: c for c in cases()}
    q = questions()
    rewritten = run_cases(dict(wording=q, wording_hash=digest(q)))
    assert len(rewritten) == len(set(q.values())) == 35
    for c in rewritten:
        ref = original[c["id"]]
        t = c["turns"][0]
        assert "自主" not in t["q"] and "多步诊断" not in t["q"]
        assert t["q"] != ref["turns"][0]["q"]
        assert {**c, "turns": [{**t, "q": ref["turns"][0]["q"]}]} == ref
    assert run_cases({}) == list(original.values())


@pytest.mark.parametrize("mutation", ["missing", "empty", "changed", "extra"])
def test_inconsistent_question_map_fails_closed(mutation):
    q = questions()
    frozen = digest(q)
    if mutation == "missing":
        del q["A03"]
    elif mutation == "empty":
        q["A03"] = "  "
    elif mutation == "changed":
        q["A03"] += "changed"
    else:
        q["M01"] = "multi-turn"
    with pytest.raises(ValueError):
        run_cases(dict(wording=q, wording_hash=frozen))


async def test_rate_override_is_request_local_and_covers_cache_hits():
    usage = TokenUsage(input_tokens=10000, output_tokens=200, cache_read_tokens=6000)
    response = LLMResponse(usage=usage)
    client = Recorder(MockChatClient([response]), [0.09, 0.009, 0.45])
    reply = await client.complete(LLMRequest(model=client.model, system_prompt="", messages=()))
    assert reply.usage.cost_usd == client.usage.cost_usd == 0.000504
    assert client.calls[0]["usage"] == reply.usage.to_dict()
    assert response.usage.cost_usd == 0


async def test_separate_probe_plan_prevents_mixing(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("evals.creatorops_bench.live.snapshot", lambda: {})
    args = argparse.Namespace(
        out=tmp_path,
        mode="exact",
        repeats="once",
        workers=6,
        timeout=210,
        ids=None,
        paired=False,
        plan_only=True,
        rephrased=True,
        rates=[1, 2, 3],
    )
    await run(args)
    meta = json.loads((tmp_path / "manifest.json").read_text("utf8"))
    assert len(meta["schedule"]) == 35
    assert {s[0] for s in meta["schedule"]} == set(questions())
    assert all(v == "full" and i == 1 for _, v, i in meta["schedule"])
    assert meta["usd_per_million"] == [1, 2, 3]
    for rates in ([0, 0, 0], [1, -1, 1], [1, float("inf"), 1], [1, 2, 4]):
        args.rates = rates
        with pytest.raises(ValueError):
            await run(args)
    args.rates = [1, 2, 3]
    args.rephrased = False
    with pytest.raises(ValueError):
        await run(args)
    assert not (tmp_path / "runs.jsonl").exists()


def sample(alt: bool) -> Row:
    return dict(
        rephrased=alt,
        complete=True,
        model="test",
        service="same",
        scoring="same",
        mode="exact",
        items=[
            dict(
                id=k,
                creator="account",
                session=f"{k}-{alt}",
                planned=k.startswith("A") and not (alt and k == "A01"),
                replanned=False,
                passed=(alt if k == "A02" else not alt if k == "D01" else True),
                turns=[dict(question=f"{k}-{alt}", ref={})],
            )
            for k in questions()
        ],
    )


def test_pairing_preserves_direction_and_base_outcome():
    p = sample(False)
    a = attach_wording(p, sample(True))
    assert a["A"]["n"] == 20 and a["D"]["n"] == 15
    assert a["A"]["planned"]["only_original"] == ["A01"]
    assert a["A"]["passed"]["only_rewritten"] == ["A02"]
    assert a["D"]["passed"]["only_original"] == ["D01"]
    x = next(i for i in p["items"] if i["id"] == "A02")
    assert not x["passed"] and x["rewrite"]["passed"]


@pytest.mark.parametrize(
    "key",
    ["service", "model", "complete", "scoring", "session", "creator", "question", "ref", "missing"],
)
def test_reject_mismatched_pairs(key):
    p, a = sample(False), sample(True)
    row = a["items"][0]
    if key == "missing":
        a["items"].pop()
    elif key in {"creator", "session"}:
        row[key] = p["items"][0]["session"]
    elif key in {"question", "ref"}:
        row["turns"][0][key] = p["items"][0]["turns"][0]["question"]
    else:
        a[key] = False
    with pytest.raises(ValueError):
        attach_wording(p, a)
