"""Offline checks for the unified evaluation protocol."""

import asyncio
from collections import Counter
from contextlib import closing

import pytest

from creator_ops.models import ChatMessage, LLMRequest, LLMResponse, resolve_model_spec
from evals.creatorops_bench.runtime import DBS, readonly
from evals.orchestration_ablation import DELEGATES, PLAN, Policy, canonical, grade, interrupted
from evals.orchestration_cases import probes
from evals.unified import catalog, fingerprint, live_spec
from evals.unified_report import primary


def test_source_overlap():
    jobs = list(catalog())
    assert Counter(k for k, _, _ in jobs) == dict(
        bench=100, boundary=86, agent=18, accept=8, rewrite=35, controls=20
    )
    manifest = [dict(suite=k, id=i, input_hash=fingerprint(live_spec(k, c))) for k, i, c in jobs]
    chosen, aliases = primary(manifest[::-1], manifest)
    assert len(chosen) == 205 and len(aliases) == 7
    assert set(aliases.values()) <= {c["id"] for c in chosen}
    assert all(k.startswith("acc_") for k in aliases)


@pytest.mark.skipif(not DBS[1].is_file(), reason="Requires the full KuaiRec database")
def test_sql_backed_probes():
    with closing(readonly(1)) as db:
        items = probes(db)
    assert len(items) == len({fingerprint(c) for c in items}) == 20
    assert sum(len(c["conversation_history"]) for c in items) == 24
    assert all(t.get("videos", True) for c in items for t in c["conversation_history"])
    spec = items[0]
    value = spec["conversation_history"][0]["values"][0]["value"]
    turn = dict(stream_match=True, answer_markdown=f"{value:,}", data_evidences=[{"id": "E1"}])
    assert grade(spec, dict(turns=[turn]))["passed"]
    assert not grade(spec, dict(turns=[dict(turn, answer_markdown=str(value + 1))]))["passed"]
    assert not grade(spec, dict(turns=[dict(turn, data_evidences=[])]))["passed"]
    assert not grade(items[15], dict(turns=[turn]))["passed"]
    assert not grade(spec, dict(turns=[dict(turn, used_fallback=True)]))["passed"]


def test_retry_does_not_cherry_pick():
    err = dict(arm="F", id="1", run=dict(turns=[dict(unhandled_exception="Upstream HTTP 429")]))
    balance = dict(err, run=dict(infrastructure_error="HTTP 402"))
    fail = dict(err, run=dict(turns=[dict(answer_markdown="incomplete")]), passed=False)
    assert interrupted(err) == "HTTP 429" and interrupted(balance) == "HTTP 402"
    assert canonical([err, balance, fail, dict(fail, passed=True)])[("F", "1")] == fail
    connection = dict(
        err,
        run=dict(turns=[dict(unhandled_exception="TransientLLMError: Upstream connection error")]),
    )
    assert interrupted(connection) == "transport"
    wrong_path = dict(
        err,
        arm="C",
        run=dict(
            turns=[
                dict(
                    requests=[
                        dict(error="TransientLLMError"),
                        dict(calls=[dict(name="query_metrics")]),
                    ]
                )
            ]
        ),
    )
    assert interrupted(wrong_path) == "assignment_not_applied"


def test_arm_controls():
    class Client:
        model = resolve_model_spec("deepseek/deepseek-chat")

        async def complete(self, request, **kwargs):
            self.tools = [t["function"]["name"] for t in request.tools]
            return LLMResponse(content="回答")

    req = LLMRequest(
        model=Client.model,
        system_prompt="",
        messages=(ChatMessage(role="user", content="question"),),
        tools=tuple(dict(function=dict(name=n)) for n in [*DELEGATES, PLAN, "query_metrics"]),
    )

    async def verify():
        for arm in "ABCD":
            client = Client()
            policy = Policy(client, arm, dict(conversation_history=[dict(q="question")]))
            result = await policy.complete(req)
            if arm == "A":
                assert client.tools == ["query_metrics"]
            if arm == "B":
                assert tuple(t.name for t in result.tool_calls) == DELEGATES
                await policy.complete(req)
                assert client.tools == ["query_metrics"]
            if arm == "C":
                assert len(result.tool_calls) == 1 and result.tool_calls[0].name in DELEGATES
                assert policy.forced_defaults == 1 and tuple(client.tools) == DELEGATES
            if arm == "D":
                assert len(client.tools) == 4 and not result.tool_calls

    asyncio.run(verify())
