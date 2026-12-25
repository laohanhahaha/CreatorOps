"""Replay a fixed failed submission budget through the real rule engine, graph and verifier."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import closing
from pathlib import Path

from creator_ops.models import MockChatClient, mock_tool_response
from creator_ops.platform_kb import PlatformRAGPipeline
from evals.creatorops_bench.live import session
from evals.creatorops_bench.reference import gold
from evals.creatorops_bench.runtime import OUT, Row, cases, readonly, save, snapshot
from evals.creatorops_bench.scoring import recovered, score_session


def invalid_drafts(rule: str, *, submissions: int = 3) -> MockChatClient:
    # Once exhausted, the scripted client stops with plain text and no tool calls.
    script = [mock_tool_response(("measure", "evaluate_eligibility", {"rule_id": rule}))]
    for i in range(submissions):
        draft = {
            "intent": "goal_assessment",
            "rule_ids": [rule],
            "answer_markdown": "当前账号近30天有效播放量为999,999,999次。",
        }
        script.append(mock_tool_response((f"failed{i}", "submit_assistant_answer", draft)))
    return MockChatClient(script)


async def replay(*, submissions: int = 3) -> list[Row]:
    items = []
    refs = gold()
    with closing(readonly(0)) as db:
        for task in cases():
            turn = task["turns"][0]
            if "rule" not in turn:
                continue
            client = invalid_drafts(turn["rule"], submissions=submissions)
            run = await session(task, "full", 1, PlatformRAGPipeline(db), client, 60)
            if run.get("error"):
                raise RuntimeError(run["error"])
            result = run["turns"][0]
            score = score_session(task, refs[task["id"]], run, db)
            items.append(
                dict(
                    id=task["id"],
                    blocked=result["blocks"],
                    recovered=recovered(result),
                    passed=score["passed"],
                    checks=score["checks"],
                    answer=result["answer_markdown"],
                    stream_safe=result["stream_match"]
                    and "999,999,999" not in result["answer_markdown"],
                    verdicts=[
                        e["verdict"]
                        for e in result["timing"]["events"]
                        if e["kind"] == "verification"
                    ],
                )
            )
    return items


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT.parent / "creatorops_bench_local")
    results = asyncio.run(replay())
    save(
        parser.parse_args().out / "recovery.json",
        dict(snapshot=snapshot(), model="MockChatClient", rows=results),
    )
    print([(x["id"], x["recovered"], x["passed"], x["stream_safe"]) for x in results])
