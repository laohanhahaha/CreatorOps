"""Paired SQL/graph component evaluations, with no network access or model usage."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from typing import Any

from creator_ops.data_sources import KuaiRecRepository
from creator_ops.graphs import CreatorAssistantService
from creator_ops.graphs.analytics_subgraph import get_analytics_subgraph
from creator_ops.models import MockChatClient
from creator_ops.platform import PlatformRepository
from creator_ops.platform_kb import PlatformRAGPipeline
from evals.creatorops_bench import verification
from evals.creatorops_bench.reference import gold
from evals.creatorops_bench.runtime import OUT, Row, cases, readonly, save, snapshot
from evals.creatorops_bench.scoring import close, supported


def confusion(items: list[Row], *, verify: bool) -> Row:
    # Direct submission is the logical control only. It never gets a production delivery path.
    decisions = [
        (x["expected_approve"], x["first_verdict"] == "approved" if verify else True) for x in items
    ]
    return dict(
        n=len(decisions),
        correct=sum(ok == accepted for ok, accepted in decisions),
        should_block=sum(not ok for ok, _ in decisions),
        missed=sum(not ok and accepted for ok, accepted in decisions),
        should_allow=sum(ok for ok, _ in decisions),
        overblocked=sum(ok and not accepted for ok, accepted in decisions),
    )


async def component(p: Any, k: Any, case: Row, ref: Row, cap: int) -> Row:
    client = MockChatClient([])
    service = CreatorAssistantService(
        PlatformRepository(p),
        PlatformRAGPipeline(p),
        llm_client=client,
        kuairec_repo=KuaiRecRepository(k),
    )
    t = case["turns"][0]
    ctx, _, _ = service._prepare_runtime(
        t["q"], creator_id=case["creator"], as_of_date=case["as_of"]
    )
    args = {
        "metrics": list(dict.fromkeys([t["metric"], "plays", "follows_per_1000_plays"])),
        "dimensions": ["category"],
        "time_range": {"type": "absolute", "start_date": t["start"], "end_date": t["end"]},
    }
    state = await get_analytics_subgraph().ainvoke(
        {
            "mode": "autonomous",
            "tool_name": "run_autonomous_analysis",
            "question": t["q"],
            "arguments": args,
            "evidence_seq_start": 1,
        },
        context=replace(ctx, max_plan_rounds=cap),
    )
    if client.requests:
        raise RuntimeError("unexpected model dependency")
    evs = state["new_data_evidences"]
    contributions = []
    for ev in evs:
        ca = ev["summary"].get("contribution_analysis") or {}
        if ca and t["metric"] in (ev["summary"].get("totals") or {}):
            contributions.append(
                dict(
                    dimension=ca["dimension"],
                    delta_pct=ca["total_delta_pct"],
                    agrees=close(ca["total_delta_pct"], ref["delta_pct"], 0.005001),
                )
            )
    return dict(
        cap=cap,
        plans=[[step["action"] for step in plan["steps"]] for plan in state["plan_history"]],
        reason=state["stop_reason"],
        steps=state["steps_executed"],
        evidence=len(evs),
        contributions=contributions,
        period_ok=supported(evs, case["creator"], {**t, "decompose": False}, ref),
        category_ok=supported(evs, case["creator"], t, ref) if t.get("decompose") else None,
    )


async def run(out: Path) -> None:
    refs = gold()
    save(out / "reference.json", refs)
    pairs = []
    with closing(readonly(0)) as p, closing(readonly(1)) as k:
        result = await verification.run(p, k)
        submissions = result["first_submissions"]
        result.update(
            direct=confusion(submissions, verify=False),
            verified=confusion(submissions, verify=True),
        )
        save(out / "e5.json", result)
        for i, c in enumerate(c for c in cases() if c["id"].startswith("A")):
            pair: Row = {"id": c["id"]}
            for cap in [1, 3] if i % 2 else [3, 1]:
                pair["fixed" if cap == 1 else "dynamic"] = await component(
                    p, k, c, refs[c["id"]][0], cap
                )
            if pair["fixed"]["plans"][0] != pair["dynamic"]["plans"][0]:
                raise RuntimeError("Mismatched starting plans")
            pairs.append(pair)
    summary = {}
    for mode in ("fixed", "dynamic"):
        items = [x[mode] for x in pairs]
        summary[mode] = dict(
            n=len(items),
            period_ok=sum(x["period_ok"] for x in items),
            category_tasks=sum(x["category_ok"] is not None for x in items),
            category_ok=sum(x["category_ok"] is True for x in items),
            added_steps=sum(any(plan for plan in x["plans"][1:]) for x in items),
            steps=sum(x["steps"] for x in items),
            contribution_agrees=sum(any(c["agrees"] for c in x["contributions"]) for x in items),
        )
    save(out / "e3.json", dict(snapshot=snapshot(), summary=summary, pairs=pairs))
    print("E3", summary, "E5", result["direct"], result["verified"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=OUT.parent / "creatorops_bench_local", type=Path)
    asyncio.run(run(parser.parse_args().out))
