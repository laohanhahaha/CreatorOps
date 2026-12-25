"""Exercise a requested tool path and inspect what actually reaches Studio's next model turn."""

from __future__ import annotations

import argparse
import asyncio
import json
from contextlib import closing
from pathlib import Path

from creator_ops.memory.context import estimate_text_tokens
from creator_ops.models import MockChatClient, mock_tool_response
from creator_ops.platform_kb import PlatformRAGPipeline
from evals.creatorops_bench.challenge_set import ROOT
from evals.creatorops_bench.live import session
from evals.creatorops_bench.reference import gold
from evals.creatorops_bench.runtime import Row, cases, digest, readonly, save, snapshot
from evals.creatorops_bench.scoring import supported


def request(t: Row) -> tuple[str, Row]:
    # Gold-free model payload, with a fixed tool and explicit constraints. No answer, no assessment of tool choice.
    args: Row = dict(
        metrics=[t["metric"]],
        time_range=dict(type="absolute", start_date=t["start"], end_date=t["end"]),
    )
    if not t.get("compare"):
        return "query_metrics", args
    if t.get("decompose"):
        args.update(contribution_dimension="category", dimensions=["category"])
    return "run_autonomous_analysis", dict(**args, objective=t["q"])


async def measure(case: Row, reference: Row, variant: str, pipe: PlatformRAGPipeline) -> Row:
    t = case["turns"][0]
    name, args = request(t)
    client = MockChatClient([mock_tool_response(("op", name, args))])
    run = await session(case, variant, 1, pipe, client, 60)
    if run.get("error") or len(client.requests) != 2:
        raise ValueError(f"{case['id']} did not reach the next chat call: {run.get('error')}")
    result = run["turns"][0]
    msg = next(m for m in client.requests[-1].messages if m.tool_call_id == "op")
    payload = msg.content
    evidence = result["data_evidences"]
    required = supported(evidence, case["creator"], t, reference)
    values = []
    for ev in evidence:
        if not supported([ev], case["creator"], t, reference):
            continue
        if t.get("decompose"):
            parts = ev["summary"]["contribution_analysis"]["components"]
            fields = {k: parts[k] for k in ("within_group_rate_effect", "mix_weight_shift_effect")}
        elif t.get("compare"):
            fields = dict(
                delta_pct=ev["summary"]["comparison"]["metric_changes"][t["metric"]]["delta_pct"]
            )
        else:
            fields = {t["metric"]: ev["summary"]["totals"][t["metric"]]}
        values.append(
            all(
                json.dumps({k: v}, ensure_ascii=False, separators=(",", ":"))[1:-1]
                in payload.replace(": ", ":")
                for k, v in fields.items()
            )
            and ev["evidence_id"] in payload
        )
    return dict(
        id=case["id"],
        variant=variant,
        tool=name,
        args=digest(args),
        has_plan=bool(result["analysis_plans"]),
        revisions=sum(bool(p["steps"]) for p in result["analysis_plans"]),
        steps=sum(len(p["steps"]) for p in result["analysis_plans"]),
        evidence=len(evidence),
        required_evidence=required,
        visible=any(values),
        truncated=bool(msg.metadata.get("truncated")),
        preview_tokens=estimate_text_tokens(payload),
        tool_error=msg.is_error,
    )


async def run(stage: str, out: Path) -> None:
    target = out / f"projection_{stage}.json"
    if stage != "replay" and target.exists():
        raise FileExistsError(target)
    source = snapshot()
    refs = gold()
    rows = []
    with closing(readonly(0)) as db:
        pipe = PlatformRAGPipeline(db)
        for c in cases():
            if c["id"][0] in {"A", "D"}:
                for v in ["fixed", "full"] if c["id"].startswith("A") else ["full"]:
                    rows.append(await measure(c, refs[c["id"]][0], v, pipe))
    by_group = {}
    for group, variant in [("A", "full"), ("A", "fixed"), ("D", "full")]:
        items = [r for r in rows if r["id"].startswith(group) and r["variant"] == variant]
        by_group[f"{group}_{variant}"] = dict(
            n=len(items),
            **{
                key: sum(r[key] for r in items)
                for key in (
                    "has_plan",
                    "steps",
                    "required_evidence",
                    "visible",
                    "truncated",
                    "preview_tokens",
                    "tool_error",
                )
            },
        )
    if snapshot() != source:
        raise ValueError("Snapshot changed during run")
    record = dict(
        snapshot=source,
        scripted=True,
        runner=digest(Path(__file__).read_text("utf8")),
        summary=by_group,
        rows=rows,
    )
    if stage != "before":
        prev = json.loads((ROOT / "projection_before.json").read_text("utf8"))
        if [(x["id"], x["variant"], x["args"]) for x in prev["rows"]] != [
            (x["id"], x["variant"], x["args"]) for x in rows
        ]:
            raise ValueError("Changed inputs")
    save(target, record)
    print(by_group)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT)
    p.add_argument("--stage", choices=["before", "after", "replay"], default="replay")
    args = p.parse_args()
    asyncio.run(run(args.stage, args.out))
