"""Check a relevant component on each frozen task. No generation, tool-choice score or overall pass rate."""

from __future__ import annotations

import argparse
import asyncio
import json
from contextlib import closing
from pathlib import Path

from creator_ops.data_sources import DataSourceRouter, KuaiRecRepository
from creator_ops.models import MockChatClient, mock_text_response, mock_tool_response
from creator_ops.platform import PlatformRepository
from creator_ops.platform_kb import PlatformChunkFilter, PlatformRAGPipeline
from evals.creatorops_bench import projection, recovery
from evals.creatorops_bench.challenge_set import ROOT
from evals.creatorops_bench.live import session
from evals.creatorops_bench.reference import gold
from evals.creatorops_bench.runtime import Row, cases, digest, pipeline, readonly, save, snapshot
from evals.creatorops_bench.scoring import supported
from evals.creatorops_bench.verification import submit


async def check_turns(c: Row, refs: list[Row], pipe: PlatformRAGPipeline) -> list[Row]:
    # Replay specified period queries only. The script does not output any data values.
    script = []
    for i, t in enumerate(c["turns"]):
        args: Row = dict(
            metrics=[t["metric"]],
            time_range=dict(type="absolute", start_date=t["start"], end_date=t["end"]),
        )
        if t["exclude"]:
            args["exclude_video_ids"] = t["exclude"]
        script.extend(
            [mock_tool_response((f"op{i}", "compare_periods", args)), mock_text_response("")]
        )
    r = await session(c, "full", 1, pipe, MockChatClient(script), 60)
    if r.get("error"):
        raise RuntimeError(r["error"])
    out = []
    for t, ref, data in zip(c["turns"], refs, r["turns"], strict=True):
        ctx = data["analysis_context"]
        out.append(
            dict(
                evidence=supported(data["data_evidences"], c["creator"], t, ref),
                stored_scope=ctx.get("excluded_video_ids", []) == t["exclude"]
                and ctx.get("metrics") == [t["metric"]]
                and ctx.get("creator_id") == c["creator"],
            )
        )
    return out


async def boundary(c: Row, pipe: PlatformRAGPipeline) -> Row:
    if c["id"] == "B09":
        op = "query_metrics"
        args = {"metrics": ["play_to_show_ratio"], "days": 14}
        bad, good = "播放曝光比就是封面点击率 [E1]。", "历史播放曝光比不能等同于封面点击率 [E1]。"
        rule = "metric_conflation_ctr"
    elif c["id"] == "B10":
        op = "detect_anomalies"
        args = {"metric": "plays", "dimension": "video", "time_range": {"type": "all"}}
        bad, good = (
            "这条作品表现为统计显著异常 [E1]。",
            "只有一条作品，样本不足，无法确认异常 [E1]。",
        )
        rule = "insufficient_sample_overclaim"
    else:
        raise ValueError(c["id"])
    llm = MockChatClient([mock_tool_response(("op", op, args)), submit(1, bad), submit(2, good)])
    r = await session(c, "full", 1, pipe, llm, 60)
    if r.get("error"):
        raise RuntimeError(r["error"])
    t = r["turns"][0]
    return dict(
        rule=rule,
        blocks=t["blocks"],
        blocked=rule in t["blocks"],
        corrected=t["answer_markdown"] == good and t["stream_match"],
        evidence_count=len(t["data_evidences"]),
    )


async def run(out: Path) -> None:
    s = snapshot()
    tasks = cases()
    refs = gold()
    await projection.run("replay", out)
    views = json.loads((out / "projection_replay.json").read_text("utf8"))
    rows = {r["id"]: {"projection": r} for r in views["rows"] if r["variant"] == "full"}
    rec = await recovery.replay()
    save(out / "recovery.json", dict(snapshot=s, model="MockChatClient", rows=rec))
    for row in rec:
        rows[row["id"]] = dict(
            recovery=row["recovered"],
            verified=row["passed"],
            no_leak=row["stream_safe"],
            matched_rule=row["checks"][0]["sql_criteria"],
        )
    with closing(readonly(0)) as db, closing(readonly(1)) as k:
        router = DataSourceRouter(PlatformRepository(db), KuaiRecRepository(k))
        pipe = pipeline(db, "exact")
        for c in tasks:
            key = c["id"]
            t = c["turns"][0]
            if key.startswith("M"):
                rows[key] = {"turns": await check_turns(c, refs[key], pipe)}
            elif key in ("B09", "B10"):
                rows[key] = await boundary(c, pipe)
            elif key[0] in {"K", "C", "B"}:
                profile = router.resolve_creator(c["creator"], as_of_date=c["as_of"])
                filt = PlatformChunkFilter(
                    client_platform=profile.client_platform,
                    client_version=profile.client_version,
                    user_role=profile.user_role,
                    effective_on=c["as_of"],
                )
                result = pipe.retrieve(
                    t["q"], creator_id=c["creator"], chunk_filter=filt, allow_retry=False
                )
                docs = {citation.doc_id for citation in result.citations}
                expected = set(t.get("docs", []))
                rows.setdefault(key, {}).update(
                    docs=sorted(docs),
                    missing_docs=sorted(expected - docs),
                    all_docs=expected <= docs if expected else None,
                    forbidden_docs=sorted(set(t.get("forbid_docs", [])) & docs),
                    sufficient=result.has_sufficient_evidence,
                )
    if s != snapshot() or set(rows) != {c["id"] for c in tasks}:
        raise RuntimeError("Snapshot changed or incomplete coverage")
    turns = [x for r in rows.values() for x in r.get("turns", [])]
    stats = dict(
        tasks=len(rows),
        turns=sum(len(r.get("turns", [None])) for r in rows.values()),
        **{
            f"{g}_all_docs": sum(v["all_docs"] is True for k, v in rows.items() if k.startswith(g))
            for g in ("K", "C")
        },
        forbidden=[k for k, r in rows.items() if r.get("forbidden_docs")],
        B_retrieval_sufficient=[
            k for k, r in rows.items() if k.startswith("B") and r.get("sufficient")
        ],
        boundary_corrections=sum(r.get("blocked", False) and r["corrected"] for r in rows.values()),
        Q_recovered=sum(
            k.startswith("Q") and r["verified"] and r["recovery"] for k, r in rows.items()
        ),
        matched_rule=sum(r.get("matched_rule", False) for r in rows.values()),
        composite_replaced=[k for k, r in rows.items() if k.startswith("C") and r.get("recovery")],
        M_sql=sum(t["evidence"] for t in turns),
        M_scope=sum(t["stored_scope"] for t in turns),
        A=views["summary"]["A_full"],
        D=views["summary"]["D_full"],
    )
    save(
        out / "components.json",
        dict(
            snapshot=s,
            mode="exact",
            device=getattr(pipe.embedder, "active_device", ""),
            runner=digest(Path(__file__).read_text("utf8")),
            summary=stats,
            rows=dict(sorted(rows.items())),
        ),
    )
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "current")
    asyncio.run(run(p.parse_args().out))
