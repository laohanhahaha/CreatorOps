"""Replay historical Studio search calls on Milvus without asking an LLM for new decisions."""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import threading
from dataclasses import asdict, replace
from pathlib import Path

from creator_ops.graphs.rag_subgraph import get_rag_subgraph
from creator_ops.memory import ContextManager
from creator_ops.models import MockChatClient
from creator_ops.observability import GraphTraceRecorder
from creator_ops.platform import PlatformRepository
from creator_ops.platform_kb import PlatformChunkFilter, PlatformRAGPipeline
from creator_ops.skills import discover_platform_skills
from creator_ops.state import StudioRuntimeContext
from evals.m13_runtime import Row, digest, live
from evals.m15_cases import OUT
from evals.report_m14 import frac, ids, match, score, validate_inputs, write_json
from evals.run_m14_paired import (
    ROOT,
    SearchLog,
    SearchPolicy,
    read_cases,
    require_historical_runtime,
)
from evals.run_m15 import load_rows, policy_source, write_once

POLICIES = (SearchPolicy.LEGACY, SearchPolicy.VERIFIED, SearchPolicy.ORIGINAL_RETRY)


def arguments(step: Row) -> Row:
    # Discard the old pipeline's internal retry; the live pipeline decides this again.
    queries = step["executed"][:-1] if step["evidence"].get("retried") else step["executed"]
    if not queries or queries[0] != step["query"] or len(queries) > 3:
        raise ValueError("Unrecognised stored query trace")
    return dict(query=queries[0], extra_queries=queries[1:], **step["filters"])


async def replay(q: Row, original: Row, policy: SearchPolicy, pipe: PlatformRAGPipeline) -> Row:
    require_historical_runtime()
    f = PlatformChunkFilter(**q["filt"])
    tracker = SearchLog(pipe, threading.Lock(), f)
    ctx = StudioRuntimeContext(
        creator_id=original["creator_id"],
        creator_name="",
        client_platform=f.client_platform or "",
        client_version=f.client_version or "",
        user_role=f.user_role or "",
        as_of_date=f.effective_on or "",
        repo=PlatformRepository(pipe.conn),
        pipeline=tracker,
        llm=MockChatClient([]),
        skills=discover_platform_skills(),
        tracer=GraphTraceRecorder(),
        context_manager=ContextManager(),
        auto_rag_followup=False,
    )
    rag_graph = get_rag_subgraph()
    rag_state: dict[str, object] = {}
    ops = []
    traces: list[Row] = []
    for step in original["rounds"]:
        args = arguments(step)
        sub_out = await rag_graph.ainvoke(
            {
                **rag_state,
                "question": q["query"],
                "requested_query": args["query"],
                "requested_extras": args.get("extra_queries", []),
                "requested_filter": {
                    k: v
                    for k, v in args.items()
                    if k not in {"query", "extra_queries"}
                },
                "subgraph_steps": 0,
            },
            context=ctx,
        )
        rag_state = {
            k: sub_out[k]
            for k in (
                "search_rounds",
                "first_scope",
                "focused_parts",
                "prior_searches",
                "executed_queries",
                "retrieved_citations",
                "supported_refs",
                "rewrite_refs",
                "retrieval_traces",
                "verified_numbers",
            )
            if k in sub_out
        }
        traces = list(sub_out.get("retrieval_traces") or [])
        ops.append((sub_out.get("tool_details") or {}).get("op"))
    gold = q["expected"]
    refs = [ref for t in tracker.log for ref in t["refs"]]
    legacy = score(q, original)
    return dict(
        id=q["id"],
        policy=policy.name,
        positive=bool(gold),
        group=q["group"],
        first=match(gold, tracker.log[0]["refs"] if tracker.log else []),
        union=match(gold, refs),
        gate=any(t["gate"] for t in tracker.log),
        gated_complete=match(
            gold, [ref for step in tracker.log if step["gate"] for ref in step["refs"]]
        )["complete"],
        trace=[
            dict(
                query=t["query"],
                executed=t["executed"],
                filters=t["filters"],
                parents=[r["parent"] for r in t["refs"]],
                gate=t["gate"],
                method=trace["strategy"],
            )
            for t, trace in zip(tracker.log, traces, strict=True)
        ],
        changed_trace=[
            ([ref["parent"] for ref in step["refs"]], step["gate"]) for step in tracker.log
        ]
        != [([ref["parent"] for ref in step["refs"]], step["gate"]) for step in original["rounds"]],
        historical_loss=legacy["direct"]["complete"] and not legacy["final"]["complete"],
        ops=ops,
    )


def summarize_replay(rows: list[Row], cases: list[Row]) -> Row:
    if len(rows) != len(cases) * len(POLICIES) or {(r["id"], r["policy"]) for r in rows} != {
        (q["id"], p.name) for p in POLICIES for q in cases
    }:
        raise ValueError("Incomplete paired replay")
    metrics: Row = {}
    for p in POLICIES:
        group = [r for r in rows if r["policy"] == p.name]
        pos = [r for r in group if r["positive"]]
        neg = [r for r in group if not r["positive"]]
        metrics[p.name] = dict(
            n=len(pos),
            neg=len(neg),
            first=sum(r["first"]["complete"] for r in pos),
            complete=sum(r["union"]["complete"] for r in pos),
            gated=sum(r["gated_complete"] for r in pos),
            negative_gate=sum(r["gate"] for r in neg),
            searches=sum(len(r["trace"]) for r in group),
            outside=sum(bool(r["union"]["outside"]) for r in group),
            changed=sum(r["changed_trace"] for r in group),
            misses=sorted(r["id"] for r in pos if not r["union"]["complete"]),
            absent=sorted(r["id"] for r in pos if not r["trace"]),
            recovered=sorted(
                r["id"] for r in pos if r["historical_loss"] and r["union"]["complete"]
            ),
            remaining=sorted(
                r["id"] for r in pos if r["historical_loss"] and not r["union"]["complete"]
            ),
        )
    old, new, retry = (set(metrics[p.name]["misses"]) for p in POLICIES)
    metrics.update(gained=sorted(old - new), lost=sorted(new - old))
    metrics.update(retry_gained=sorted(old - retry), retry_lost=sorted(retry - old))
    return metrics


def report(m: Row) -> str:
    old, new, retry = (m[p.name] for p in POLICIES)
    lines = [
        "# M14 旧题 · 在本地重新执行历史检索请求",
        "",
        "固定旧版 300 题的工具调用顺序、改写和次数，先执行 E0 与 E5，再补充 E1 对照。均使用本地 Qwen3、Milvus 和旧版账号范围，关闭检索缓存。保留旧轨迹中从未发起检索的题。没有调用云端模型重新生成回复，不能据此计算新回答的准确率。",
        "",
        "| 配置 | 首轮证据齐全 | 多轮齐全 | 仅门控放行轮次齐全 | 无答案任一轮放行 | 超范围候选题数 | 实际检索轮数 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, r in [("E0 原流程", old), ("E1 末轮原问", retry), ("E5 条件核验", new)]:
        lines.append(
            f"| {label} | {frac(r['first'], r['n'])} | {frac(r['complete'], r['n'])} | {frac(r['gated'], r['n'])} | {frac(r['negative_gate'], r['neg'])} | {r['outside']} | {r['searches']} |"
        )
    lines += [
        "",
        f"E0 与历史记录相比，有序父块或放行结果变化 {old['changed']} 题。E5 相对本轮 E0 多轮齐全新增 {ids(m['gained'])}，丢失 {ids(m['lost'])}。",
        "",
        f"E1 相对本轮 E0 多轮齐全新增 {ids(m['retry_gained'])}，丢失 {len(m['retry_lost'])} 题。E1 只在用到最后一轮时切换到原问，并保留可信的客户端、角色与日期。",
        "",
        f"原问可找齐、旧 Agent 最终引用未找齐的 {len(new['recovered']) + len(new['remaining'])} 道题中，E5 重新检索的候选找齐 {len(new['recovered'])} 题，题号为 {ids(new['recovered'])}。仍缺证据的为 {ids(new['remaining'])}。可答题中没有发起检索的为 {ids(new['absent'])}。",
        "",
        "候选变化会影响模型后续决策，本回放无法观测这种反馈，也不评估引用提交、拒答和生成质量。无答案题的门控统计只代表相关候选被放行。",
        "",
        "[原始轨迹](../../creatorops_m14/paired.jsonl) · [回放轨迹](replay.jsonl) · [指标](metrics.json) · [运行清单](manifest.json)",
    ]
    return "\n".join(lines) + "\n"


async def run(out: Path) -> None:
    require_historical_runtime()
    cases = read_cases()
    meta = json.loads((ROOT / "manifest.json").read_text("utf8"))
    original = validate_inputs(
        cases, [json.loads(s) for s in (ROOT / "paired.jsonl").read_text("utf8").splitlines()], meta
    )
    out.mkdir(parents=True, exist_ok=True)
    log = out / "replay.jsonl"
    rows = load_rows(log)
    done = {(r["id"], r["policy"]) for r in rows}
    jobs = []
    for phase in (POLICIES[:2], POLICIES[2:]):
        ordered = [(q, p) for q in cases for p in phase]
        random.Random(1516).shuffle(ordered)
        jobs.extend((q, p) for q, p in ordered if (q["id"], p.name) not in done)
    if jobs:
        with live() as (pipe, info), log.open("a", encoding="utf8") as stream:
            config = asdict(replace(pipe.default_config, use_cache=False))
            if info["children_sha256"] != meta["children_sha256"] or config != meta["config"]:
                raise ValueError("M14 corpus or config differs")
            write_once(
                out / "manifest.json",
                dict(
                    **info,
                    source=digest(original),
                    cases=digest(cases),
                    order_seed=1516,
                    config=config,
                    policy_source=policy_source(),
                ),
            )
            for q, p in jobs:
                row = await replay(q, original[q["id"]], p, pipe)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                rows.append(row)
                if len(rows) % 50 == 0:
                    print("completed", len(rows), flush=True)
    metrics = summarize_replay(rows, cases)
    write_json(out / "metrics.json", metrics)
    (out / "summary_report.md").write_text(report(metrics), encoding="utf8")
    print(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT / "m14_replay")
    asyncio.run(run(parser.parse_args().out))
