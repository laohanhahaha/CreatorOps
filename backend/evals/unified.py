"""Run original suites through the same service and append resumable per-case records."""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sqlite3
import time
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

import httpx

from creator_ops.config import get_settings
from creator_ops.data_sources import KuaiRecRepository
from creator_ops.graphs import CreatorAssistantService
from creator_ops.memory import LongTermMemoryStore
from creator_ops.models import OpenAICompatibleChatClient
from creator_ops.platform import PlatformRepository
from evals.creatorops_bench import reference, runtime, scoring
from evals.creatorops_boundary import runner as boundary
from evals.multi_agent import runner as ma

OUT = Path(__file__).parent / "results" / "unified_v1"


def catalog():
    wording = json.loads((runtime.HERE / "wording.json").read_text("utf8"))
    for suite, items in [
        ("bench", runtime.cases()),
        ("rewrite", runtime.run_cases(dict(wording=wording, wording_hash=runtime.digest(wording)))),
    ]:
        for c in items:
            yield suite, c["id"], c
    for c in boundary.load_cases_jsonl(boundary.CASES_PATH):
        offline = c["category"] in {"agent_fault_boundary", "isolation_permission_boundary"}
        yield "controls" if offline else "boundary", c["case_id"], c
    for suite, items in [("agent", ma.MULTI_AGENT_EVAL_CASES), ("accept", ma.ACCEPTANCE_SCENARIOS)]:
        for c in items:
            yield suite, c.case_id, c


def live_spec(suite, c) -> runtime.Row:
    if suite in ("boundary", "controls"):
        return c
    if suite in ("agent", "accept"):
        return dict(
            case_id=c.case_id,
            preconditions=dict(creator_id=c.creator_id),
            conversation_history=[dict(q=q) for q in c.turns],
        )
    return dict(
        case_id=c["id"],
        preconditions=dict(creator_id=c["creator"], as_of_date=c["as_of"]),
        conversation_history=[dict(turn=i, q=t["q"]) for i, t in enumerate(c["turns"], 1)],
    )


def fingerprint(spec):
    turns = spec.get("conversation_history") or [dict(q=spec.get("user_query"))]
    return runtime.digest(
        [
            spec.get("preconditions"),
            spec.get("fixture") or {},
            [(t["q"], bool(t.get("new_session"))) for t in turns],
        ]
    )


def options(mem: sqlite3.Connection) -> runtime.Row:
    mem.row_factory = sqlite3.Row
    return dict(
        enable_llm_reflection=True,
        enable_long_term_memory=True,
        long_term_memory=LongTermMemoryStore(mem),
        max_parallel_workers=4,
    )


async def evaluate(job, pool, provider, refs, gt):
    suite, cid, c = job
    spec = live_spec(suite, c)
    with closing(sqlite3.connect(":memory:", check_same_thread=False)) as mem:
        kwargs = options(mem)
        if suite in ("agent", "accept"):
            with closing(runtime.readonly(0)) as p, closing(runtime.readonly(1)) as k:
                service = CreatorAssistantService(
                    PlatformRepository(p),
                    pool.get_pipeline(runtime.DBS[0]),
                    llm_client=provider,
                    kuairec_repo=KuaiRecRepository(k),
                    **kwargs,
                )
                async with asyncio.timeout(240 * len(c.turns)):
                    score, turns = await ma.execute_case_on_arm(
                        c, "F_adaptive_reflection_memory", service
                    )
                return dict(
                    passed=score.task_success,
                    elapsed_ms=score.latency_ms,
                    tokens=score.total_tokens,
                    score=score.to_dict(),
                    run=dict(turns=turns),
                )
        if suite == "controls":
            call = (
                boundary.execute_fault_case
                if c["category"] == "agent_fault_boundary"
                else boundary.execute_isolation_case
            )
            row = await call(c)
        else:
            row = await boundary.execute_live_case(
                spec, 1, pool, provider, timeout=240, service_options=kwargs
            )
        with closing(boundary.open_ro(boundary._resolve_dbs_for_case(spec)[0])) as db:
            if suite in ("bench", "rewrite"):
                row.update(id=cid, variant="adaptive", session=row["session_id"])
                if row.get("infrastructure_error"):
                    row["error"] = "infrastructure_error"
                score = (
                    scoring.score_session(c, refs[cid], row, db)
                    if not any(t.get("unhandled_exception") for t in row["turns"])
                    else dict(passed=False, failed=["exception"])
                )
            else:
                score = boundary.score_case_run(c, gt.get(cid, {}), row, kb_db=db)
        return dict(
            passed=score["passed"],
            elapsed_ms=row["elapsed_ms"],
            tokens=row.get("usage", {}).get("total_tokens", 0),
            score=score,
            run=row,
        )


async def run(args):
    jobs = list(catalog())
    refs = reference.gold()
    gt = boundary.load_ground_truth()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    config = get_settings()
    pool = boundary.SharedRetrievalPool(args.mode)
    manifest = []
    for suite, cid, c in jobs:
        spec = live_spec(suite, c)
        manifest.append(
            dict(
                suite=suite,
                id=cid,
                input_hash=fingerprint(spec),
                split=spec.get("split"),
                definition=asdict(c) if not isinstance(c, dict) else c,
            )
        )
    meta = dict(
        model=config.llm_model, mode=args.mode, reflection=True, memory="case-local", jobs=manifest
    )
    file = out / "manifest.json"
    if file.exists() and json.loads(file.read_text("utf8")) != json.loads(json.dumps(meta)):
        raise ValueError("Suite or configuration changed. Use a fresh output path.")
    runtime.save(file, meta)
    paths = out / "runs.jsonl"
    seen = {(r["suite"], r["id"]) for r in runtime.load_rows(paths)}
    jobs = [j for j in jobs if j[:2] not in seen]
    random.Random(233).shuffle(jobs)
    jobs.sort(key=lambda j: j[0] != "controls")
    print("pending", len(jobs), flush=True)
    limit = asyncio.Semaphore(args.workers)
    async with httpx.AsyncClient(timeout=120) as http:
        client = OpenAICompatibleChatClient(
            config.llm_model, base_url=config.llm_base_url, http_client=http
        )

        async def worker(job):
            async with limit:
                suite, cid, _ = job
                t = time.perf_counter()
                try:
                    res = await evaluate(job, pool, client, refs, gt)
                except Exception as exc:
                    import traceback

                    traceback.print_exc(limit=4)
                    res = dict(
                        passed=False,
                        error=type(exc).__name__,
                        elapsed_ms=1000 * (time.perf_counter() - t),
                    )
                record = dict(suite=suite, id=cid, **res)
                with paths.open("a", encoding="utf8") as f:
                    f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
                seen.add((suite, cid))
                print(len(seen), suite, cid, res["passed"], res.get("tokens"), flush=True)

        try:
            await asyncio.gather(*(worker(j) for j in jobs if j[0] == "controls"))
            for path in {
                boundary._resolve_dbs_for_case(live_spec(s, c))[0]
                for s, _, c in jobs
                if s != "controls"
            }:
                pool.get_pipeline(path)
            await asyncio.gather(*(worker(j) for j in jobs if j[0] != "controls"))
        finally:
            pool.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--mode", choices=["exact", "bm25"], default="exact")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--suite", choices=["original", "paired", "report", "all"], default="report"
    )
    parser.add_argument("--paired-dir", type=Path)
    parser.add_argument("--retries", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1 or args.retries < 0:
        parser.error("workers must be positive and retries non-negative")
    paired = args.paired_dir or args.out / (
        "sol" if (args.out / "sol" / "paired_manifest.json").exists() else "paired"
    )
    if args.suite in ("original", "all"):
        asyncio.run(run(args))
    if args.suite in ("paired", "all"):
        from evals.orchestration_ablation import run as run_paired

        asyncio.run(run_paired(argparse.Namespace(**{**vars(args), "out": paired})))
    if args.suite in ("report", "all"):
        from evals.unified_report import create

        create(args.out, paired)
