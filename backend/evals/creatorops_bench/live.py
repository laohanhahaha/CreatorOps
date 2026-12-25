"""Execute isolated real-model sessions. The runner never sends gold fields to the agent."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx

from creator_ops.config import get_settings
from creator_ops.data_sources import KuaiRecRepository
from creator_ops.graphs import CreatorAssistantService
from creator_ops.models import (
    ChatClient,
    LLMProviderError,
    LLMRequest,
    LLMResponse,
    OpenAICompatibleChatClient,
    TokenUsage,
)
from creator_ops.platform import PlatformRepository
from creator_ops.platform_kb import PlatformRAGPipeline
from evals.creatorops_bench.runtime import (
    HERE,
    Row,
    digest,
    load_rows,
    pipeline,
    readonly,
    run_cases,
    save,
    snapshot,
)

# Predeclared three-run subset spanning the seven types. Other tasks count for Pass@1.
STABILITY = {"K01", "K05", "B01", "Q01", "Q11", "D01", "D05", "A01", "A07", "M01", "C01", "C06"}


class FixedPlanService(CreatorAssistantService):
    """Only cap revisions inside each autonomous invocation. Keep the same initial plan and tools."""

    def _prepare_runtime(self, *args: Any, **kwargs: Any) -> Any:
        ctx, config, state = super()._prepare_runtime(*args, **kwargs)
        return replace(ctx, max_plan_rounds=1), config, state


class Recorder:
    def __init__(self, provider: ChatClient, rates: list[float] | None = None):
        self.provider = provider
        self.rates = rates
        self.model = provider.model
        self.calls: list[Row] = []
        self.usage = TokenUsage()

    async def complete(self, request: LLMRequest, **kwargs: Any) -> LLMResponse:
        entry: Row = {
            "system": digest(request.system_prompt),
            "tools": digest(request.tools),
            "calls": [],
        }
        self.calls.append(entry)
        try:
            response = await self.provider.complete(request, **kwargs)
        except (Exception, asyncio.CancelledError) as exc:
            entry["error"] = type(exc).__name__
            raise
        if self.rates is not None:
            uncached, cached, output = self.rates
            u = response.usage
            hits = min(u.input_tokens, max(u.cache_read_tokens, 0))
            cost = (u.input_tokens - hits) * uncached + hits * cached + u.output_tokens * output
            response = replace(response, usage=replace(u, cost_usd=round(cost / 1e6, 6)))
        self.usage = self.usage.add(response.usage)
        entry["usage"] = response.usage.to_dict()
        for tc in response.tool_calls:
            params = {
                k: v
                for k, v in tc.arguments.items()
                if k
                in {
                    "time_range",
                    "days",
                    "metrics",
                    "metric",
                    "dimensions",
                    "dimension",
                    "contribution_dimension",
                    "exclude_video_ids",
                    "rule_id",
                    "scope",
                    "evidence_ids",
                    "citation_ids",
                    "video_id",
                    "top_k",
                }
            }
            entry["calls"].append(
                dict(name=tc.name, params=params, fingerprint=digest([tc.name, tc.arguments]))
            )
        return response


def compact(r: Row) -> Row:
    result = {
        k: r[k]
        for k in (
            "answer_markdown",
            "creator_id",
            "as_of_date",
            "intent",
            "data_source",
            "used_fallback",
            "timing",
            "tool_events",
            "analysis_context",
            "search_rounds",
            "usage",
            "rule_ids",
            "analysis_plans",
            "skills_loaded",
            "client_version",
            "client_platform",
            "user_role",
        )
    }
    result["blocks"] = [b["rule"] for b in r["hook_blocks"]]
    result["citations"] = [
        {k: c.get(k) for k in ("ref_id", "child_id", "doc_id", "status")} for c in r["citations"]
    ]
    result["eligibility_assessments"] = [
        {
            k: a.get(k)
            for k in (
                "creator_id",
                "rule_id",
                "as_of_date",
                "overall_eligible",
                "criteria",
                "expiring_views_next_3d",
            )
        }
        for a in r["eligibility_assessments"]
    ]
    result["retrieval"] = [
        {
            k: t.get(k)
            for k in ("round", "method", "strategy", "new_parents", "sufficient", "stop_reason")
        }
        for t in r["retrieval_traces"]
    ]
    result["data_evidences"] = []
    for ev in r["data_evidences"]:
        s = ev.get("summary") or {}
        result["data_evidences"].append(
            {
                **{
                    k: ev.get(k)
                    for k in (
                        "evidence_id",
                        "data_source",
                        "operator",
                        "time_range",
                        "dimensions",
                        "filters",
                        "cached",
                    )
                },
                "summary": {
                    k: s.get(k)
                    for k in (
                        "creator_id",
                        "scope",
                        "sample_videos",
                        "excluded_video_ids",
                        "totals",
                        "comparison",
                        "contribution_analysis",
                    )
                    if k in s
                },
            }
        )
    return result


async def session(
    case: Row,
    variant: str,
    attempt: int,
    shared: PlatformRAGPipeline,
    provider: ChatClient,
    timeout: int,
    rates: list[float] | None = None,
) -> Row:
    recorder = Recorder(provider, rates)
    turns: list[Row] = []
    sid = uuid4().hex
    row: Row = dict(id=case["id"], variant=variant, attempt=attempt, session=sid, turns=turns)
    started = time.perf_counter()
    with closing(readonly(0)) as p, closing(readonly(1)) as k:
        cls = FixedPlanService if variant == "fixed" else CreatorAssistantService
        service = cls(
            PlatformRepository(p),
            shared,
            llm_client=recorder,
            kuairec_repo=KuaiRecRepository(k),
            max_search_rounds=1 if variant == "single" else 3,
            auto_rag_followup=variant != "single",
        )
        for turn in case["turns"]:
            offset = len(recorder.calls)
            t0 = time.perf_counter()
            first_ms = None
            deltas = []
            result = None
            try:
                async with asyncio.timeout(timeout):
                    async for event in service.ask_stream(
                        turn["q"],
                        creator_id=case["creator"],
                        as_of_date=case["as_of"],
                        session_id=sid,
                    ):
                        if event["event"] == "token":
                            if first_ms is None:
                                first_ms = round((time.perf_counter() - t0) * 1000, 2)
                            deltas.append(event["data"]["delta"])
                        elif event["event"] == "result":
                            result = compact(event["data"])
                if not result:
                    raise RuntimeError("missing result")
                result.update(
                    first_ms=first_ms,
                    stream_match="".join(deltas) == result["answer_markdown"],
                    requests=recorder.calls[offset:],
                    elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
                )
                turns.append(result)
                if not result["usage"]["total_tokens"]:
                    row["error"] = "NoModelUsage"
                    break
            except Exception as exc:
                row.update(error=type(exc).__name__, partial_requests=recorder.calls[offset:])
                if isinstance(exc, LLMProviderError):
                    row["provider_status"] = exc.status_code
                break
    row.update(
        usage=recorder.usage.to_dict(), elapsed_ms=round((time.perf_counter() - started) * 1000, 2)
    )
    return row


def schedule(items: list[Row], repeats: str, paired: bool) -> list[tuple[Row, str, int]]:
    jobs = []
    for a in range(1, 4 if repeats != "once" else 2):
        for c in items:
            if a > 1 and repeats == "subset" and c["id"] not in STABILITY:
                continue
            variants = ["full"]
            if paired and a == 1:
                if c["id"].startswith("C") or c["id"] in {"K05", "K08", "B01", "B05"}:
                    variants.append("single")
                if c["id"].startswith("A"):
                    variants.append("fixed")
                if int(c["id"][1:]) % 2 == 0:
                    variants.reverse()
            jobs.extend((c, v, a) for v in variants)
    return jobs


async def run(args: argparse.Namespace) -> None:
    cfg = get_settings()
    options: Row = {}
    if getattr(args, "rephrased", False):
        questions = json.loads((HERE / "wording.json").read_text("utf8"))
        options.update(wording=questions, wording_hash=digest(questions))
    rates = getattr(args, "rates", None)
    if rates is not None:
        if len(rates) != 3 or not all(math.isfinite(v) and v >= 0 for v in rates) or not any(rates):
            raise ValueError("Supply non-negative USD rates for uncached input, cache and output")
        options["usd_per_million"] = list(rates)
    items = [c for c in run_cases(options) if not args.ids or c["id"] in args.ids]
    if args.ids and len(items) != len(set(args.ids)):
        raise ValueError("Unknown task ID")
    jobs = schedule(items, args.repeats, args.paired)
    meta = {
        **snapshot(),
        **options,
        "mode": args.mode,
        "model": cfg.llm_model,
        "workers": args.workers,
        "timeout": args.timeout,
        "models": [cfg.embedding_model, cfg.reranker_model] if args.mode == "exact" else [],
        "schedule": [[c["id"], v, a] for c, v, a in jobs],
        "runner": digest(
            [
                Path(__file__).read_text("utf8"),
                Path(__file__).with_name("runtime.py").read_text("utf8"),
            ]
        ),
    }
    path = args.out / "runs.jsonl"
    manifest = args.out / "manifest.json"
    if (path.exists() and not manifest.exists()) or (
        manifest.exists() and json.loads(manifest.read_text("utf8")) != meta
    ):
        raise ValueError(
            "Snapshot, model, runner or schedule changed. Choose another --out directory."
        )
    save(manifest, meta)
    if getattr(args, "plan_only", False):
        print(f"Prepared {len(jobs)} sessions. No model or retrieval calls.")
        return
    rows = load_rows(path)
    done = {(r["id"], r["variant"], r["attempt"]) for r in rows}
    if len(rows) != len(done):
        raise ValueError("duplicate runs")
    if len(done) == len(jobs):
        return
    pending = iter((c, v, a) for c, v, a in jobs if (c["id"], v, a) not in done)
    spent = sum(r["usage"]["cost_usd"] for r in rows)
    failed = 0
    stop_dispatch = asyncio.Event()
    with closing(readonly(0)) as db, path.open("a", encoding="utf8") as log:
        shared = pipeline(db, args.mode)
        print(
            "ready",
            len(jobs),
            cfg.llm_model,
            args.mode,
            getattr(shared.embedder, "active_device", ""),
            flush=True,
        )
        async with httpx.AsyncClient(timeout=90) as http:
            provider = OpenAICompatibleChatClient(
                cfg.llm_model, base_url=cfg.llm_base_url, http_client=http
            )

            async def worker() -> None:
                nonlocal spent, failed
                for c, v, a in pending:
                    if spent >= args.budget or failed >= 3 or stop_dispatch.is_set():
                        return
                    r = await session(c, v, a, shared, provider, args.timeout, rates)
                    log.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
                    log.flush()
                    done.add((c["id"], v, a))
                    spent += r["usage"]["cost_usd"]
                    if r.get("provider_status") in {401, 402, 403}:
                        stop_dispatch.set()
                    failed = failed + 1 if not r["usage"]["total_tokens"] else 0
                    print(
                        len(done),
                        c["id"],
                        v,
                        a,
                        r.get("error", "ok"),
                        r["usage"]["total_tokens"],
                        round(spent, 5),
                        flush=True,
                    )

            async with asyncio.TaskGroup() as group:
                for _ in range(args.workers):
                    group.create_task(worker())
    if len(done) != len(jobs):
        raise SystemExit(
            "Stopped at estimated cost limit or repeated service failures. Incomplete run."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--mode", choices=["exact", "bm25"], default="exact")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--repeats", choices=["once", "subset", "all"], default="once")
    parser.add_argument("--paired", action="store_true")
    parser.add_argument(
        "--rephrased", action="store_true", help="Use 35 rephrased A/D questions in a separate run"
    )
    parser.add_argument(
        "--rates",
        type=float,
        nargs=3,
        metavar=("INPUT", "CACHED", "OUTPUT"),
        help="Custom estimated USD per million tokens, scoped to this benchmark",
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Freeze the schedule and input fingerprints without calling any provider.",
    )
    parser.add_argument("--timeout", type=int, default=210)
    parser.add_argument(
        "--budget",
        type=float,
        default=2.0,
        help="Estimated USD stop threshold between tasks, excludes in-flight work",
    )
    asyncio.run(run(parser.parse_args()))
