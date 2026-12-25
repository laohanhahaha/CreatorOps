"""Measure the real Studio Agent and original-query RAG on identical M13 fixtures.

A fresh service per case receives only the question and the authenticated scope.
No reference labels, categories or preferred tools are included in the prompt.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sqlite3
import threading
from contextlib import closing
from dataclasses import asdict, replace
from datetime import date
from enum import IntEnum
from pathlib import Path
from typing import Any

import httpx

from creator_ops.config import get_settings
from creator_ops.domain import derive_user_role
from creator_ops.graphs import CreatorAssistantService
from creator_ops.models import OpenAICompatibleChatClient
from creator_ops.platform import PlatformRepository
from creator_ops.platform_kb import PlatformChunkFilter, PlatformRAGPipeline
from creator_ops.platform_kb.types import PlatformRetrievalResult
from evals.m13_runtime import RESULTS, Row, digest, live, readonly
from evals.run_m13_retrieval import allowed

del date

ROOT = RESULTS / "creatorops_m14"
SOURCE = RESULTS / "creatorops_m13"


class SearchPolicy(IntEnum):
    """Historical M14-M17 arm labels preserved for archived evaluation report scripts."""

    LEGACY = 0
    ORIGINAL_RETRY = 1
    FUSION = 2
    COVERAGE = 3
    STOP = 4
    VERIFIED = 5
    ABSTAIN = 6
    REWRITE = 7


def require_historical_runtime() -> None:
    """Prevent charging live requests to obsolete experiment labels after migration."""
    raise RuntimeError(
        "Archived M14–M17 SearchPolicy runs are disabled. LangGraph does not implement "
        "the historical arms. Use the existing report readers for archived results."
    )


class Transport:
    """Shared httpx connection pool wrapper for concurrent LangGraph eval runs."""

    def __init__(self, pool: httpx.AsyncClient) -> None:
        self.pool = pool

    def make_client(self, model: str, *, base_url: str | None = None) -> OpenAICompatibleChatClient:
        return OpenAICompatibleChatClient(model, base_url=base_url, http_client=self.pool)


class DeviceRepository(PlatformRepository):
    """Read-only synthetic fixture. A creator can use a different client version."""

    def __init__(self, db: sqlite3.Connection, scope: PlatformChunkFilter) -> None:
        super().__init__(db)
        self.scope = scope

    def get_creator_profile(self, creator_id: str) -> Row | None:
        p = super().get_creator_profile(creator_id)
        if p is None:
            return None
        if derive_user_role(p) != self.scope.user_role:
            raise ValueError("Role mismatch")
        return {
            **p,
            "client_platform": self.scope.client_platform,
            "client_version": self.scope.client_version,
        }


def accounts(db: sqlite3.Connection, cases: list[Row]) -> dict[str, Row]:
    profiles = [
        dict(r)
        for r in db.execute(
            "SELECT creator_id,client_platform,client_version,tier,is_real_name_verified,is_incentive_enabled FROM creators ORDER BY creator_id"
        )
    ]
    mapping = {}
    for q in cases:
        f = q["filt"]

        def distance(p: Row, scoped: Row = f) -> tuple[bool, bool]:
            return p["client_platform"] != scoped["client_platform"], p["client_version"] != scoped[
                "client_version"
            ]

        pick = min((p for p in profiles if derive_user_role(p) == f["user_role"]), key=distance)
        mapping[q["id"]] = dict(creator_id=pick["creator_id"], device_override=any(distance(pick)))
    return mapping


def capture(
    r: PlatformRetrievalResult,
    scope: PlatformChunkFilter,
    round_no: int,
    actual: PlatformChunkFilter,
) -> Row:
    refs = [
        dict(
            ref=f"P{round_no}-C{i}",
            doc=c.doc_id,
            parent=c.parent_id,
            child=c.child_id,
            text=c.parent_content,
            allowed=allowed(c, scope),
            score=c.rerank_score,
        )
        for i, c in enumerate(r.citations, 1)
    ]
    return dict(
        query=r.query,
        executed=list(r.trace.executed_queries),
        filters=asdict(actual),
        gate=r.has_sufficient_evidence,
        evidence=r.evidence,
        refs=refs,
    )


class SearchLog(PlatformRAGPipeline):
    """Observe only successful tool results and compare them with the authenticated scope."""

    def __init__(
        self, pipe: PlatformRAGPipeline, lock: threading.Lock, scope: PlatformChunkFilter
    ) -> None:
        super().__init__(
            pipe.conn,
            vector_store=pipe.vector_store,
            embedder=pipe.embedder,
            reranker=pipe.reranker,
            default_config=replace(pipe.default_config, use_cache=False),
            adaptive_rerank=pipe.adaptive_rerank,
            verify_evidence=pipe.verify_evidence,
        )
        self.lock = lock
        self.scope = scope
        self.log: list[Row] = []

    def retrieve(self, query: str, **kwargs: Any) -> PlatformRetrievalResult:
        with self.lock:
            r = super().retrieve(query, **kwargs)
        self.log.append(capture(r, self.scope, len(self.log) + 1, kwargs["chunk_filter"]))
        return r


async def run_one(
    q: Row,
    who: Row,
    db: sqlite3.Connection,
    pipe: PlatformRAGPipeline,
    lock: threading.Lock,
    registry: Transport,
    *,
    policy: SearchPolicy = SearchPolicy.REWRITE,
) -> Row:
    require_historical_runtime()
    cfg = get_settings()
    f = PlatformChunkFilter(**q["filt"])
    if f.category or f.categories:
        raise ValueError("Gold category must not be given to the baseline")
    tracker = SearchLog(pipe, lock, f)
    plain = await asyncio.to_thread(
        tracker.retrieve, q["query"], chunk_filter=f, creator_id=who["creator_id"]
    )
    direct = tracker.log.pop()
    service = CreatorAssistantService(
        DeviceRepository(db, f),
        tracker,
        model=cfg.llm_model,
        base_url=cfg.llm_base_url,
        llm_client=registry.make_client(cfg.llm_model, base_url=cfg.llm_base_url),
    )
    answer = await service.ask(q["query"], creator_id=who["creator_id"], as_of_date=f.effective_on)
    if (answer.user_role, answer.client_platform, answer.client_version, answer.as_of_date) != (
        f.user_role,
        f.client_platform,
        f.client_version,
        f.effective_on,
    ):
        raise ValueError("Agent and baseline have different contexts")
    if len(tracker.log) != len(answer.retrieval_traces):
        raise ValueError("Lost a retrieval event")
    refs = {ref["ref"]: ref for item in tracker.log for ref in item["refs"]}
    for c in answer.citations:
        ref = refs[c["ref_id"]]
        if (ref["parent"], ref["doc"], ref["text"]) != (
            c["parent_id"],
            c["doc_id"],
            c["parent_content"],
        ):
            raise ValueError("Final reference does not resolve to tool output")
    if len(answer.citations) != len(answer.citation_ids):
        raise ValueError("Unresolved final reference")
    return dict(
        id=q["id"],
        **who,
        direct=direct,
        direct_ms=plain.trace.timings_ms["total"],
        rounds=tracker.log,
        policy=policy.name,
        strategy=[
            {k: t[k] for k in ("strategy", "new_parents", "coverage", "rewrite_refs") if k in t}
            for t in answer.retrieval_traces
        ],
        reused=sum(e["op"] == "reuse_search" for e in answer.tool_events),
        stopped=sum(e["op"] == "no_gain_stop" for e in answer.tool_events),
        final=list(answer.citation_ids),
        answer=answer.answer_markdown,
        intent=answer.intent,
        skills=answer.skills_loaded,
        fallback=answer.used_fallback,
        abstention=next((e["abstention"] for e in answer.tool_events if "abstention" in e), None),
        blocks=[b["rule"] for b in answer.hook_blocks],
        searches=answer.search_rounds,
        latency_ms=answer.latency_ms,
        usage=answer.usage.to_dict(),
        llm_calls=sum(e["kind"] == "llm_call" for e in answer.timing["events"]),
        retries=sum(e["kind"] == "retry_attempt" for e in answer.timing["events"]),
        retry_reasons=[
            e["reason"] for e in answer.timing["events"] if e["kind"] == "retry_attempt"
        ],
    )


def read_cases() -> list[Row]:
    cases = json.loads((SOURCE / "retrieval_cases.json").read_text(encoding="utf8"))
    meta = json.loads((SOURCE / "retrieval_meta.json").read_text(encoding="utf8"))
    if digest(cases) != meta["cases"] or len({q["id"] for q in cases}) != len(cases):
        raise ValueError("M13 labels are not intact")
    return cases


async def run(out: Path, workers: int, limit: int | None = None) -> None:
    require_historical_runtime()
    if not 1 <= workers <= 20:
        raise ValueError("Use 1 to 20 evaluation workers")
    cases = read_cases()
    out.mkdir(exist_ok=True, parents=True)
    manifest = out / "manifest.json"
    log = out / "paired.jsonl"
    done = (
        {json.loads(line)["id"] for line in log.read_text(encoding="utf8").splitlines()}
        if log.exists()
        else set()
    )
    order = list(cases)
    random.Random(1414).shuffle(order)
    todo = [q for q in order if q["id"] not in done][:limit]
    if not todo:
        return
    pending = iter(todo)
    lock = threading.Lock()
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(180, connect=30),
        limits=httpx.Limits(
            max_connections=workers, max_keepalive_connections=workers, keepalive_expiry=60
        ),
    ) as pool:
        registry = Transport(pool)
        with live() as (pipe, info), log.open("a", encoding="utf8") as stream:
            meta = json.loads((SOURCE / "retrieval_meta.json").read_text(encoding="utf8"))
            config = asdict(replace(pipe.default_config, use_cache=False))
            if info["children_sha256"] != meta["children_sha256"] or config != meta["config"]:
                raise ValueError("Knowledge base or retrieval config changed from M13")
            mapping = accounts(pipe.conn, cases)
            spec = dict(
                **info,
                cases=digest(cases),
                config=config,
                accounts=digest(mapping),
                model=get_settings().llm_model,
                workers=workers,
                order_seed=1414,
            )
            if manifest.exists() and json.loads(manifest.read_text(encoding="utf8")) != spec:
                raise ValueError("Manifest differs from previous run")
            manifest.write_text(json.dumps(spec, indent=2), encoding="utf8")

            async def worker() -> None:
                with closing(readonly()) as db:
                    for q in pending:
                        try:
                            async with asyncio.timeout(480):
                                row = await run_one(q, mapping[q["id"]], db, pipe, lock, registry)
                        except (TimeoutError, httpx.HTTPError) as error:
                            print("Transport failure", q["id"], type(error).__name__, flush=True)
                            continue
                        if row["fallback"] and not row["usage"]["total_tokens"]:
                            print("Model unavailable", q["id"], flush=True)
                            return
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                        stream.flush()
                        done.add(q["id"])
                        if len(done) % 10 == 0 or len(done) < 4:
                            print(
                                len(done), q["id"], row["searches"], row["latency_ms"], flush=True
                            )

            async with asyncio.TaskGroup() as tg:
                for _ in range(workers):
                    tg.create_task(worker())
    if set(q["id"] for q in todo) - done:
        raise RuntimeError("Incomplete transport requests, rerun to resume")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    asyncio.run(run(args.out, args.workers, args.limit))
