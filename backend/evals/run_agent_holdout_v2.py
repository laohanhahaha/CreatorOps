"""Evaluate frozen comments via Stratum, skipping previously recorded attempts on resume."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sqlite3
import tempfile
import time
from dataclasses import asdict
from datetime import UTC, datetime
from getpass import getpass
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx

from creator_ops.config import get_settings
from creator_ops.db.schema import init_db
from creator_ops.graphs import CreatorAgentService
from creator_ops.models import LLMRequest, LLMResponse, OpenAICompatibleChatClient
from creator_ops.rag.ingestion import KnowledgeIndexer
from creator_ops.rag.models import Qwen3Embedder, Qwen3Reranker
from creator_ops.rag.pipeline import RAGPipeline
from creator_ops.rag.storage import MilvusChunkStore
from evals.run_holdout_v2 import OUT, SHA, SPECS, dataset

DEST = OUT.parent / "agent_flash_v2"
MODEL = "deepseek/deepseek-flash"
URL = "https://api.deepseek.com/v1"
E4 = SPECS[4].config
Row = dict[str, Any]


class FlashChatClient(OpenAICompatibleChatClient):
    def __init__(self, http: httpx.AsyncClient, api_key: str) -> None:
        super().__init__(MODEL, base_url=URL, api_key=api_key, http_client=http)
        self.calls: list[LLMResponse] = []

    async def complete(self, request: LLMRequest, **kwargs: Any) -> LLMResponse:
        if request.model.key != MODEL or request.model.base_url != URL:
            raise ValueError("Unexpected model or endpoint")
        resp = await super().complete(request, **kwargs)
        self.calls.append(resp)
        return resp


async def evaluate(
    q: Row, key: str, conn: sqlite3.Connection, pipe: RAGPipeline, http: httpx.AsyncClient
) -> Row:
    client = FlashChatClient(http, key)
    service = CreatorAgentService(conn, pipe, model=MODEL, base_url=URL, llm_client=client)
    started = time.perf_counter()
    row: Row = dict(id=q["id"], error=None)
    try:
        async with asyncio.timeout(240):
            result = await service.triage_comment(
                q["question"], video_id=q["scope"], comment_id=q["id"], persist=False
            )
        row.update(
            action=result.action,
            draft=result.draft_text,
            refs=list(result.citation_ids),
            parents=[c["parent_id"] for c in result.citations],
            videos=[c["video_id"] for c in result.citations],
            searches=result.search_rounds,
            hook_rules=[h["rule"] for h in result.hook_blocks],
            skills=result.skills_loaded,
            gaps=len(result.logged_gaps),
            fallback=result.used_fallback,
            usage=asdict(result.usage),
            traces=result.retrieval_traces,
            tools=result.tool_events,
        )
        if not client.calls:
            row["error"] = "no_provider_call"
        else:
            row["stops"] = [m.stop_reason for m in client.calls]
            if client.calls[-1].stop_reason in ("error", "aborted"):
                row["error"] = "provider_error"
    except Exception as exc:
        row["error"] = type(exc).__name__
    row["calls"] = len(client.calls)
    row["ms"] = round((time.perf_counter() - started) * 1000, 2)
    return row


async def batch(
    pending: list[Row],
    key: str,
    conn: sqlite3.Connection,
    pipe: RAGPipeline,
    log: Path,
    concurrency: int,
) -> None:
    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(timeout=90) as http:

        async def one(q: Row) -> Row:
            async with sem:
                row = await evaluate(q, key, conn, pipe, http)
                with log.open("a", encoding="utf8") as f:
                    f.write(json.dumps(row, ensure_ascii=False).replace(key, "[redacted]") + "\n")
                print(
                    row["id"],
                    row["error"] or row.get("action"),
                    row.get("fallback"),
                    row["calls"],
                    row["ms"],
                    flush=True,
                )
                return row

        pilot = await asyncio.gather(*(one(q) for q in pending[:3]))
        if all(r["error"] or r.get("fallback") for r in pilot):
            raise RuntimeError("Pilot failed, stopping before fan-out")
        await asyncio.gather(*(one(q) for q in pending[3:]))


def run(key: str, out: Path = DEST, concurrency: int = 12) -> None:
    import torch

    if concurrency < 1 or not key:
        raise ValueError("Missing key or invalid concurrency")
    videos, docs, cases = dataset()
    cfg = get_settings()
    out.mkdir(parents=True, exist_ok=True)
    log = out / "rows.jsonl"
    meta = out / "meta.json"
    config = dict(
        sha256=SHA,
        model=MODEL,
        thinking="disabled",
        concurrency=concurrency,
        config=asdict(E4),
        device=torch.cuda.get_device_name(),
        models=[cfg.embedding_model, cfg.reranker_model],
        dtype=cfg.model_dtype,
        videos=len(videos),
        documents=len(docs),
        max_turns=8,
        max_searches=2,
    )
    if log.exists():
        saved = json.loads(meta.read_text("utf8"))
        if any(saved[k] != v for k, v in config.items()):
            raise ValueError("Incompatible run settings")
    done = (
        [json.loads(line)["id"] for line in log.read_text("utf8").splitlines()]
        if log.exists()
        else []
    )
    if len(done) != len(set(done)) or not set(done) <= {q["id"] for q in cases}:
        raise ValueError("Invalid checkpoint")
    pending = [q for q in cases if q["id"] not in done]
    if not pending:
        print("All questions have a recorded attempt")
        return
    name = "flash_eval_" + uuid4().hex
    store = MilvusChunkStore(
        uri=cfg.milvus_uri, collection_name=name, dim=cfg.embedding_dim, token=cfg.milvus_token
    )
    emb = Qwen3Embedder(
        cfg.embedding_model, dim=cfg.embedding_dim, device=cfg.model_device, dtype=cfg.model_dtype
    )
    rank = Qwen3Reranker(cfg.reranker_model, device=cfg.model_device, dtype=cfg.model_dtype)
    client = store._get_client()
    with tempfile.TemporaryDirectory() as tmp:
        conn = init_db(Path(tmp) / "holdout.sqlite")
        try:
            index = KnowledgeIndexer(conn, vector_store=store, embedder=emb)
            for video in videos:
                index.upsert_video(video)
            for doc in docs:
                index.index_document(doc)
            client.flush(name)
            pipe = RAGPipeline(
                conn, vector_store=store, embedder=emb, reranker=rank, default_config=E4
            )
            pipe.retrieve("warmup")
            if not meta.exists():
                meta.write_text(
                    json.dumps(
                        dict(
                            **config,
                            utc=datetime.now(UTC).isoformat(),
                            milvus=client.get_server_version(),
                            embedding=emb.active_device,
                            reranker=rank.active_device,
                        ),
                        indent=2,
                    ),
                    encoding="utf8",
                )
            print("Ready", len(pending), MODEL, emb.active_device, rank.active_device, flush=True)
            asyncio.run(batch(pending, key, conn, pipe, log, concurrency))
        finally:
            conn.close()
            if client.has_collection(name):
                client.drop_collection(name)
            store.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEST)
    parser.add_argument("--concurrency", type=int, default=12)
    args = parser.parse_args()
    run(
        os.environ.get("DEEPSEEK_API_KEY") or getpass("DeepSeek API key: "),
        args.out,
        args.concurrency,
    )
