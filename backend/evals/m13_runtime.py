"""Shared read-only Milvus + Qwen3 setup for CreatorOps evaluations."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from creator_ops.config import get_settings
from creator_ops.platform_kb import PlatformChunkFilter, PlatformMilvusStore, PlatformRAGPipeline
from creator_ops.rag.models import Qwen3Embedder, Qwen3Reranker

RESULTS = Path(__file__).parent / "results"
OUT = Path(os.environ.get("CREATOROPS_M13_OUT") or RESULTS / "creatorops_m13")
Row = dict[str, Any]


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def readonly() -> sqlite3.Connection:
    conn = sqlite3.connect(
        get_settings().resolved_sqlite_path().as_uri() + "?mode=ro",
        uri=True,
        check_same_thread=False,
    )
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def live() -> Iterator[tuple[PlatformRAGPipeline, Row]]:
    import torch

    cfg = get_settings()
    conn = readonly()
    store = PlatformMilvusStore(
        uri=cfg.milvus_uri,
        collection_name=cfg.platform_milvus_collection,
        dim=cfg.embedding_dim,
        token=cfg.milvus_token,
    )
    try:
        children = list(
            conn.execute("SELECT child_id,status,text FROM platform_kb_children ORDER BY child_id")
        )
        milvus = store._get_client()
        ids = milvus.query(
            collection_name=cfg.platform_milvus_collection,
            filter="",
            output_fields=["child_id", "status"],
            limit=4096,
        )
        if not children or {(r["child_id"], r["status"]) for r in ids} != {
            (r[0], r[1]) for r in children
        }:
            raise ValueError("Milvus and SQLite child IDs or statuses differ")
        emb = Qwen3Embedder(
            cfg.embedding_model,
            dim=cfg.embedding_dim,
            device=cfg.model_device,
            dtype=cfg.model_dtype,
            max_length=cfg.embedding_max_length,
        )
        rr = Qwen3Reranker(
            cfg.reranker_model,
            device=cfg.model_device,
            dtype=cfg.model_dtype,
            max_length=cfg.reranker_max_length,
        )
        pipe = PlatformRAGPipeline(conn, vector_store=store, embedder=emb, reranker=rr)
        pipe.retrieve("预热 创作中心", chunk_filter=PlatformChunkFilter(user_role="creator"))
        metadata = dict(
            device=torch.cuda.get_device_name(),
            embedding=emb.active_device,
            reranker=rr.active_device,
            milvus=milvus.get_server_version(),
            models=[cfg.embedding_model, cfg.reranker_model],
            children=len(ids),
            children_sha256=digest([tuple(r) for r in children]),
        )
        print(metadata, flush=True)
        yield pipe, metadata
    finally:
        store.close()
        conn.close()
