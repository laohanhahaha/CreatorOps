"""Unit tests for M5 Dynamic Batching, Versioned Semantic Cache invalidation, and Async Queue backpressure."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from creator_ops.api.main import create_app
from creator_ops.config import Settings
from creator_ops.db.schema import init_db
from creator_ops.rag.ingestion import KnowledgeIndexer
from creator_ops.rag.models import RerankItem, RerankResult
from creator_ops.rag.pipeline import RAGPipeline
from creator_ops.rag.storage import ChunkFilter
from creator_ops.rag.types import DocumentInput, RetrievalResult
from creator_ops.serving import (
    AsyncCommentQueue,
    CommentJobItem,
    DynamicBatchEmbedder,
    DynamicBatchReranker,
    QueueBackpressureError,
    VersionedSemanticCache,
)
from creator_ops.workflow import ReviewWorkflowService
from tests.test_rag_m1 import FakeEmbedder, InMemoryVectorStore


class SlowBatchAwareEmbedder(FakeEmbedder):
    """Simulates brief GPU forward pass so concurrent callers coalesce into batches."""

    def embed_queries(
        self, queries: Sequence[str], *, instruction: str | None = None
    ) -> list[list[float]]:
        time.sleep(0.015)
        return super().embed_queries(queries, instruction=instruction)


class SlowBatchAwareReranker:
    """Implements `score_pairs` so DynamicBatchReranker flattens cross-request pairs."""

    def score_pairs(
        self, pairs: Sequence[tuple[str, str]], *, instruction: str | None = None
    ) -> list[float]:
        del instruction
        time.sleep(0.015)
        scores: list[float] = []
        for q, doc in pairs:
            overlap = sum(1 for ch in set(q) if ch in doc)
            scores.append(min(0.99, overlap / max(1, len(set(q)))))
        return scores

    def rerank(
        self,
        query: str,
        items: Sequence[RerankItem],
        *,
        top_k: int | None = None,
        instruction: str | None = None,
    ) -> list[RerankResult]:
        scores = self.score_pairs([(query, it.text) for it in items], instruction=instruction)
        ranked = [
            RerankResult(item_id=it.item_id, index=idx, score=sc)
            for idx, (it, sc) in enumerate(zip(items, scores, strict=True))
        ]
        ranked.sort(key=lambda r: (-r.score, r.index))
        return ranked[:top_k] if top_k is not None else ranked


def test_dynamic_batch_embedder_and_reranker_coalesce_concurrent_calls() -> None:
    emb = DynamicBatchEmbedder(SlowBatchAwareEmbedder(dim=32), max_batch_size=32, max_wait_ms=25.0)
    rr = DynamicBatchReranker(SlowBatchAwareReranker(), max_batch_pairs=32, max_wait_ms=25.0)
    try:
        with ThreadPoolExecutor(max_workers=10) as pool:
            emb_futs = [pool.submit(emb.embed_queries, [f"query {i} 显存优化"]) for i in range(10)]
            emb_out = [f.result() for f in emb_futs]
        assert len(emb_out) == 10
        assert all(len(v[0]) == 32 for v in emb_out)
        emb_stats = emb.stats()
        assert emb_stats["total_requests"] == 10
        assert emb_stats["total_batches"] < 10
        assert emb_stats["max_batch_seen"] >= 2

        items = [RerankItem("a", "vLLM 显存优化 AWQ"), RerankItem("b", "背景音乐 BGM")]
        with ThreadPoolExecutor(max_workers=8) as pool:
            rr_futs = [pool.submit(rr.rerank, f"vLLM 显存 {i}", items, top_k=2) for i in range(8)]
            rr_out = [f.result() for f in rr_futs]
        assert len(rr_out) == 8
        assert all(res[0].item_id == "a" for res in rr_out)
        rr_stats = rr.stats()
        assert rr_stats["total_requests"] == 8
        assert rr_stats["total_batches"] < 8
        assert rr_stats["max_pairs_seen"] >= 4
    finally:
        emb.close()
        rr.close()


def test_versioned_semantic_cache_hits_and_invalidates_on_errata(tmp_path: Path) -> None:
    conn = init_db(tmp_path / "cache.sqlite")
    vec_store = InMemoryVectorStore()
    embedder = FakeEmbedder(dim=32)
    reranker = SlowBatchAwareReranker()
    cache: VersionedSemanticCache[RetrievalResult] = VersionedSemanticCache(
        similarity_threshold=0.92, max_entries=100
    )

    indexer = KnowledgeIndexer(conn, vector_store=vec_store, embedder=embedder)
    review_svc = ReviewWorkflowService(conn, indexer)
    indexer.index_document(
        DocumentInput(
            doc_id="ep02_res",
            video_id="ep02",
            source_type="resource_link",
            title="旧脚本链接",
            content="第 2 期 Ollama 配套脚本在旧 Gitee 仓库下载。",
        )
    )

    pipeline = RAGPipeline(
        conn,
        vector_store=vec_store,
        embedder=embedder,
        reranker=reranker,
        semantic_cache=cache,
        db_lock=threading.RLock(),
    )

    try:
        # 1. Cold miss
        r1 = pipeline.retrieve(
            "第 2 期 Ollama 配套脚本在哪下载？",
            chunk_filter=ChunkFilter(video_id="ep02", status="current"),
        )
        assert r1.citations[0].doc_id == "ep02_res"
        assert "cache_hit" not in r1.trace.timings_ms

        # 2. Tier 1 exact hit (zero Milvus / zero Rerank)
        r2 = pipeline.retrieve(
            "  第 2 期 Ollama 配套脚本在哪下载？ ",
            chunk_filter=ChunkFilter(video_id="ep02", status="current"),
        )
        assert r2.trace.timings_ms.get("cache_hit") == 1.0
        assert r2.trace.timings_ms["rerank"] == 0.0
        assert cache.stats()["exact_hits"] == 1

        # 3. Tier 2 semantic hit (paraphrased query with high cosine similarity)
        r3 = pipeline.retrieve(
            "第 2 期 Ollama 配套脚本在哪下载呢？",
            chunk_filter=ChunkFilter(video_id="ep02", status="current"),
        )
        assert r3.trace.timings_ms.get("cache_hit") == 2.0
        assert cache.stats()["semantic_hits"] == 1

        # 4. Publish errata superseding ep02_res -> bumps kb_version -> MUST invalidate stale cache!
        err = review_svc.publish_errata(
            video_id="ep02",
            title="脚本链接已迁至 GitHub v3",
            content="置顶更正：旧 Gitee 链接已下线，第 2 期 Ollama 配套脚本已迁移至 GitHub v3 仓库。",
            supersedes_doc_id="ep02_res",
        )
        r4 = pipeline.retrieve(
            "第 2 期 Ollama 配套脚本在哪下载？",
            chunk_filter=ChunkFilter(video_id="ep02", status="current"),
        )
        assert "cache_hit" not in r4.trace.timings_ms
        assert r4.citations[0].doc_id == err.doc_id
        assert all(c.doc_id != "ep02_res" for c in r4.citations)
        assert cache.stats()["version_invalidations"] >= 1
    finally:
        conn.close()


async def test_async_comment_queue_enforces_backpressure() -> None:
    gate = asyncio.Event()

    async def slow_proc(item: CommentJobItem, mode: str) -> dict[str, str]:
        del mode
        await gate.wait()
        return {"comment": item.comment}

    q = AsyncCommentQueue(slow_proc, max_queue_size=1, item_concurrency=1)
    q.start()
    try:
        # Job 1 is picked up by worker immediately; Job 2 fills the bounded queue (size=1)
        q.submit([CommentJobItem("ep01", "c1")])
        await asyncio.sleep(0.02)
        q.submit([CommentJobItem("ep01", "c2")])
        with pytest.raises(QueueBackpressureError):
            q.submit([CommentJobItem("ep01", "c3")])
        assert q.stats()["rejected_backpressure"] == 1
    finally:
        gate.set()
        await q.stop()


def test_fastapi_batch_jobs_and_serving_metrics_endpoints(tmp_path: Path) -> None:
    app = create_app(
        Settings(sqlite_path=tmp_path / "m5_api.sqlite"),
        vector_store=InMemoryVectorStore(),
        embedder=SlowBatchAwareEmbedder(dim=32),
        reranker=SlowBatchAwareReranker(),
        enable_dynamic_batching=True,
        enable_semantic_cache=True,
    )
    with TestClient(app) as client:
        assert client.post("/api/demo/seed").status_code == 200

        # Submit batch with repeated hot questions
        items = [
            {"video_id": "ep01", "comment": "CUDA_ERROR_OUT_OF_MEMORY 怎么调显存？"},
            {"video_id": "ep01", "comment": "CUDA_ERROR_OUT_OF_MEMORY 怎么调显存？"},
            {"video_id": "ep02", "comment": "OLLAMA_HOST=0.0.0.0 怎么配局域网访问？"},
            {"video_id": "ep02", "comment": "OLLAMA_HOST=0.0.0.0 怎么配局域网访问？"},
        ]
        r_sub = client.post("/api/jobs/batch-triage", json={"items": items, "mode": "rag_fast"})
        assert r_sub.status_code == 200
        job_id = r_sub.json()["job_id"]

        # Wait briefly for async batch worker completion
        job_data = {}
        for _ in range(40):
            r_job = client.get(f"/api/jobs/{job_id}")
            assert r_job.status_code == 200
            job_data = r_job.json()
            if job_data["status"] == "completed":
                break
            time.sleep(0.05)

        assert job_data["status"] == "completed"
        assert job_data["completed_items"] == 4
        assert job_data["failed_items"] == 0

        r_metrics = client.get("/api/serving/metrics")
        assert r_metrics.status_code == 200
        metrics = r_metrics.json()
        assert metrics["embedder_batching"]["total_requests"] >= 1
        assert metrics["reranker_batching"]["total_requests"] >= 1
        assert metrics["comment_queue"]["completed_jobs"] == 1
