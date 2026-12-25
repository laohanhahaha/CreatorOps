"""Thread-safe Dynamic Micro-Batching coordinators for GPU Embedding and Cross-Encoder Reranking."""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any

from creator_ops.rag.models.base import Embedder, Reranker, RerankItem, RerankResult


@dataclass(slots=True)
class _EmbedJob:
    texts: list[str]
    is_query: bool
    instruction: str | None
    future: Future[list[list[float]]]


@dataclass(slots=True)
class _RerankJob:
    query: str
    items: list[RerankItem]
    top_k: int | None
    instruction: str | None
    future: Future[list[RerankResult]]


class DynamicBatchEmbedder:
    """
    Micro-batching wrapper over an Embedder (e.g. Qwen3Embedder on RTX 5080).

    Concurrent requests arriving within `max_wait_ms` are coalesced up to `max_batch_size`
    texts into a single GPU forward pass, saturating GPU compute under burst traffic.
    """

    def __init__(
        self,
        inner: Embedder,
        *,
        max_batch_size: int = 32,
        max_wait_ms: float = 12.0,
    ) -> None:
        self._inner = inner
        self.max_batch_size = max(1, max_batch_size)
        self.max_wait_sec = max(0.001, max_wait_ms / 1000.0)

        self._queue: queue.Queue[_EmbedJob | None] = queue.Queue()
        self._closed = False
        self._metrics_lock = threading.Lock()
        self._total_requests = 0
        self._total_texts = 0
        self._total_batches = 0
        self._max_batch_seen = 0
        self._total_forward_ms = 0.0

        self._worker = threading.Thread(
            target=self._run_loop, name="dynamic-batch-embedder", daemon=True
        )
        self._worker.start()

    @property
    def dim(self) -> int:
        return self._inner.dim

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._queue.put(None)
            self._worker.join(timeout=2.0)

    def stats(self) -> dict[str, Any]:
        with self._metrics_lock:
            avg_texts = (
                self._total_texts / self._total_batches if self._total_batches > 0 else 0.0
            )
            avg_reqs = (
                self._total_requests / self._total_batches if self._total_batches > 0 else 0.0
            )
            return {
                "total_requests": self._total_requests,
                "total_texts": self._total_texts,
                "total_batches": self._total_batches,
                "avg_requests_per_batch": round(avg_reqs, 2),
                "avg_texts_per_batch": round(avg_texts, 2),
                "max_batch_seen": self._max_batch_seen,
                "total_forward_ms": round(self._total_forward_ms, 2),
            }

    def _run_loop(self) -> None:
        pending_carry: _EmbedJob | None = None
        while True:
            first = pending_carry if pending_carry is not None else self._queue.get()
            pending_carry = None
            if first is None:
                return

            batch: list[_EmbedJob] = [first]
            total_texts = len(first.texts)
            deadline = time.perf_counter() + self.max_wait_sec

            while total_texts < self.max_batch_size:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                try:
                    nxt = self._queue.get(timeout=remaining)
                except queue.Empty:
                    break
                if nxt is None:
                    self._execute_batch(batch)
                    return
                # Only coalesce jobs sharing (is_query, instruction) semantics
                if (
                    nxt.is_query != first.is_query
                    or nxt.instruction != first.instruction
                    or (total_texts + len(nxt.texts) > self.max_batch_size)
                ):
                    pending_carry = nxt
                    break
                batch.append(nxt)
                total_texts += len(nxt.texts)

            self._execute_batch(batch)

    def _execute_batch(self, batch: list[_EmbedJob]) -> None:
        flat_texts = [t for job in batch for t in job.texts]
        t0 = time.perf_counter()
        try:
            if batch[0].is_query:
                vectors = self._inner.embed_queries(flat_texts, instruction=batch[0].instruction)
            else:
                vectors = self._inner.embed_documents(flat_texts)
        except Exception as exc:
            for job in batch:
                if not job.future.done():
                    job.future.set_exception(exc)
            return
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        offset = 0
        for job in batch:
            n = len(job.texts)
            chunk = vectors[offset : offset + n]
            offset += n
            if not job.future.done():
                job.future.set_result(chunk)

        with self._metrics_lock:
            self._total_requests += len(batch)
            self._total_texts += len(flat_texts)
            self._total_batches += 1
            self._max_batch_seen = max(self._max_batch_seen, len(flat_texts))
            self._total_forward_ms += elapsed_ms

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        fut: Future[list[list[float]]] = Future()
        self._queue.put(_EmbedJob(texts=list(texts), is_query=False, instruction=None, future=fut))
        return fut.result()

    def embed_queries(
        self,
        queries: Sequence[str],
        *,
        instruction: str | None = None,
    ) -> list[list[float]]:
        if not queries:
            return []
        fut: Future[list[list[float]]] = Future()
        self._queue.put(
            _EmbedJob(texts=list(queries), is_query=True, instruction=instruction, future=fut)
        )
        return fut.result()


class DynamicBatchReranker:
    """
    Cross-request Dynamic Micro-Batching wrapper over Qwen3Reranker (or any Reranker).

    When the inner reranker exposes `score_pairs(pairs, instruction=...)`, concurrent
    requests' `(query, candidate)` pairs are flattened into a single GPU batch forward pass!
    """

    def __init__(
        self,
        inner: Reranker,
        *,
        max_batch_pairs: int = 32,
        max_wait_ms: float = 15.0,
    ) -> None:
        self._inner = inner
        self.max_batch_pairs = max(1, max_batch_pairs)
        self.max_wait_sec = max(0.001, max_wait_ms / 1000.0)

        self._queue: queue.Queue[_RerankJob | None] = queue.Queue()
        self._closed = False
        self._metrics_lock = threading.Lock()
        self._total_requests = 0
        self._total_pairs = 0
        self._total_batches = 0
        self._max_pairs_seen = 0
        self._total_forward_ms = 0.0

        self._worker = threading.Thread(
            target=self._run_loop, name="dynamic-batch-reranker", daemon=True
        )
        self._worker.start()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._queue.put(None)
            self._worker.join(timeout=2.0)

    def stats(self) -> dict[str, Any]:
        with self._metrics_lock:
            avg_pairs = self._total_pairs / self._total_batches if self._total_batches > 0 else 0.0
            avg_reqs = (
                self._total_requests / self._total_batches if self._total_batches > 0 else 0.0
            )
            return {
                "total_requests": self._total_requests,
                "total_pairs": self._total_pairs,
                "total_batches": self._total_batches,
                "avg_requests_per_batch": round(avg_reqs, 2),
                "avg_pairs_per_batch": round(avg_pairs, 2),
                "max_pairs_seen": self._max_pairs_seen,
                "total_forward_ms": round(self._total_forward_ms, 2),
            }

    def _run_loop(self) -> None:
        pending_carry: _RerankJob | None = None
        while True:
            first = pending_carry if pending_carry is not None else self._queue.get()
            pending_carry = None
            if first is None:
                return

            batch: list[_RerankJob] = [first]
            total_pairs = len(first.items)
            deadline = time.perf_counter() + self.max_wait_sec

            while total_pairs < self.max_batch_pairs:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                try:
                    nxt = self._queue.get(timeout=remaining)
                except queue.Empty:
                    break
                if nxt is None:
                    self._execute_batch(batch)
                    return
                if (
                    nxt.instruction != first.instruction
                    or (total_pairs + len(nxt.items) > self.max_batch_pairs)
                ):
                    pending_carry = nxt
                    break
                batch.append(nxt)
                total_pairs += len(nxt.items)

            self._execute_batch(batch)

    def _execute_batch(self, batch: list[_RerankJob]) -> None:
        score_pairs_fn = getattr(self._inner, "score_pairs", None)
        t0 = time.perf_counter()

        if callable(score_pairs_fn):
            flat_pairs = [(job.query, item.text) for job in batch for item in job.items]
            try:
                raw_scores: Any = score_pairs_fn(flat_pairs, instruction=batch[0].instruction)
                scores = [float(s) for s in raw_scores]
            except Exception as exc:
                for job in batch:
                    if not job.future.done():
                        job.future.set_exception(exc)
                return

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            offset = 0
            for job in batch:
                n = len(job.items)
                job_scores = scores[offset : offset + n]
                offset += n
                ranked = [
                    RerankResult(item_id=item.item_id, index=idx, score=sc)
                    for idx, (item, sc) in enumerate(zip(job.items, job_scores, strict=True))
                ]
                ranked.sort(key=lambda r: (-r.score, r.index))
                if job.top_k is not None:
                    ranked = ranked[: job.top_k]
                if not job.future.done():
                    job.future.set_result(ranked)

            with self._metrics_lock:
                self._total_requests += len(batch)
                self._total_pairs += len(flat_pairs)
                self._total_batches += 1
                self._max_pairs_seen = max(self._max_pairs_seen, len(flat_pairs))
                self._total_forward_ms += elapsed_ms
            return

        # Fallback for generic Reranker implementations without `score_pairs`
        total_pairs = sum(len(j.items) for j in batch)
        for job in batch:
            try:
                res = self._inner.rerank(
                    job.query, job.items, top_k=job.top_k, instruction=job.instruction
                )
                if not job.future.done():
                    job.future.set_result(res)
            except Exception as exc:
                if not job.future.done():
                    job.future.set_exception(exc)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        with self._metrics_lock:
            self._total_requests += len(batch)
            self._total_pairs += total_pairs
            self._total_batches += 1
            self._max_pairs_seen = max(self._max_pairs_seen, total_pairs)
            self._total_forward_ms += elapsed_ms

    def rerank(
        self,
        query: str,
        items: Sequence[RerankItem],
        *,
        top_k: int | None = None,
        instruction: str | None = None,
    ) -> list[RerankResult]:
        if not items:
            return []
        fut: Future[list[RerankResult]] = Future()
        self._queue.put(
            _RerankJob(
                query=query,
                items=list(items),
                top_k=top_k,
                instruction=instruction,
                future=fut,
            )
        )
        return fut.result()
