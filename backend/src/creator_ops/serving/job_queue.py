"""Bounded async comment batch queue with explicit backpressure, concurrency workers, and telemetry."""

from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

BatchMode = Literal["rag_fast", "agent"]


class QueueBackpressureError(RuntimeError):
    """Raised when incoming comment burst exceeds bounded queue capacity."""


@dataclass(frozen=True, slots=True)
class CommentJobItem:
    video_id: str | None
    comment: str
    comment_id: str | None = None


@dataclass(slots=True)
class BatchJobState:
    job_id: str
    mode: BatchMode
    status: Literal["queued", "running", "completed", "failed"] = "queued"
    total_items: int = 0
    completed_items: int = 0
    failed_items: int = 0
    cache_hits: int = 0
    created_at: float = field(default_factory=time.perf_counter)
    started_at: float | None = None
    finished_at: float | None = None
    error: str | None = None
    results: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        end = self.finished_at if self.finished_at is not None else time.perf_counter()
        elapsed_ms = max(0.0, (end - (self.started_at or self.created_at)) * 1000.0)
        qps = (self.completed_items / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0
        return {
            "job_id": self.job_id,
            "mode": self.mode,
            "status": self.status,
            "total_items": self.total_items,
            "completed_items": self.completed_items,
            "failed_items": self.failed_items,
            "cache_hits": self.cache_hits,
            "elapsed_ms": round(elapsed_ms, 2),
            "throughput_qps": round(qps, 2),
            "error": self.error,
            "results": self.results,
        }


ItemProcessor = Callable[[CommentJobItem, BatchMode], Awaitable[dict[str, Any]]]


class AsyncCommentQueue:
    """
    Bounded asyncio batch processor with explicit backpressure (`max_queue_size`)
    and concurrent per-item worker pool (`item_concurrency`) to drive GPU Dynamic Batching.
    """

    def __init__(
        self,
        processor: ItemProcessor,
        *,
        max_queue_size: int = 32,
        item_concurrency: int = 8,
    ) -> None:
        self._processor = processor
        self.max_queue_size = max(1, max_queue_size)
        self.item_concurrency = max(1, item_concurrency)

        self._queue: asyncio.Queue[tuple[BatchJobState, list[CommentJobItem]]] = asyncio.Queue(
            maxsize=self.max_queue_size
        )
        self._jobs: dict[str, BatchJobState] = {}
        self._worker_task: asyncio.Task[None] | None = None
        self._submitted_jobs = 0
        self._completed_jobs = 0
        self._rejected_backpressure = 0

    def start(self) -> None:
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(self._drain_loop(), name="comment-batch-queue")

    async def stop(self) -> None:
        if self._worker_task is not None and not self._worker_task.done():
            self._worker_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker_task
        self._worker_task = None

    def submit(
        self,
        items: list[CommentJobItem],
        *,
        mode: BatchMode = "rag_fast",
    ) -> BatchJobState:
        """Enqueue a batch of comments; fail fast with QueueBackpressureError when full."""
        if self._queue.full():
            self._rejected_backpressure += 1
            raise QueueBackpressureError(
                f"Comment batch queue is full ({self.max_queue_size} pending jobs). Retry later."
            )
        job_id = f"job_{uuid.uuid4().hex[:10]}"
        state = BatchJobState(job_id=job_id, mode=mode, total_items=len(items))
        self._jobs[job_id] = state
        self._submitted_jobs += 1
        self._queue.put_nowait((state, items))
        return state

    def get_job(self, job_id: str) -> BatchJobState | None:
        return self._jobs.get(job_id)

    def stats(self) -> dict[str, Any]:
        return {
            "queue_depth": self._queue.qsize(),
            "max_queue_size": self.max_queue_size,
            "item_concurrency": self.item_concurrency,
            "submitted_jobs": self._submitted_jobs,
            "completed_jobs": self._completed_jobs,
            "rejected_backpressure": self._rejected_backpressure,
            "tracked_jobs": len(self._jobs),
        }

    async def _drain_loop(self) -> None:
        sem = asyncio.Semaphore(self.item_concurrency)
        while True:
            state, items = await self._queue.get()
            state.status = "running"
            state.started_at = time.perf_counter()

            async def _run_one(item: CommentJobItem, job_state: BatchJobState = state) -> dict[str, Any]:
                async with sem:
                    try:
                        out = await self._processor(item, job_state.mode)
                        job_state.completed_items += 1
                        trace = out.get("trace") or {}
                        timings = trace.get("timings_ms") or {}
                        if timings.get("cache_hit"):
                            job_state.cache_hits += 1
                        return out
                    except Exception as exc:
                        job_state.failed_items += 1
                        return {
                            "comment": item.comment,
                            "video_id": item.video_id,
                            "error": str(exc),
                        }

            try:
                results = await asyncio.gather(*(_run_one(it) for it in items))
                state.results = list(results)
                state.status = "completed"
            except Exception as exc:
                state.status = "failed"
                state.error = str(exc)
            finally:
                state.finished_at = time.perf_counter()
                self._completed_jobs += 1
                self._queue.task_done()


def summarize_job_item(item: CommentJobItem) -> dict[str, Any]:
    return asdict(item)
