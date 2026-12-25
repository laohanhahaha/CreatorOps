"""Tenant-isolated LangGraph Checkpointer wrapper with lifecycle and KB-staleness tracking."""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass

from langgraph.checkpoint.memory import InMemorySaver


@dataclass(slots=True)
class ThreadRecord:
    """Tracks tenant ownership, last activity time, KB snapshot version, and data version per thread."""

    thread_id: str
    creator_id: str
    created_at: float
    last_accessed_at: float
    kb_version: int = 0
    data_version: str = ""
    data_source: str = ""


class TenantScopedCheckpointer:
    """
    Wraps LangGraph's InMemorySaver with:
      1. Strict `creator_id` namespace binding (`{creator_id}:{session_id}`) preventing cross-tenant replay.
      2. Session TTL eviction to avoid unbounded memory growth.
      3. KB version staleness detection so updated policies invalidate stale in-thread citations.
    """

    def __init__(self, *, ttl_seconds: float = 3600.0, max_threads: int = 512) -> None:
        self.saver = InMemorySaver()
        self.ttl_seconds = ttl_seconds
        self.max_threads = max_threads
        self._lock = threading.RLock()
        self._threads: dict[str, ThreadRecord] = {}

    def resolve_thread_id(
        self,
        creator_id: str,
        session_id: str | None = None,
    ) -> tuple[str, bool]:
        """Return a tenant-namespaced thread_id and whether it is a brand-new thread."""
        clean_creator = creator_id.strip()
        if not clean_creator:
            raise ValueError("creator_id must be non-empty.")

        with self._lock:
            self.evict_expired()
            if session_id and session_id.strip():
                tid = f"{clean_creator}:{session_id.strip()}"
            else:
                tid = f"{clean_creator}:ephemeral_{uuid.uuid4().hex[:12]}"

            existing = self._threads.get(tid)
            now = time.monotonic()
            if existing is not None:
                if existing.creator_id != clean_creator:
                    raise PermissionError(
                        f"Cross-tenant thread access denied for creator '{clean_creator}'."
                    )
                existing.last_accessed_at = now
                return tid, False

            if len(self._threads) >= self.max_threads:
                oldest = min(self._threads.values(), key=lambda r: r.last_accessed_at)
                self._threads.pop(oldest.thread_id, None)
                self._delete_saver_thread(oldest.thread_id)

            self._threads[tid] = ThreadRecord(
                thread_id=tid,
                creator_id=clean_creator,
                created_at=now,
                last_accessed_at=now,
            )
            return tid, True

    def is_kb_stale(self, thread_id: str, current_kb_version: int) -> bool:
        with self._lock:
            rec = self._threads.get(thread_id)
            if rec is None:
                return False
            stale = rec.kb_version != 0 and rec.kb_version != current_kb_version
            rec.kb_version = current_kb_version
            return stale

    def is_data_stale(
        self, thread_id: str, current_data_source: str, current_data_version: str
    ) -> bool:
        """Invalidate analytical context when switching data source or updating dataset version."""
        with self._lock:
            rec = self._threads.get(thread_id)
            if rec is None:
                return False
            stale = bool(
                (rec.data_source and rec.data_source != current_data_source)
                or (rec.data_version and rec.data_version != current_data_version)
            )
            rec.data_source = current_data_source
            rec.data_version = current_data_version
            return stale

    def reset_thread(self, thread_id: str) -> None:
        with self._lock:
            self._threads.pop(thread_id, None)
            self._delete_saver_thread(thread_id)

    def evict_expired(self) -> int:
        now = time.monotonic()
        expired = [
            tid
            for tid, rec in self._threads.items()
            if (now - rec.last_accessed_at) > self.ttl_seconds
        ]
        for tid in expired:
            self._threads.pop(tid, None)
            self._delete_saver_thread(tid)
        return len(expired)

    def _delete_saver_thread(self, thread_id: str) -> None:
        delete_fn = getattr(self.saver, "delete_thread", None)
        if callable(delete_fn):
            delete_fn(thread_id)
