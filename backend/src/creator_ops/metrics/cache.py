"""Exact-fingerprint cache for structured analytics queries and operator outputs."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class _AnalyticsCacheEntry:
    fingerprint: str
    data_version: str
    metric_version: str
    value: dict[str, Any]
    created_at: float


class AnalyticsQueryCache:
    """
    Thread-safe LRU exact cache for deterministic numerical queries.

    Unlike semantic text caches, numerical results are NEVER reused by natural-language
    embedding similarity: every cache key strictly binds data_source, data_version,
    metric_version, tenant/scope identity, resolved time window, dimensions, metrics,
    filters, and exclusions.
    """

    def __init__(self, *, max_entries: int = 1024, ttl_sec: float = 1800.0) -> None:
        self.max_entries = max(16, max_entries)
        self.ttl_sec = max(5.0, ttl_sec)
        self._lock = threading.RLock()
        self._entries: OrderedDict[str, _AnalyticsCacheEntry] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._invalidations = 0

    def get(
        self,
        fingerprint: str,
        *,
        data_version: str,
        metric_version: str,
    ) -> dict[str, Any] | None:
        now = time.monotonic()
        with self._lock:
            entry = self._entries.get(fingerprint)
            if entry is None:
                self._misses += 1
                return None
            if (
                (now - entry.created_at) > self.ttl_sec
                or entry.data_version != data_version
                or entry.metric_version != metric_version
            ):
                del self._entries[fingerprint]
                self._invalidations += 1
                self._misses += 1
                return None
            self._entries.move_to_end(fingerprint)
            self._hits += 1
            return deepcopy(entry.value)

    def put(
        self,
        fingerprint: str,
        value: dict[str, Any],
        *,
        data_version: str,
        metric_version: str,
    ) -> None:
        now = time.monotonic()
        with self._lock:
            self._entries[fingerprint] = _AnalyticsCacheEntry(
                fingerprint=fingerprint,
                data_version=data_version,
                metric_version=metric_version,
                value=deepcopy(value),
                created_at=now,
            )
            self._entries.move_to_end(fingerprint)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
                self._evictions += 1

    def invalidate_all(self) -> int:
        with self._lock:
            n = len(self._entries)
            self._entries.clear()
            self._invalidations += n
            return n

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self._hits + self._misses
            return {
                "entries": len(self._entries),
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": round(self._hits / total, 4) if total > 0 else 0.0,
                "evictions": self._evictions,
                "invalidations": self._invalidations,
            }
