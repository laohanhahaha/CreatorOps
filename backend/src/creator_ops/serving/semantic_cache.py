"""Two-tier (exact + cosine semantic) cache with O(1) per-video `kb_version` invalidation."""

from __future__ import annotations

import sqlite3
import threading
import time
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


def normalize_cache_query(query: str) -> str:
    """Normalize punctuation/whitespace for Tier 1 exact cache lookup."""
    return " ".join(query.strip().casefold().split())


def read_kb_version(conn: sqlite3.Connection, video_id: str | None) -> int:
    """Read current monotonic KB version epoch for one video or the whole corpus."""
    if video_id:
        row = conn.execute(
            "SELECT kb_version FROM video_kb_versions WHERE video_id = ?",
            (video_id,),
        ).fetchone()
        return int(row["kb_version"]) if row is not None else 0
    row = conn.execute(
        "SELECT COALESCE(SUM(kb_version), 0) AS total_ver FROM video_kb_versions"
    ).fetchone()
    return int(row["total_ver"]) if row is not None else 0


@dataclass(slots=True)
class _CacheEntry[T]:
    scope_key: str
    kb_version: int
    norm_query: str
    vector: np.ndarray | None
    value: T
    created_at: float


@dataclass(frozen=True, slots=True)
class CacheLookup[T]:
    """Result of a Tier 1 exact or Tier 2 semantic cache lookup."""

    hit: bool
    tier: str | None = None  # "exact" | "semantic"
    similarity: float = 0.0
    matched_query: str | None = None
    value: T | None = None


class VersionedSemanticCache[T]:
    """
    Thread-safe two-tier cache (exact normalized + cosine semantic) partitioned by
    `scope_key` and validated against monotonic `kb_version` epochs.

    When a video's `kb_version` advances (due to new errata, document update, or
    approved_qa feedback), all prior entries in that scope are purged automatically
    with zero stale leakage.
    """

    def __init__(
        self,
        *,
        similarity_threshold: float = 0.92,
        max_entries: int = 2000,
        ttl_sec: float = 3600.0,
    ) -> None:
        self.similarity_threshold = similarity_threshold
        self.max_entries = max(16, max_entries)
        self.ttl_sec = max(1.0, ttl_sec)

        self._lock = threading.RLock()
        # Global LRU map: (scope_key, norm_query) -> _CacheEntry
        self._entries: OrderedDict[tuple[str, str], _CacheEntry[T]] = OrderedDict()
        # Track active kb_version per scope_key for O(1) stale bucket detection
        self._scope_versions: dict[str, int] = {}

        self._exact_hits = 0
        self._semantic_hits = 0
        self._misses = 0
        self._version_invalidations = 0
        self._evictions = 0

    def _purge_stale_scope(self, scope_key: str, current_version: int) -> None:
        prev = self._scope_versions.get(scope_key)
        if prev is not None and prev != current_version:
            stale_keys = [k for k in self._entries if k[0] == scope_key]
            for k in stale_keys:
                del self._entries[k]
            if stale_keys:
                self._version_invalidations += len(stale_keys)
        self._scope_versions[scope_key] = current_version

    def _is_expired(self, entry: _CacheEntry[T], now: float) -> bool:
        return (now - entry.created_at) > self.ttl_sec

    def lookup_exact(
        self,
        scope_key: str,
        kb_version: int,
        query: str,
    ) -> CacheLookup[T]:
        """Tier 1 exact lookup requiring zero GPU embedding work."""
        norm_q = normalize_cache_query(query)
        now = time.monotonic()
        with self._lock:
            self._purge_stale_scope(scope_key, kb_version)
            key = (scope_key, norm_q)
            entry = self._entries.get(key)
            if entry is None:
                return CacheLookup(hit=False)
            if self._is_expired(entry, now):
                del self._entries[key]
                return CacheLookup(hit=False)
            self._entries.move_to_end(key)
            self._exact_hits += 1
            return CacheLookup(
                hit=True,
                tier="exact",
                similarity=1.0,
                matched_query=entry.norm_query,
                value=entry.value,
            )

    def lookup_semantic(
        self,
        scope_key: str,
        kb_version: int,
        query_vector: Sequence[float],
    ) -> CacheLookup[T]:
        """Tier 2 semantic cosine lookup across active entries in the same scope & kb_version."""
        q_arr = np.asarray(query_vector, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_arr))
        if q_norm == 0.0:
            with self._lock:
                self._misses += 1
            return CacheLookup(hit=False)
        q_unit = q_arr / q_norm
        now = time.monotonic()

        with self._lock:
            self._purge_stale_scope(scope_key, kb_version)
            best_sim = -1.0
            best_key: tuple[str, str] | None = None
            best_entry: _CacheEntry[T] | None = None
            expired_keys: list[tuple[str, str]] = []

            for key, entry in self._entries.items():
                if key[0] != scope_key:
                    continue
                if self._is_expired(entry, now):
                    expired_keys.append(key)
                    continue
                if entry.vector is None or entry.vector.shape != q_unit.shape:
                    continue
                sim = float(np.dot(q_unit, entry.vector))
                if sim > best_sim:
                    best_sim = sim
                    best_key = key
                    best_entry = entry

            for ek in expired_keys:
                del self._entries[ek]

            if best_entry is not None and best_key is not None and best_sim >= self.similarity_threshold:
                self._entries.move_to_end(best_key)
                self._semantic_hits += 1
                return CacheLookup(
                    hit=True,
                    tier="semantic",
                    similarity=round(best_sim, 4),
                    matched_query=best_entry.norm_query,
                    value=best_entry.value,
                )

            self._misses += 1
            return CacheLookup(hit=False, similarity=max(0.0, round(best_sim, 4)))

    def record_miss(self) -> None:
        with self._lock:
            self._misses += 1

    def put(
        self,
        scope_key: str,
        kb_version: int,
        query: str,
        value: T,
        *,
        query_vector: Sequence[float] | None = None,
    ) -> None:
        norm_q = normalize_cache_query(query)
        vec_unit: np.ndarray | None = None
        if query_vector is not None:
            arr = np.asarray(query_vector, dtype=np.float32)
            norm = float(np.linalg.norm(arr))
            if norm > 0.0:
                vec_unit = arr / norm

        now = time.monotonic()
        with self._lock:
            self._purge_stale_scope(scope_key, kb_version)
            key = (scope_key, norm_q)
            self._entries[key] = _CacheEntry(
                scope_key=scope_key,
                kb_version=kb_version,
                norm_query=norm_q,
                vector=vec_unit,
                value=value,
                created_at=now,
            )
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
                self._evictions += 1

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._scope_versions.clear()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total_hits = self._exact_hits + self._semantic_hits
            total_lookups = total_hits + self._misses
            hit_rate = total_hits / total_lookups if total_lookups > 0 else 0.0
            return {
                "entries": len(self._entries),
                "exact_hits": self._exact_hits,
                "semantic_hits": self._semantic_hits,
                "misses": self._misses,
                "hit_rate": round(hit_rate, 4),
                "version_invalidations": self._version_invalidations,
                "evictions": self._evictions,
                "similarity_threshold": self.similarity_threshold,
            }
