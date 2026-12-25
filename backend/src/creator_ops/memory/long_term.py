"""Tenant-isolated cross-session long-term user memory and historical analysis snapshot reuse."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

MemoryType = Literal["preference", "goal", "account_fact", "analysis_snapshot"]
MemorySource = Literal["user_explicit", "verified_tool"]

_EXPLICIT_PREF_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "preferred_content_focus",
        re.compile(r"(?:我(?:主要|一直|平时|擅长|准备|打算)(?:做|拍|创作|发)|我的主打(?:方向|领域|题材)是)\s*([^，。！？\n]{2,30})"),
    ),
    (
        "preferred_report_style",
        re.compile(r"(?:以后|下次|平时)(?:请|都)?(?:直接|尽量|优先)(?:用|按|给)\s*([^，。！？\n]{2,24})"),
    ),
    (
        "stated_growth_goal",
        re.compile(r"(?:我的目标是|希望(?:近期|下个月|这周)?达到|我想把)\s*([^，。！？\n]{3,36})"),
    ),
)

_HYPOTHETICAL_PREFIX_RE = re.compile(r"(?:假设|假如|如果|若|比如|举个例子)")


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _iso(dt: datetime) -> str:
    return dt.isoformat(timespec="seconds")


@dataclass(frozen=True, slots=True)
class LongTermMemoryRecord:
    """Single tenant-isolated long-term memory entry with provenance and expiry."""

    memory_id: str
    creator_id: str
    user_id: str
    memory_type: MemoryType
    key: str
    value: dict[str, Any]
    source: MemorySource
    confidence: float
    created_at: str
    updated_at: str
    expires_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_explicit_user_memories(question: str) -> list[tuple[MemoryType, str, dict[str, Any]]]:
    """
    Extract ONLY explicit user-stated preferences or goals from the user's own message.
    Strictly ignores hypothetical premises ('假如/如果/假设') and NEVER writes model inferences.
    """
    text = question.strip()
    if not text or _HYPOTHETICAL_PREFIX_RE.search(text):
        return []
    found: list[tuple[MemoryType, str, dict[str, Any]]] = []
    for key, pat in _EXPLICIT_PREF_PATTERNS:
        m = pat.search(text)
        if not m:
            continue
        val = m.group(1).strip(" ，。！？；：")
        if len(val) < 2:
            continue
        mtype: MemoryType = "goal" if key == "stated_growth_goal" else "preference"
        found.append((mtype, key, {"text": val, "raw_excerpt": text[:120]}))
    return found


class LongTermMemoryStore:
    """
    SQLite-backed cross-session memory store enforcing:
      1. Strict `creator_id` tenant isolation on every read and write.
      2. Explicit source provenance (`user_explicit` or `verified_tool` only).
      3. Automatic TTL expiry (`expires_at`) and idempotent key-based updates.
      4. Reusable verified analysis snapshots across sessions.
    """

    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        db_lock: threading.RLock | None = None,
        default_ttl_days: int = 30,
        snapshot_ttl_days: int = 7,
    ) -> None:
        self.conn = conn
        self._lock = db_lock or threading.RLock()
        self.default_ttl_days = max(1, default_ttl_days)
        self.snapshot_ttl_days = max(1, snapshot_ttl_days)
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        with self._lock, self.conn:
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS creator_long_term_memory (
                    memory_id TEXT PRIMARY KEY,
                    creator_id TEXT NOT NULL,
                    user_id TEXT NOT NULL DEFAULT '',
                    memory_type TEXT NOT NULL,
                    memory_key TEXT NOT NULL,
                    value_json TEXT NOT NULL,
                    source TEXT NOT NULL,
                    confidence REAL NOT NULL DEFAULT 1.0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    UNIQUE(creator_id, memory_type, memory_key)
                )
                """
            )
            self.conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_ltm_creator_expiry
                ON creator_long_term_memory (creator_id, expires_at DESC)
                """
            )

    def upsert_memory(
        self,
        *,
        creator_id: str,
        memory_type: MemoryType,
        key: str,
        value: dict[str, Any],
        source: MemorySource,
        user_id: str = "",
        confidence: float = 1.0,
        ttl_days: int | None = None,
    ) -> LongTermMemoryRecord:
        """Write or update a tenant-scoped memory entry. Rejects unverified sources."""
        clean_cid = creator_id.strip()
        if not clean_cid:
            raise ValueError("creator_id is required for long-term memory isolation.")
        if source not in ("user_explicit", "verified_tool"):
            raise ValueError(
                f"Refusing to persist unverified memory source '{source}'. "
                "Only 'user_explicit' and 'verified_tool' may be written."
            )
        now = _utc_now()
        eff_ttl = (
            ttl_days
            if ttl_days is not None
            else (self.snapshot_ttl_days if memory_type == "analysis_snapshot" else self.default_ttl_days)
        )
        now_iso = _iso(now)
        exp_iso = _iso(now + timedelta(days=max(1, eff_ttl)))
        mem_id = f"mem_{uuid.uuid4().hex[:10]}"
        val_json = json.dumps(value, ensure_ascii=False, separators=(",", ":"))

        with self._lock, self.conn:
            existing = self.conn.execute(
                """
                SELECT memory_id, created_at FROM creator_long_term_memory
                WHERE creator_id = ? AND memory_type = ? AND memory_key = ?
                """,
                (clean_cid, memory_type, key),
            ).fetchone()
            if existing is not None:
                mem_id = str(existing["memory_id"])
                created_iso = str(existing["created_at"])
                self.conn.execute(
                    """
                    UPDATE creator_long_term_memory
                    SET user_id = ?, value_json = ?, source = ?, confidence = ?,
                        updated_at = ?, expires_at = ?
                    WHERE memory_id = ?
                    """,
                    (user_id or clean_cid, val_json, source, confidence, now_iso, exp_iso, mem_id),
                )
            else:
                created_iso = now_iso
                self.conn.execute(
                    """
                    INSERT INTO creator_long_term_memory (
                        memory_id, creator_id, user_id, memory_type, memory_key,
                        value_json, source, confidence, created_at, updated_at, expires_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        mem_id,
                        clean_cid,
                        user_id or clean_cid,
                        memory_type,
                        key,
                        val_json,
                        source,
                        confidence,
                        created_iso,
                        now_iso,
                        exp_iso,
                    ),
                )

        return LongTermMemoryRecord(
            memory_id=mem_id,
            creator_id=clean_cid,
            user_id=user_id or clean_cid,
            memory_type=memory_type,
            key=key,
            value=dict(value),
            source=source,
            confidence=confidence,
            created_at=created_iso,
            updated_at=now_iso,
            expires_at=exp_iso,
        )

    def load_active_memories(
        self,
        creator_id: str,
        *,
        memory_types: tuple[MemoryType, ...] | None = None,
        limit: int = 8,
    ) -> list[LongTermMemoryRecord]:
        """Read non-expired memories strictly scoped to `creator_id`."""
        clean_cid = creator_id.strip()
        if not clean_cid:
            return []
        now_iso = _iso(_utc_now())
        sql = (
            "SELECT memory_id, creator_id, user_id, memory_type, memory_key, "
            "value_json, source, confidence, created_at, updated_at, expires_at "
            "FROM creator_long_term_memory "
            "WHERE creator_id = ? AND expires_at > ? "
        )
        params: list[Any] = [clean_cid, now_iso]
        if memory_types:
            ph = ",".join("?" for _ in memory_types)
            sql += f"AND memory_type IN ({ph}) "
            params.extend(memory_types)
        sql += "ORDER BY updated_at DESC LIMIT ?"
        params.append(max(1, min(limit, 50)))

        with self._lock:
            rows = self.conn.execute(sql, params).fetchall()

        out: list[LongTermMemoryRecord] = []
        for r in rows:
            try:
                val = json.loads(str(r["value_json"]))
            except Exception:
                val = {}
            out.append(
                LongTermMemoryRecord(
                    memory_id=str(r["memory_id"]),
                    creator_id=str(r["creator_id"]),
                    user_id=str(r["user_id"]),
                    memory_type=r["memory_type"],
                    key=str(r["memory_key"]),
                    value=val if isinstance(val, dict) else {"value": val},
                    source=r["source"],
                    confidence=float(r["confidence"]),
                    created_at=str(r["created_at"]),
                    updated_at=str(r["updated_at"]),
                    expires_at=str(r["expires_at"]),
                )
            )
        return out

    def save_analysis_snapshot(
        self,
        *,
        creator_id: str,
        data_source: str,
        data_version: str,
        question: str,
        summary: str,
        analysis_context: dict[str, Any],
        evidence_ids: list[str],
    ) -> LongTermMemoryRecord:
        """Persist a verified analytical result snapshot for cross-turn/cross-session reuse."""
        key = f"snapshot:{data_source}:{hash(question[:80]) & 0xFFFF:04x}"
        return self.upsert_memory(
            creator_id=creator_id,
            memory_type="analysis_snapshot",
            key=key,
            value={
                "data_source": data_source,
                "data_version": data_version,
                "question": question[:200],
                "summary": summary[:450],
                "metrics": list(analysis_context.get("metrics") or [])[:5],
                "time_range": analysis_context.get("time_range") or {},
                "excluded_video_ids": list(analysis_context.get("excluded_video_ids") or [])[:10],
                "ranked_video_ids": list(analysis_context.get("ranked_video_ids") or [])[:6],
                "evidence_ids": evidence_ids[:8],
            },
            source="verified_tool",
            confidence=1.0,
            ttl_days=self.snapshot_ttl_days,
        )

    def purge_expired(self) -> int:
        now_iso = _iso(_utc_now())
        with self._lock, self.conn:
            cur = self.conn.execute(
                "DELETE FROM creator_long_term_memory WHERE expires_at <= ?", (now_iso,)
            )
            return int(cur.rowcount or 0)

    def delete_creator_memories(self, creator_id: str) -> int:
        with self._lock, self.conn:
            cur = self.conn.execute(
                "DELETE FROM creator_long_term_memory WHERE creator_id = ?", (creator_id.strip(),)
            )
            return int(cur.rowcount or 0)
