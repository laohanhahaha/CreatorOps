"""SQLite FTS5 BM25 sparse retriever with strict structured metadata pre-filtering."""

from __future__ import annotations

import re
import sqlite3
import threading
from collections.abc import Collection

from creator_ops.db.schema import normalize_for_fts
from creator_ops.rag.storage.milvus_store import ChunkFilter
from creator_ops.rag.types import SparseHit

_FTS_TOKEN_RE = re.compile(r"[0-9A-Za-z_\-.\u4e00-\u9fff]+")

_DEFAULT_STOP_WORDS = frozenset(
    {
        "的",
        "了",
        "吗",
        "呢",
        "呀",
        "吧",
        "啊",
        "怎么",
        "什么",
        "一下",
        "请问",
        "有没有",
        "可以",
    }
)


def build_fts_query(raw_query: str, *, stop_words: Collection[str] = _DEFAULT_STOP_WORDS) -> str:
    """Build an FTS5 OR-query keeping exact ASCII tokens and Chinese bigrams."""
    normalized = normalize_for_fts(raw_query)
    raw_tokens = _FTS_TOKEN_RE.findall(normalized)
    tokens = [tok for tok in raw_tokens if tok.casefold() not in stop_words]
    if not tokens:
        tokens = raw_tokens
    if not tokens:
        return ""
    unique = list(dict.fromkeys(tokens))[:32]
    escaped = [tok.replace('"', '""') for tok in unique]
    return " OR ".join(f'"{tok}"' for tok in escaped)


class SQLiteBM25Store:
    """Sparse BM25 retriever over `child_chunks_fts` joined with `child_chunks` metadata."""

    def __init__(self, conn: sqlite3.Connection, *, db_lock: threading.RLock | None = None) -> None:
        self.conn = conn
        self._lock = db_lock or threading.RLock()

    def search(
        self,
        query: str,
        *,
        top_k: int = 50,
        chunk_filter: ChunkFilter | None = None,
    ) -> list[SparseHit]:
        fts_expr = build_fts_query(query)
        if not fts_expr:
            return []

        sql = (
            "SELECT c.child_id, c.parent_id, c.doc_id, c.video_id, c.source_type, "
            "c.status, c.software_version, c.location_label, c.time_start_sec, "
            "c.time_end_sec, c.authority_weight, c.text, "
            "bm25(child_chunks_fts, 1.5, 1.0) AS bm25_raw "
            "FROM child_chunks_fts f "
            "JOIN child_chunks c ON c.child_id = f.child_id "
            "WHERE child_chunks_fts MATCH ? "
        )
        params: list[object] = [fts_expr]

        if chunk_filter is not None:
            if chunk_filter.status:
                sql += "AND c.status = ? "
                params.append(chunk_filter.status)
            if chunk_filter.video_id:
                sql += "AND c.video_id = ? "
                params.append(chunk_filter.video_id)
            if chunk_filter.source_types:
                placeholders = ",".join("?" for _ in chunk_filter.source_types)
                sql += f"AND c.source_type IN ({placeholders}) "
                params.extend(chunk_filter.source_types)
            if chunk_filter.software_version:
                sql += "AND c.software_version = ? "
                params.append(chunk_filter.software_version)

        sql += "ORDER BY bm25_raw ASC, c.authority_weight DESC LIMIT ?"
        params.append(top_k)

        with self._lock:
            rows = self.conn.execute(sql, params).fetchall()
        hits: list[SparseHit] = []
        for rank_idx, row in enumerate(rows, start=1):
            # SQLite FTS5 bm25() returns negative scores where more negative == better match.
            positive_score = max(0.0, -float(row["bm25_raw"]))
            hits.append(
                SparseHit(
                    child_id=str(row["child_id"]),
                    parent_id=str(row["parent_id"]),
                    doc_id=str(row["doc_id"]),
                    video_id=str(row["video_id"]),
                    source_type=str(row["source_type"]),
                    status=str(row["status"]),
                    software_version=str(row["software_version"]),
                    location_label=str(row["location_label"]),
                    time_start_sec=(
                        float(row["time_start_sec"]) if row["time_start_sec"] is not None else None
                    ),
                    time_end_sec=(
                        float(row["time_end_sec"]) if row["time_end_sec"] is not None else None
                    ),
                    authority_weight=float(row["authority_weight"]),
                    text=str(row["text"]),
                    score=positive_score,
                    rank=rank_idx,
                )
            )
        return hits
