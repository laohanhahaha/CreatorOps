"""Incremental dual-index (SQLite + Milvus) knowledge indexer with version superseding."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass

from creator_ops.db.schema import normalize_for_fts
from creator_ops.rag.models.base import Embedder
from creator_ops.rag.storage.milvus_store import MilvusChunkRecord, VectorStore
from creator_ops.rag.types import DocumentInput, DocumentStatus, VideoMeta

from .chunker import chunk_document


@dataclass(frozen=True, slots=True)
class IndexResult:
    """Outcome of indexing a single knowledge document."""

    doc_id: str
    video_id: str
    indexed: bool
    skipped_unchanged: bool
    parent_count: int
    child_count: int
    superseded_doc_id: str | None = None


def _compute_doc_sha(doc: DocumentInput) -> str:
    payload = json.dumps(
        {
            "video_id": doc.video_id,
            "source_type": doc.source_type,
            "title": doc.title,
            "status": doc.status,
            "supersedes_doc_id": doc.supersedes_doc_id,
            "authority_weight": doc.resolved_authority_weight(),
            "software_version": doc.software_version,
            "location_label": doc.resolved_location_label(),
            "content": doc.content,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


class KnowledgeIndexer:
    """Coordinates SQLite (metadata, parent/child chunks, FTS5) and Milvus dense indexing."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        vector_store: VectorStore | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        self.conn = conn
        self.vector_store = vector_store
        self.embedder = embedder

    def upsert_video(self, video: VideoMeta) -> None:
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO videos (
                    video_id, title, series, published_at, software_name, software_version, summary
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(video_id) DO UPDATE SET
                    title = excluded.title,
                    series = excluded.series,
                    published_at = excluded.published_at,
                    software_name = excluded.software_name,
                    software_version = excluded.software_version,
                    summary = excluded.summary,
                    updated_at = datetime('now')
                """,
                (
                    video.video_id,
                    video.title,
                    video.series,
                    video.published_at,
                    video.software_name,
                    video.software_version,
                    video.summary,
                ),
            )

    def _ensure_video_exists(self, video_id: str) -> None:
        row = self.conn.execute(
            "SELECT 1 FROM videos WHERE video_id = ?", (video_id,)
        ).fetchone()
        if row is None:
            self.upsert_video(VideoMeta(video_id=video_id, title=video_id))

    def bump_video_kb_version(self, video_id: str) -> int:
        """Monotonically increment per-video KB version epoch (used for cache invalidation)."""
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO video_kb_versions (video_id, kb_version, updated_at)
                VALUES (?, 1, datetime('now'))
                ON CONFLICT(video_id) DO UPDATE SET
                    kb_version = video_kb_versions.kb_version + 1,
                    updated_at = datetime('now')
                """,
                (video_id,),
            )
        row = self.conn.execute(
            "SELECT kb_version FROM video_kb_versions WHERE video_id = ?",
            (video_id,),
        ).fetchone()
        return int(row["kb_version"]) if row is not None else 1

    def get_video_kb_version(self, video_id: str) -> int:
        row = self.conn.execute(
            "SELECT kb_version FROM video_kb_versions WHERE video_id = ?",
            (video_id,),
        ).fetchone()
        return int(row["kb_version"]) if row is not None else 0

    def set_document_status(self, doc_id: str, status: DocumentStatus) -> bool:
        """Change a document's lifecycle status across SQLite and Milvus."""
        row = self.conn.execute(
            "SELECT video_id FROM knowledge_documents WHERE doc_id = ?", (doc_id,)
        ).fetchone()
        if row is None:
            return False
        video_id = str(row["video_id"])

        with self.conn:
            self.conn.execute(
                """
                UPDATE knowledge_documents
                SET status = ?, updated_at = datetime('now')
                WHERE doc_id = ?
                """,
                (status, doc_id),
            )
            self.conn.execute(
                "UPDATE child_chunks SET status = ? WHERE doc_id = ?",
                (status, doc_id),
            )

        if self.vector_store is not None:
            self.vector_store.update_doc_status(doc_id, status)
        self.bump_video_kb_version(video_id)
        return True

    def index_document(self, doc: DocumentInput, *, force: bool = False) -> IndexResult:
        """Parse, parent-child chunk, embed, and upsert a knowledge document incrementally."""
        self._ensure_video_exists(doc.video_id)
        doc_sha = _compute_doc_sha(doc)

        if not force:
            existing = self.conn.execute(
                "SELECT content_sha256 FROM knowledge_documents WHERE doc_id = ?",
                (doc.doc_id,),
            ).fetchone()
            if existing is not None and str(existing["content_sha256"]) == doc_sha:
                counts = self.conn.execute(
                    """
                    SELECT
                        (SELECT COUNT(*) FROM parent_chunks WHERE doc_id = ?) AS p_cnt,
                        (SELECT COUNT(*) FROM child_chunks WHERE doc_id = ?) AS c_cnt
                    """,
                    (doc.doc_id, doc.doc_id),
                ).fetchone()
                return IndexResult(
                    doc_id=doc.doc_id,
                    video_id=doc.video_id,
                    indexed=False,
                    skipped_unchanged=True,
                    parent_count=int(counts["p_cnt"]),
                    child_count=int(counts["c_cnt"]),
                    superseded_doc_id=doc.supersedes_doc_id,
                )

        parents, children = chunk_document(doc)
        vectors: list[list[float]] = []
        if self.vector_store is not None and self.embedder is not None and children:
            vectors = self.embedder.embed_documents([c.text for c in children])

        with self.conn:
            old_child_ids = [
                str(r["child_id"])
                for r in self.conn.execute(
                    "SELECT child_id FROM child_chunks WHERE doc_id = ?", (doc.doc_id,)
                ).fetchall()
            ]
            if old_child_ids:
                self.conn.executemany(
                    "DELETE FROM child_chunks_fts WHERE child_id = ?",
                    [(cid,) for cid in old_child_ids],
                )
            self.conn.execute("DELETE FROM child_chunks WHERE doc_id = ?", (doc.doc_id,))
            self.conn.execute("DELETE FROM parent_chunks WHERE doc_id = ?", (doc.doc_id,))

            self.conn.execute(
                """
                INSERT INTO knowledge_documents (
                    doc_id, video_id, source_type, title, status, supersedes_doc_id,
                    authority_weight, software_version, content_sha256, raw_content
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    video_id = excluded.video_id,
                    source_type = excluded.source_type,
                    title = excluded.title,
                    status = excluded.status,
                    supersedes_doc_id = excluded.supersedes_doc_id,
                    authority_weight = excluded.authority_weight,
                    software_version = excluded.software_version,
                    content_sha256 = excluded.content_sha256,
                    raw_content = excluded.raw_content,
                    updated_at = datetime('now')
                """,
                (
                    doc.doc_id,
                    doc.video_id,
                    doc.source_type,
                    doc.title,
                    doc.status,
                    doc.supersedes_doc_id,
                    doc.resolved_authority_weight(),
                    doc.software_version,
                    doc_sha,
                    doc.content,
                ),
            )

            for p in parents:
                self.conn.execute(
                    """
                    INSERT INTO parent_chunks (
                        parent_id, doc_id, video_id, chunk_index, location_label,
                        time_start_sec, time_end_sec, content, token_estimate
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        p.parent_id,
                        p.doc_id,
                        p.video_id,
                        p.chunk_index,
                        p.location_label,
                        p.time_start_sec,
                        p.time_end_sec,
                        p.content,
                        p.token_estimate,
                    ),
                )

            for c in children:
                self.conn.execute(
                    """
                    INSERT INTO child_chunks (
                        child_id, parent_id, doc_id, video_id, chunk_index, source_type,
                        status, software_version, location_label, time_start_sec,
                        time_end_sec, authority_weight, text
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        c.child_id,
                        c.parent_id,
                        c.doc_id,
                        c.video_id,
                        c.chunk_index,
                        c.source_type,
                        c.status,
                        c.software_version,
                        c.location_label,
                        c.time_start_sec,
                        c.time_end_sec,
                        c.authority_weight,
                        c.text,
                    ),
                )
                self.conn.execute(
                    """
                    INSERT INTO child_chunks_fts (child_id, video_id, location_label, text)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        c.child_id,
                        c.video_id,
                        normalize_for_fts(c.location_label),
                        normalize_for_fts(c.text),
                    ),
                )

        if self.vector_store is not None:
            self.vector_store.delete_by_doc_id(doc.doc_id)
            if children and vectors:
                records = [
                    MilvusChunkRecord(
                        child_id=c.child_id,
                        parent_id=c.parent_id,
                        doc_id=c.doc_id,
                        video_id=c.video_id,
                        source_type=c.source_type,
                        status=c.status,
                        software_version=c.software_version,
                        location_label=c.location_label,
                        time_start_sec=c.time_start_sec if c.time_start_sec is not None else -1.0,
                        time_end_sec=c.time_end_sec if c.time_end_sec is not None else -1.0,
                        authority_weight=c.authority_weight,
                        text=c.text,
                        embedding=vec,
                    )
                    for c, vec in zip(children, vectors, strict=True)
                ]
                self.vector_store.upsert(records)

        superseded_target: str | None = None
        if (
            doc.supersedes_doc_id
            and doc.status == "current"
            and self.set_document_status(doc.supersedes_doc_id, "superseded")
        ):
            superseded_target = doc.supersedes_doc_id

        self.bump_video_kb_version(doc.video_id)
        return IndexResult(
            doc_id=doc.doc_id,
            video_id=doc.video_id,
            indexed=True,
            skipped_unchanged=False,
            parent_count=len(parents),
            child_count=len(children),
            superseded_doc_id=superseded_target,
        )

    def delete_document(self, doc_id: str) -> bool:
        row = self.conn.execute(
            "SELECT video_id FROM knowledge_documents WHERE doc_id = ?", (doc_id,)
        ).fetchone()
        if row is None:
            return False
        video_id = str(row["video_id"])

        with self.conn:
            old_child_ids = [
                str(r["child_id"])
                for r in self.conn.execute(
                    "SELECT child_id FROM child_chunks WHERE doc_id = ?", (doc_id,)
                ).fetchall()
            ]
            if old_child_ids:
                self.conn.executemany(
                    "DELETE FROM child_chunks_fts WHERE child_id = ?",
                    [(cid,) for cid in old_child_ids],
                )
            self.conn.execute("DELETE FROM knowledge_documents WHERE doc_id = ?", (doc_id,))

        if self.vector_store is not None:
            self.vector_store.delete_by_doc_id(doc_id)
        self.bump_video_kb_version(video_id)
        return True
