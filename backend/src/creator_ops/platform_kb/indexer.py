"""Incremental dual-index (SQLite + Milvus) indexer for CreatorOps platform KB (M8)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass

from creator_ops.db.platform_kb_schema import ensure_platform_kb_schema
from creator_ops.db.schema import normalize_for_fts
from creator_ops.rag.ingestion.chunker import _split_long_block
from creator_ops.rag.ingestion.cleaner import clean_document_text, estimate_tokens
from creator_ops.rag.ingestion.parser import parse_markdown_sections
from creator_ops.rag.models.base import Embedder
from creator_ops.rag.types import DocumentStatus

from .types import DEFAULT_PLATFORM_LABELS, PlatformDocInput
from .vector_store import PlatformChunkRecord, PlatformVectorStore


@dataclass(frozen=True, slots=True)
class PlatformIndexResult:
    doc_id: str
    category: str
    indexed: bool
    skipped_unchanged: bool
    parent_count: int
    child_count: int
    superseded_doc_id: str | None = None


def _compute_sha(doc: PlatformDocInput) -> str:
    payload = json.dumps(
        {
            "category": doc.category,
            "source_type": doc.source_type,
            "title": doc.title,
            "status": doc.status,
            "supersedes_doc_id": doc.supersedes_doc_id,
            "authority_weight": doc.resolved_authority_weight(),
            "client_platform": doc.client_platform,
            "min_client_version": doc.min_client_version,
            "max_client_version": doc.max_client_version,
            "user_role": doc.user_role,
            "effective_from": doc.effective_from,
            "effective_to": doc.effective_to,
            "entry_path": doc.entry_path,
            "deep_link": doc.deep_link,
            "rule_ref": doc.rule_ref,
            "content": doc.content,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def _chunk_platform_doc(
    doc: PlatformDocInput,
    *,
    parent_max_chars: int = 750,
    child_max_chars: int = 260,
    child_overlap_chars: int = 40,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    cleaned = clean_document_text(doc.content)
    if not cleaned:
        return [], []
    default_label = DEFAULT_PLATFORM_LABELS[doc.source_type]
    sections = parse_markdown_sections(cleaned, default_title=doc.title or default_label)
    if not sections:
        return [], []

    parents: list[dict[str, object]] = []
    children: list[dict[str, object]] = []
    authority = doc.resolved_authority_weight()
    min_vc = doc.resolved_min_version_code()
    max_vc = doc.resolved_max_version_code()
    eff_from = doc.resolved_effective_from_int()
    eff_to = doc.resolved_effective_to_int()
    p_seq = 0
    c_seq = 0

    meta_header = f"[{doc.title} | {doc.client_platform}]"
    if doc.entry_path:
        meta_header = f"[{doc.title} | 入口: {doc.entry_path}]"

    for sec in sections:
        label = sec.heading_path or default_label
        parent_blocks = _split_long_block(sec.content, max_chars=parent_max_chars, overlap_chars=60)
        for p_block in parent_blocks:
            parent_id = f"{doc.doc_id}::p{p_seq:04d}"
            parents.append(
                {
                    "parent_id": parent_id,
                    "doc_id": doc.doc_id,
                    "category": doc.category,
                    "chunk_index": p_seq,
                    "location_label": label,
                    "content": p_block,
                    "token_estimate": estimate_tokens(p_block),
                }
            )
            p_seq += 1
            child_blocks = _split_long_block(
                p_block, max_chars=child_max_chars, overlap_chars=child_overlap_chars
            )
            for c_block in child_blocks:
                children.append(
                    {
                        "child_id": f"{doc.doc_id}::c{c_seq:04d}",
                        "parent_id": parent_id,
                        "doc_id": doc.doc_id,
                        "category": doc.category,
                        "source_type": doc.source_type,
                        "status": doc.status,
                        "chunk_index": c_seq,
                        "authority_weight": authority,
                        "client_platform": doc.client_platform,
                        "min_version_code": min_vc,
                        "max_version_code": max_vc,
                        "user_role": doc.user_role,
                        "effective_from_int": eff_from,
                        "effective_to_int": eff_to,
                        "location_label": label,
                        "text": f"{meta_header} [{label}] {c_block}",
                    }
                )
                c_seq += 1
    return parents, children


class PlatformKBIndexer:
    """Indexes CreatorOps platform help & policy docs into SQLite FTS5 + Milvus."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        vector_store: PlatformVectorStore | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        self.conn = conn
        self.vector_store = vector_store
        self.embedder = embedder
        ensure_platform_kb_schema(conn)

    def bump_kb_version(self, category: str) -> int:
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO platform_kb_versions (category, kb_version, updated_at)
                VALUES (?, 1, datetime('now'))
                ON CONFLICT(category) DO UPDATE SET
                    kb_version = platform_kb_versions.kb_version + 1,
                    updated_at = datetime('now')
                """,
                (category,),
            )
        row = self.conn.execute(
            "SELECT kb_version FROM platform_kb_versions WHERE category = ?",
            (category,),
        ).fetchone()
        return int(row["kb_version"]) if row else 1

    def read_kb_version(self, category: str | None = None) -> int:
        if category:
            row = self.conn.execute(
                "SELECT kb_version FROM platform_kb_versions WHERE category = ?",
                (category,),
            ).fetchone()
            return int(row["kb_version"]) if row else 0
        row = self.conn.execute(
            "SELECT COALESCE(SUM(kb_version), 0) AS total_ver FROM platform_kb_versions"
        ).fetchone()
        return int(row["total_ver"]) if row else 0

    def set_document_status(self, doc_id: str, status: DocumentStatus) -> bool:
        row = self.conn.execute(
            "SELECT category FROM platform_kb_documents WHERE doc_id = ?", (doc_id,)
        ).fetchone()
        if row is None:
            return False
        cat = str(row["category"])
        with self.conn:
            self.conn.execute(
                "UPDATE platform_kb_documents SET status = ?, updated_at = datetime('now') WHERE doc_id = ?",
                (status, doc_id),
            )
            self.conn.execute(
                "UPDATE platform_kb_children SET status = ? WHERE doc_id = ?",
                (status, doc_id),
            )
        if self.vector_store is not None:
            self.vector_store.update_doc_status(doc_id, status)
        self.bump_kb_version(cat)
        return True

    def index_document(self, doc: PlatformDocInput, *, force: bool = False) -> PlatformIndexResult:
        sha = _compute_sha(doc)
        if not force:
            existing = self.conn.execute(
                "SELECT content_sha256 FROM platform_kb_documents WHERE doc_id = ?",
                (doc.doc_id,),
            ).fetchone()
            if existing is not None and str(existing["content_sha256"]) == sha:
                counts = self.conn.execute(
                    """
                    SELECT
                        (SELECT COUNT(*) FROM platform_kb_parents WHERE doc_id = ?) AS p_cnt,
                        (SELECT COUNT(*) FROM platform_kb_children WHERE doc_id = ?) AS c_cnt
                    """,
                    (doc.doc_id, doc.doc_id),
                ).fetchone()
                return PlatformIndexResult(
                    doc_id=doc.doc_id,
                    category=doc.category,
                    indexed=False,
                    skipped_unchanged=True,
                    parent_count=int(counts["p_cnt"]),
                    child_count=int(counts["c_cnt"]),
                    superseded_doc_id=doc.supersedes_doc_id,
                )

        parents, children = _chunk_platform_doc(doc)
        vectors: list[list[float]] = []
        if self.vector_store is not None and self.embedder is not None and children:
            vectors = self.embedder.embed_documents([str(c["text"]) for c in children])

        with self.conn:
            old_ids = [
                str(r["child_id"])
                for r in self.conn.execute(
                    "SELECT child_id FROM platform_kb_children WHERE doc_id = ?", (doc.doc_id,)
                ).fetchall()
            ]
            if old_ids:
                self.conn.executemany(
                    "DELETE FROM platform_kb_fts WHERE child_id = ?",
                    [(cid,) for cid in old_ids],
                )
            self.conn.execute("DELETE FROM platform_kb_children WHERE doc_id = ?", (doc.doc_id,))
            self.conn.execute("DELETE FROM platform_kb_parents WHERE doc_id = ?", (doc.doc_id,))

            self.conn.execute(
                """
                INSERT INTO platform_kb_documents (
                    doc_id, category, source_type, title, status, supersedes_doc_id,
                    authority_weight, client_platform, min_client_version, max_client_version,
                    min_version_code, max_version_code, user_role,
                    effective_from, effective_to, effective_from_int, effective_to_int,
                    entry_path, deep_link, rule_ref, content_sha256, raw_content
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    category = excluded.category,
                    source_type = excluded.source_type,
                    title = excluded.title,
                    status = excluded.status,
                    supersedes_doc_id = excluded.supersedes_doc_id,
                    authority_weight = excluded.authority_weight,
                    client_platform = excluded.client_platform,
                    min_client_version = excluded.min_client_version,
                    max_client_version = excluded.max_client_version,
                    min_version_code = excluded.min_version_code,
                    max_version_code = excluded.max_version_code,
                    user_role = excluded.user_role,
                    effective_from = excluded.effective_from,
                    effective_to = excluded.effective_to,
                    effective_from_int = excluded.effective_from_int,
                    effective_to_int = excluded.effective_to_int,
                    entry_path = excluded.entry_path,
                    deep_link = excluded.deep_link,
                    rule_ref = excluded.rule_ref,
                    content_sha256 = excluded.content_sha256,
                    raw_content = excluded.raw_content,
                    updated_at = datetime('now')
                """,
                (
                    doc.doc_id,
                    doc.category,
                    doc.source_type,
                    doc.title,
                    doc.status,
                    doc.supersedes_doc_id,
                    doc.resolved_authority_weight(),
                    doc.client_platform,
                    doc.min_client_version,
                    doc.max_client_version,
                    doc.resolved_min_version_code(),
                    doc.resolved_max_version_code(),
                    doc.user_role,
                    doc.effective_from,
                    doc.effective_to,
                    doc.resolved_effective_from_int(),
                    doc.resolved_effective_to_int(),
                    doc.entry_path,
                    doc.deep_link,
                    doc.rule_ref,
                    sha,
                    doc.content,
                ),
            )
            self.conn.executemany(
                """
                INSERT INTO platform_kb_parents (
                    parent_id, doc_id, category, chunk_index, location_label, content, token_estimate
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        p["parent_id"],
                        p["doc_id"],
                        p["category"],
                        p["chunk_index"],
                        p["location_label"],
                        p["content"],
                        p["token_estimate"],
                    )
                    for p in parents
                ],
            )
            self.conn.executemany(
                """
                INSERT INTO platform_kb_children (
                    child_id, parent_id, doc_id, category, source_type, status,
                    chunk_index, authority_weight, client_platform,
                    min_version_code, max_version_code, user_role,
                    effective_from_int, effective_to_int, location_label, text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c["child_id"],
                        c["parent_id"],
                        c["doc_id"],
                        c["category"],
                        c["source_type"],
                        c["status"],
                        c["chunk_index"],
                        c["authority_weight"],
                        c["client_platform"],
                        c["min_version_code"],
                        c["max_version_code"],
                        c["user_role"],
                        c["effective_from_int"],
                        c["effective_to_int"],
                        c["location_label"],
                        c["text"],
                    )
                    for c in children
                ],
            )
            self.conn.executemany(
                """
                INSERT INTO platform_kb_fts (child_id, category, location_label, text)
                VALUES (?, ?, ?, ?)
                """,
                [
                    (
                        c["child_id"],
                        c["category"],
                        normalize_for_fts(str(c["location_label"])),
                        normalize_for_fts(str(c["text"])),
                    )
                    for c in children
                ],
            )

        if self.vector_store is not None:
            self.vector_store.delete_by_doc_id(doc.doc_id)
            if children and vectors:
                records = [
                    PlatformChunkRecord(
                        child_id=str(c["child_id"]),
                        parent_id=str(c["parent_id"]),
                        doc_id=str(c["doc_id"]),
                        category=str(c["category"]),
                        source_type=str(c["source_type"]),
                        status=str(c["status"]),
                        client_platform=str(c["client_platform"]),
                        min_version_code=int(str(c["min_version_code"])),
                        max_version_code=int(str(c["max_version_code"])),
                        user_role=str(c["user_role"]),
                        effective_from_int=int(str(c["effective_from_int"])),
                        effective_to_int=int(str(c["effective_to_int"])),
                        location_label=str(c["location_label"]),
                        authority_weight=float(str(c["authority_weight"])),
                        text=str(c["text"]),
                        embedding=vec,
                    )
                    for c, vec in zip(children, vectors, strict=True)
                ]
                self.vector_store.upsert(records)

        superseded_actual: str | None = None
        if (
            doc.supersedes_doc_id
            and doc.status == "current"
            and self.set_document_status(doc.supersedes_doc_id, "superseded")
        ):
            superseded_actual = doc.supersedes_doc_id

        self.bump_kb_version(doc.category)
        return PlatformIndexResult(
            doc_id=doc.doc_id,
            category=doc.category,
            indexed=True,
            skipped_unchanged=False,
            parent_count=len(parents),
            child_count=len(children),
            superseded_doc_id=superseded_actual,
        )

    def delete_document(self, doc_id: str) -> bool:
        row = self.conn.execute(
            "SELECT category FROM platform_kb_documents WHERE doc_id = ?", (doc_id,)
        ).fetchone()
        if row is None:
            return False
        cat = str(row["category"])
        with self.conn:
            old_ids = [
                str(r["child_id"])
                for r in self.conn.execute(
                    "SELECT child_id FROM platform_kb_children WHERE doc_id = ?", (doc_id,)
                ).fetchall()
            ]
            if old_ids:
                self.conn.executemany(
                    "DELETE FROM platform_kb_fts WHERE child_id = ?",
                    [(cid,) for cid in old_ids],
                )
            self.conn.execute("DELETE FROM platform_kb_documents WHERE doc_id = ?", (doc_id,))
        if self.vector_store is not None:
            self.vector_store.delete_by_doc_id(doc_id)
        self.bump_kb_version(cat)
        return True
