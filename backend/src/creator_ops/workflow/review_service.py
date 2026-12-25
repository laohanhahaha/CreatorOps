"""Human-in-the-loop review workflow, knowledge feedback loop (approved_qa), and errata publishing."""

from __future__ import annotations

import sqlite3
import uuid
from dataclasses import asdict, dataclass
from typing import Any, Literal

from creator_ops.rag.ingestion import KnowledgeIndexer
from creator_ops.rag.types import DocumentInput

ReviewDecisionKind = Literal["approve", "edit_approve", "reject"]
GapStatusKind = Literal["open", "resolved", "ignored"]


@dataclass(frozen=True, slots=True)
class ReviewDecisionResult:
    """Outcome of a creator reviewing a pending Agent draft."""

    draft_id: str
    review_status: str
    final_text: str | None
    promoted_doc_id: str | None
    superseded_doc_id: str | None
    resolved_gap_count: int
    kb_version: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ErrataPublishResult:
    """Outcome of publishing a pinned errata document."""

    doc_id: str
    video_id: str
    superseded_doc_id: str | None
    child_count: int
    kb_version: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class SeedResult:
    """Outcome of seeding the built-in 6-episode AI tutorial corpus."""

    videos_seeded: int
    documents_indexed: int
    documents_skipped: int
    total_parents: int
    total_children: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ReviewWorkflowService:
    """Coordinates creator review approvals, approved_qa knowledge feedback, and errata updates."""

    def __init__(self, conn: sqlite3.Connection, indexer: KnowledgeIndexer) -> None:
        self.conn = conn
        self.indexer = indexer

    def decide_review(
        self,
        draft_id: str,
        *,
        decision: ReviewDecisionKind,
        final_text: str | None = None,
        promote_to_kb: bool = False,
        supersedes_doc_id: str | None = None,
        qa_title: str | None = None,
    ) -> ReviewDecisionResult:
        row = self.conn.execute(
            """
            SELECT r.draft_id, r.comment_id, r.video_id, r.action, r.draft_text,
                   r.review_status, r.promoted_doc_id, c.content AS comment_text
            FROM review_drafts r
            LEFT JOIN comments c ON c.comment_id = r.comment_id
            WHERE r.draft_id = ?
            """,
            (draft_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"Review draft '{draft_id}' not found.")

        video_id = str(row["video_id"])
        comment_id = str(row["comment_id"])
        comment_text = str(row["comment_text"] or "").strip()
        original_draft = str(row["draft_text"])

        if decision == "approve":
            new_status = "approved"
            resolved_text: str | None = original_draft
        elif decision == "edit_approve":
            edited = (final_text or "").strip()
            if not edited:
                raise ValueError("final_text is required for edit_approve.")
            new_status = "edited_approved"
            resolved_text = edited
        else:
            new_status = "rejected"
            resolved_text = (final_text or "").strip() or None

        promoted_doc_id: str | None = row["promoted_doc_id"]
        superseded_actual: str | None = None
        resolved_gaps = 0

        if promote_to_kb and decision in ("approve", "edit_approve") and resolved_text:
            doc_id = f"qa_{draft_id}"
            qa_body = (
                f"审核沉淀问答：\n"
                f"观众提问：{comment_text or '（未附原文）'}\n"
                f"UP 主审核回复：{resolved_text}"
            )
            title = (qa_title or "").strip() or (comment_text[:40] if comment_text else f"审核沉淀 {draft_id}")
            idx_res = self.indexer.index_document(
                DocumentInput(
                    doc_id=doc_id,
                    video_id=video_id,
                    source_type="approved_qa",
                    title=title,
                    content=qa_body,
                    supersedes_doc_id=supersedes_doc_id or None,
                    location_label="审核沉淀问答",
                ),
                force=True,
            )
            promoted_doc_id = idx_res.doc_id
            superseded_actual = idx_res.superseded_doc_id

        with self.conn:
            self.conn.execute(
                """
                UPDATE review_drafts
                SET review_status = ?, final_text = ?, promoted_doc_id = ?, updated_at = datetime('now')
                WHERE draft_id = ?
                """,
                (new_status, resolved_text, promoted_doc_id, draft_id),
            )
            if decision in ("approve", "edit_approve") and comment_id:
                cur = self.conn.execute(
                    """
                    UPDATE knowledge_gaps
                    SET status = 'resolved'
                    WHERE comment_id = ? AND status = 'open'
                    """,
                    (comment_id,),
                )
                resolved_gaps = int(cur.rowcount or 0)

        kb_ver = self.indexer.get_video_kb_version(video_id)
        return ReviewDecisionResult(
            draft_id=draft_id,
            review_status=new_status,
            final_text=resolved_text,
            promoted_doc_id=promoted_doc_id,
            superseded_doc_id=superseded_actual,
            resolved_gap_count=resolved_gaps,
            kb_version=kb_ver,
        )

    def publish_errata(
        self,
        *,
        video_id: str,
        title: str,
        content: str,
        doc_id: str | None = None,
        supersedes_doc_id: str | None = None,
        software_version: str = "",
    ) -> ErrataPublishResult:
        resolved_doc_id = (doc_id or "").strip() or f"{video_id}_errata_{uuid.uuid4().hex[:6]}"
        res = self.indexer.index_document(
            DocumentInput(
                doc_id=resolved_doc_id,
                video_id=video_id,
                source_type="pinned_errata",
                title=title.strip() or "置顶更正",
                content=content.strip(),
                supersedes_doc_id=supersedes_doc_id or None,
                software_version=software_version.strip(),
                location_label="置顶更正",
            ),
            force=True,
        )
        return ErrataPublishResult(
            doc_id=res.doc_id,
            video_id=res.video_id,
            superseded_doc_id=res.superseded_doc_id,
            child_count=res.child_count,
            kb_version=self.indexer.get_video_kb_version(video_id),
        )

    def update_gap_status(self, gap_id: str, status: GapStatusKind) -> bool:
        with self.conn:
            cur = self.conn.execute(
                "UPDATE knowledge_gaps SET status = ? WHERE gap_id = ?",
                (status, gap_id),
            )
        return bool(cur.rowcount and cur.rowcount > 0)

    def seed_demo_corpus(self) -> SeedResult:
        """Idempotently load the 6-episode Creator AI tutorial corpus into SQLite + Milvus."""
        from evals.datasets.creator_ai_v1_corpus import DOCUMENTS, VIDEOS

        for video in VIDEOS:
            self.indexer.upsert_video(video)

        indexed = 0
        skipped = 0
        parents = 0
        children = 0
        for doc in DOCUMENTS:
            res = self.indexer.index_document(doc)
            if res.indexed:
                indexed += 1
            else:
                skipped += 1
            parents += res.parent_count
            children += res.child_count

        return SeedResult(
            videos_seeded=len(VIDEOS),
            documents_indexed=indexed,
            documents_skipped=skipped,
            total_parents=parents,
            total_children=children,
        )
