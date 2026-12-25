"""Post-rerank authority, superseding, and confidence-threshold governance."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass

from creator_ops.rag.types import FusedCandidate, RankedCandidate


@dataclass(frozen=True, slots=True)
class GovernanceReport:
    """Output of post-rerank authority & superseding governance."""

    kept: list[RankedCandidate]
    superseded_filtered: int
    dropped_low_confidence: int


def _load_inactive_doc_ids(conn: sqlite3.Connection, doc_ids: Sequence[str]) -> set[str]:
    if not doc_ids:
        return set()
    unique_ids = list(dict.fromkeys(doc_ids))
    placeholders = ",".join("?" for _ in unique_ids)
    rows = conn.execute(
        f"SELECT doc_id FROM knowledge_documents WHERE doc_id IN ({placeholders}) AND status != 'current'",
        unique_ids,
    ).fetchall()
    return {str(r["doc_id"]) for r in rows}


def apply_governance(
    conn: sqlite3.Connection,
    scored_candidates: Sequence[tuple[FusedCandidate, float | None]],
    *,
    enable_governance: bool = True,
    min_rerank_score: float = 0.25,
    authority_boost_alpha: float = 0.25,
    filter_inactive: bool = True,
) -> GovernanceReport:
    """
    Enforce knowledge lifecycle and authority precedence after reranking:
    1. Reject any chunk belonging to a `superseded` or `archived` document.
    2. Reject low-confidence candidates below `min_rerank_score` (when reranker ran).
    3. Apply bounded authority boost (`pinned_errata` > `approved_qa` > `resource_link` > `subtitle`)
       only to candidates that passed relevance filtering, so an irrelevant errata never outranks
       a genuinely relevant subtitle passage.
    """
    inactive_docs = (
        _load_inactive_doc_ids(conn, [c.doc_id for c, _ in scored_candidates])
        if filter_inactive
        else set()
    )

    superseded_filtered = 0
    dropped_low_confidence = 0
    ranked: list[RankedCandidate] = []

    for cand, rerank_score in scored_candidates:
        if filter_inactive and (cand.status != "current" or cand.doc_id in inactive_docs):
            superseded_filtered += 1
            continue

        notes: list[str] = []
        base_score = rerank_score if rerank_score is not None else cand.rrf_score

        if enable_governance and rerank_score is not None and rerank_score < min_rerank_score:
            dropped_low_confidence += 1
            continue

        final_score = base_score
        if enable_governance and cand.authority_weight != 1.0:
            multiplier = 1.0 + authority_boost_alpha * (cand.authority_weight - 1.0)
            final_score = base_score * max(0.5, multiplier)
            if cand.authority_weight > 1.0:
                notes.append(f"authority_boost:{cand.source_type}(x{multiplier:.2f})")

        ranked.append(
            RankedCandidate(
                candidate=cand,
                rerank_score=rerank_score,
                final_score=final_score,
                governance_notes=tuple(notes),
            )
        )

    ranked.sort(
        key=lambda r: (
            -r.final_score,
            -(r.rerank_score if r.rerank_score is not None else 0.0),
            -r.candidate.rrf_score,
            r.candidate.child_id,
        )
    )
    return GovernanceReport(
        kept=ranked,
        superseded_filtered=superseded_filtered,
        dropped_low_confidence=dropped_low_confidence,
    )
