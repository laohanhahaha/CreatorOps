"""Reciprocal Rank Fusion (RRF) across multi-query dense and sparse recall lists."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from creator_ops.rag.storage.milvus_store import DenseHit
from creator_ops.rag.types import FusedCandidate, SparseHit


@dataclass(slots=True)
class _Accumulator:
    child_id: str
    parent_id: str
    doc_id: str
    video_id: str
    source_type: str
    status: str
    location_label: str
    time_start_sec: float | None
    time_end_sec: float | None
    authority_weight: float
    text: str
    software_version: str
    rrf_score: float = 0.0
    dense_rank: int | None = None
    bm25_rank: int | None = None
    dense_score: float | None = None
    bm25_score: float | None = None
    queries: list[str] | None = None

    def add_query(self, query: str) -> None:
        if self.queries is None:
            self.queries = []
        if query not in self.queries:
            self.queries.append(query)


def rrf_fuse(
    dense_lists: Sequence[tuple[str, Sequence[DenseHit]]],
    sparse_lists: Sequence[tuple[str, Sequence[SparseHit]]],
    *,
    k: int = 60,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.0,
    top_k: int = 30,
) -> list[FusedCandidate]:
    """
    Fuse one or more dense and sparse ranked hit lists via Reciprocal Rank Fusion.

    Each list is tagged with the query string that produced it so multi-query recall
    retains full provenance (`dense_rank`, `bm25_rank`, `matched_queries`).
    """
    if k <= 0:
        raise ValueError("rrf k must be positive.")

    pool: dict[str, _Accumulator] = {}

    for query, hits in dense_lists:
        for hit in hits:
            acc = pool.get(hit.child_id)
            if acc is None:
                acc = _Accumulator(
                    child_id=hit.child_id,
                    parent_id=hit.parent_id,
                    doc_id=hit.doc_id,
                    video_id=hit.video_id,
                    source_type=hit.source_type,
                    status=hit.status,
                    location_label=hit.location_label,
                    time_start_sec=hit.time_start_sec if hit.time_start_sec >= 0 else None,
                    time_end_sec=hit.time_end_sec if hit.time_end_sec >= 0 else None,
                    authority_weight=hit.authority_weight,
                    text=hit.text,
                    software_version=str(hit.extra.get("software_version", "")),
                )
                pool[hit.child_id] = acc

            acc.rrf_score += dense_weight / (k + hit.rank)
            if acc.dense_rank is None or hit.rank < acc.dense_rank:
                acc.dense_rank = hit.rank
            if acc.dense_score is None or hit.score > acc.dense_score:
                acc.dense_score = hit.score
            acc.add_query(query)

    for query, hits in sparse_lists:
        for hit in hits:
            acc = pool.get(hit.child_id)
            if acc is None:
                acc = _Accumulator(
                    child_id=hit.child_id,
                    parent_id=hit.parent_id,
                    doc_id=hit.doc_id,
                    video_id=hit.video_id,
                    source_type=hit.source_type,
                    status=hit.status,
                    location_label=hit.location_label,
                    time_start_sec=hit.time_start_sec,
                    time_end_sec=hit.time_end_sec,
                    authority_weight=hit.authority_weight,
                    text=hit.text,
                    software_version=hit.software_version,
                )
                pool[hit.child_id] = acc

            acc.rrf_score += sparse_weight / (k + hit.rank)
            if acc.bm25_rank is None or hit.rank < acc.bm25_rank:
                acc.bm25_rank = hit.rank
            if acc.bm25_score is None or hit.score > acc.bm25_score:
                acc.bm25_score = hit.score
            acc.add_query(query)

    fused = [
        FusedCandidate(
            child_id=acc.child_id,
            parent_id=acc.parent_id,
            doc_id=acc.doc_id,
            video_id=acc.video_id,
            source_type=acc.source_type,
            status=acc.status,
            location_label=acc.location_label,
            time_start_sec=acc.time_start_sec,
            time_end_sec=acc.time_end_sec,
            authority_weight=acc.authority_weight,
            text=acc.text,
            rrf_score=acc.rrf_score,
            dense_rank=acc.dense_rank,
            bm25_rank=acc.bm25_rank,
            dense_score=acc.dense_score,
            bm25_score=acc.bm25_score,
            matched_queries=tuple(acc.queries or ()),
            software_version=acc.software_version,
        )
        for acc in pool.values()
    ]
    fused.sort(key=lambda c: (-c.rrf_score, -c.authority_weight, c.child_id))
    return fused[:top_k]
