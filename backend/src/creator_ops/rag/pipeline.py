"""End-to-end Hybrid RAG retrieval pipeline with observability, concurrency locks, and semantic caching."""

from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from creator_ops.rag.context import build_citations_and_context
from creator_ops.rag.fusion import rrf_fuse
from creator_ops.rag.governance import apply_governance
from creator_ops.rag.models.base import Embedder, Reranker, RerankItem
from creator_ops.rag.query import IdentityQueryPlanner, QueryPlanner
from creator_ops.rag.storage import ChunkFilter, DenseHit, SQLiteBM25Store, VectorStore
from creator_ops.rag.types import FusedCandidate, RetrievalResult, RetrievalTrace, SparseHit
from creator_ops.serving.semantic_cache import VersionedSemanticCache, read_kb_version

if TYPE_CHECKING:
    pass


@dataclass(frozen=True, slots=True)
class RetrievalConfig:
    """Tunable pipeline parameters enabling clean ablation & serving optimization studies."""

    enable_dense: bool = True
    enable_sparse: bool = True
    enable_rerank: bool = True
    enable_governance: bool = True
    dense_top_k: int = 50
    sparse_top_k: int = 50
    rrf_k: int = 60
    rrf_top_k: int = 30
    dense_weight: float = 1.0
    sparse_weight: float = 1.0
    rerank_top_k: int = 8
    final_top_k: int = 5
    min_rerank_score: float = 0.05
    sufficient_score_threshold: float = 0.20
    authority_boost_alpha: float = 0.15
    max_context_chars: int = 6000
    milvus_consistency_level: str | None = None
    use_cache: bool = True

    def cache_signature(self) -> str:
        return (
            f"d={int(self.enable_dense)}:s={int(self.enable_sparse)}:"
            f"r={int(self.enable_rerank)}:g={int(self.enable_governance)}:"
            f"k={self.final_top_k}:m={self.min_rerank_score:.2f}"
        )


class RAGPipeline:
    """
    Orchestrates:
      Versioned Semantic Cache (Tier 1 exact -> Tier 2 cosine)
      -> QueryPlan -> Pre-filter -> Dense(Milvus) + Sparse(SQLite FTS5) -> RRF
      -> Cross-Encoder Rerank(Qwen3) -> Authority/Lifecycle Governance
      -> Parent-Chunk Hydration + Structured Citations + Full Trace
    """

    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        vector_store: VectorStore | None = None,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        bm25_store: SQLiteBM25Store | None = None,
        query_planner: QueryPlanner | None = None,
        default_config: RetrievalConfig | None = None,
        semantic_cache: VersionedSemanticCache[RetrievalResult] | None = None,
        db_lock: threading.RLock | None = None,
    ) -> None:
        self.conn = conn
        self._db_lock = db_lock or threading.RLock()
        self.vector_store = vector_store
        self.embedder = embedder
        self.reranker = reranker
        self.bm25_store = bm25_store or SQLiteBM25Store(conn, db_lock=self._db_lock)
        self.query_planner = query_planner or IdentityQueryPlanner()
        self.default_config = default_config or RetrievalConfig()
        self.semantic_cache = semantic_cache

    def _clone_cached_result(
        self,
        cached: RetrievalResult,
        *,
        original_query: str,
        tier: str,
        similarity: float,
        timings: dict[str, float],
    ) -> RetrievalResult:
        trace_timings = dict(timings)
        trace_timings["cache_hit"] = 1.0 if tier == "exact" else 2.0
        trace_timings["cache_similarity"] = similarity
        new_trace = replace(
            cached.trace,
            original_query=original_query,
            timings_ms=trace_timings,
        )
        return replace(cached, query=original_query, trace=new_trace)

    def retrieve(
        self,
        query: str,
        *,
        extra_queries: Sequence[str] = (),
        chunk_filter: ChunkFilter | None = None,
        config: RetrievalConfig | None = None,
    ) -> RetrievalResult:
        cfg = config or self.default_config
        timings: dict[str, float] = {}
        t_total = time.perf_counter()

        # 1. Query planning
        t0 = time.perf_counter()
        plan = self.query_planner.plan(
            query,
            extra_queries=extra_queries,
            chunk_filter=chunk_filter,
        )
        timings["query_plan"] = round((time.perf_counter() - t0) * 1000, 2)

        dense_active = cfg.enable_dense and self.vector_store is not None and self.embedder is not None
        sparse_active = cfg.enable_sparse
        rerank_active = cfg.enable_rerank and self.reranker is not None
        cache_active = (
            self.semantic_cache is not None
            and cfg.use_cache
            and not extra_queries
            and bool(plan.original_query)
        )

        scope_key = ""
        kb_version = 0
        if cache_active:
            assert self.semantic_cache is not None
            scope_key = (
                f"{plan.chunk_filter.video_id or '__global__'}|"
                f"{plan.chunk_filter.to_milvus_expr()}|{cfg.cache_signature()}"
            )
            with self._db_lock:
                kb_version = read_kb_version(self.conn, plan.chunk_filter.video_id)

            # Tier 1 exact lookup (zero GPU / zero Milvus)
            t_c1 = time.perf_counter()
            exact = self.semantic_cache.lookup_exact(scope_key, kb_version, plan.original_query)
            timings["cache_lookup"] = round((time.perf_counter() - t_c1) * 1000, 2)
            if exact.hit and exact.value is not None:
                timings["dense_recall"] = 0.0
                timings["sparse_recall"] = 0.0
                timings["rrf_fusion"] = 0.0
                timings["rerank"] = 0.0
                timings["governance"] = 0.0
                timings["context_build"] = 0.0
                timings["total"] = round((time.perf_counter() - t_total) * 1000, 2)
                return self._clone_cached_result(
                    exact.value,
                    original_query=plan.original_query,
                    tier="exact",
                    similarity=1.0,
                    timings=timings,
                )

        # 2. Multi-channel recall (embed once; check Tier 2 semantic cache before Milvus/Rerank)
        dense_lists: list[tuple[str, Sequence[DenseHit]]] = []
        sparse_lists: list[tuple[str, Sequence[SparseHit]]] = []
        primary_q_vec: list[float] | None = None

        if dense_active and plan.queries:
            assert self.embedder is not None
            assert self.vector_store is not None
            t_emb = time.perf_counter()
            q_vecs = self.embedder.embed_queries(plan.queries)
            emb_ms = (time.perf_counter() - t_emb) * 1000.0
            primary_q_vec = q_vecs[0]

            if cache_active:
                assert self.semantic_cache is not None
                t_c2 = time.perf_counter()
                sem = self.semantic_cache.lookup_semantic(scope_key, kb_version, primary_q_vec)
                timings["cache_lookup"] = round(
                    timings.get("cache_lookup", 0.0) + (time.perf_counter() - t_c2) * 1000, 2
                )
                if sem.hit and sem.value is not None:
                    timings["embed_query"] = round(emb_ms, 2)
                    timings["dense_recall"] = round(emb_ms, 2)
                    timings["sparse_recall"] = 0.0
                    timings["rrf_fusion"] = 0.0
                    timings["rerank"] = 0.0
                    timings["governance"] = 0.0
                    timings["context_build"] = 0.0
                    timings["total"] = round((time.perf_counter() - t_total) * 1000, 2)
                    return self._clone_cached_result(
                        sem.value,
                        original_query=plan.original_query,
                        tier="semantic",
                        similarity=sem.similarity,
                        timings=timings,
                    )

            t_vec = time.perf_counter()
            for q_text, q_vec in zip(plan.queries, q_vecs, strict=True):
                hits = self.vector_store.search(
                    q_vec,
                    top_k=cfg.dense_top_k,
                    chunk_filter=plan.chunk_filter,
                    consistency_level=cfg.milvus_consistency_level,
                )
                dense_lists.append((q_text, hits))
            vec_ms = (time.perf_counter() - t_vec) * 1000.0
            timings["embed_query"] = round(emb_ms, 2)
            timings["milvus_search"] = round(vec_ms, 2)
            timings["dense_recall"] = round(emb_ms + vec_ms, 2)
        else:
            if cache_active:
                assert self.semantic_cache is not None
                self.semantic_cache.record_miss()
            timings["dense_recall"] = 0.0

        if sparse_active and plan.queries:
            t_s = time.perf_counter()
            for q_text in plan.queries:
                hits = self.bm25_store.search(
                    q_text,
                    top_k=cfg.sparse_top_k,
                    chunk_filter=plan.chunk_filter,
                )
                sparse_lists.append((q_text, hits))
            timings["sparse_recall"] = round((time.perf_counter() - t_s) * 1000, 2)
        else:
            timings["sparse_recall"] = 0.0

        dense_count = len({h.child_id for _, lst in dense_lists for h in lst})
        sparse_count = len({h.child_id for _, lst in sparse_lists for h in lst})

        # 3. RRF Fusion
        t_rrf = time.perf_counter()
        fused: list[FusedCandidate] = rrf_fuse(
            dense_lists,
            sparse_lists,
            k=cfg.rrf_k,
            dense_weight=cfg.dense_weight,
            sparse_weight=cfg.sparse_weight,
            top_k=cfg.rrf_top_k,
        )
        timings["rrf_fusion"] = round((time.perf_counter() - t_rrf) * 1000, 2)

        # 4. Cross-Encoder Reranking
        scored_pairs: list[tuple[FusedCandidate, float | None]] = []
        if rerank_active and fused:
            assert self.reranker is not None
            t_rr = time.perf_counter()
            items = [RerankItem(item_id=c.child_id, text=c.text) for c in fused]
            reranked = self.reranker.rerank(plan.original_query, items, top_k=cfg.rerank_top_k)
            by_id = {c.child_id: c for c in fused}
            scored_pairs = [(by_id[r.item_id], r.score) for r in reranked if r.item_id in by_id]
            timings["rerank"] = round((time.perf_counter() - t_rr) * 1000, 2)
        else:
            scored_pairs = [(c, None) for c in fused[: cfg.rerank_top_k]]
            timings["rerank"] = 0.0

        # 5. Authority, Superseding, and Confidence Governance
        t_gov = time.perf_counter()
        with self._db_lock:
            gov = apply_governance(
                self.conn,
                scored_pairs,
                enable_governance=cfg.enable_governance,
                min_rerank_score=cfg.min_rerank_score,
                authority_boost_alpha=cfg.authority_boost_alpha,
                filter_inactive=(plan.chunk_filter.status == "current"),
            )
        timings["governance"] = round((time.perf_counter() - t_gov) * 1000, 2)

        # 6. Parent Hydration & Citation Assembly
        t_ctx = time.perf_counter()
        with self._db_lock:
            citations, context_text = build_citations_and_context(
                self.conn,
                gov.kept,
                top_k=cfg.final_top_k,
                max_context_chars=cfg.max_context_chars,
            )
        timings["context_build"] = round((time.perf_counter() - t_ctx) * 1000, 2)
        timings["total"] = round((time.perf_counter() - t_total) * 1000, 2)

        top_score = citations[0].final_score if citations else 0.0
        if rerank_active:
            top_rerank = citations[0].rerank_score if citations else 0.0
            has_sufficient = bool(
                citations and (top_rerank or 0.0) >= cfg.sufficient_score_threshold
            )
        else:
            has_sufficient = bool(citations)

        candidate_debug = [
            {
                "child_id": rc.candidate.child_id,
                "doc_id": rc.candidate.doc_id,
                "video_id": rc.candidate.video_id,
                "source_type": rc.candidate.source_type,
                "location_label": rc.candidate.location_label,
                "dense_rank": rc.candidate.dense_rank,
                "bm25_rank": rc.candidate.bm25_rank,
                "rrf_score": round(rc.candidate.rrf_score, 6),
                "rerank_score": round(rc.rerank_score, 4) if rc.rerank_score is not None else None,
                "final_score": round(rc.final_score, 4),
                "notes": list(rc.governance_notes),
            }
            for rc in gov.kept[: cfg.rerank_top_k]
        ]

        trace = RetrievalTrace(
            original_query=plan.original_query,
            executed_queries=plan.queries,
            filter_expr=plan.chunk_filter.to_milvus_expr(),
            dense_enabled=dense_active,
            sparse_enabled=sparse_active,
            rerank_enabled=rerank_active,
            governance_enabled=cfg.enable_governance,
            dense_candidates=dense_count,
            sparse_candidates=sparse_count,
            fused_candidates=len(fused),
            reranked_candidates=len(scored_pairs),
            returned_citations=len(citations),
            dropped_low_confidence=gov.dropped_low_confidence,
            superseded_filtered=gov.superseded_filtered,
            timings_ms=timings,
            candidate_debug=candidate_debug,
        )

        result = RetrievalResult(
            query=plan.original_query,
            citations=citations,
            context_text=context_text,
            has_sufficient_evidence=has_sufficient,
            top_score=top_score,
            trace=trace,
        )

        if cache_active:
            assert self.semantic_cache is not None
            self.semantic_cache.put(
                scope_key,
                kb_version,
                plan.original_query,
                result,
                query_vector=primary_q_vec,
            )

        return result
