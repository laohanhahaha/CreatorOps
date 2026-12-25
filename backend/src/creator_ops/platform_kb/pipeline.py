"""Hybrid RAG pipeline for CreatorOps platform help & versioned policy KB (M8)."""

from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import Sequence
from dataclasses import replace

from creator_ops.rag.fusion import rrf_fuse
from creator_ops.rag.models.base import Embedder, Reranker, RerankItem
from creator_ops.rag.pipeline import RetrievalConfig
from creator_ops.rag.storage import DenseHit
from creator_ops.rag.storage.bm25_store import build_fts_query
from creator_ops.rag.types import (
    FusedCandidate,
    RetrievalTrace,
    SparseHit,
)
from creator_ops.serving.semantic_cache import VersionedSemanticCache

from .evidence import evidence_gaps
from .types import (
    PlatformChunkFilter,
    PlatformCitation,
    PlatformRetrievalResult,
    date_to_int,
    expand_role_scopes,
    version_to_code,
)
from .vector_store import PlatformVectorStore


def _read_pkb_version(conn: sqlite3.Connection, category: str | None) -> int:
    if category:
        row = conn.execute(
            "SELECT kb_version FROM platform_kb_versions WHERE category = ?",
            (category,),
        ).fetchone()
        return int(row["kb_version"]) if row else 0
    row = conn.execute(
        "SELECT COALESCE(SUM(kb_version), 0) AS total_ver FROM platform_kb_versions"
    ).fetchone()
    return int(row["total_ver"]) if row else 0


class PlatformSQLiteBM25Store:
    """Sparse BM25 store over `platform_kb_fts` with matching metadata pre-filters."""

    def __init__(self, conn: sqlite3.Connection, *, db_lock: threading.RLock | None = None) -> None:
        self.conn = conn
        self._lock = db_lock or threading.RLock()

    def search(
        self,
        query: str,
        *,
        top_k: int = 50,
        chunk_filter: PlatformChunkFilter | None = None,
    ) -> list[SparseHit]:
        fts_expr = build_fts_query(query)
        if not fts_expr:
            return []

        sql = (
            "SELECT c.child_id, c.parent_id, c.doc_id, c.category, c.source_type, "
            "c.status, c.location_label, c.authority_weight, c.text, "
            "bm25(platform_kb_fts, 1.5, 1.0) AS bm25_raw "
            "FROM platform_kb_fts f "
            "JOIN platform_kb_children c ON c.child_id = f.child_id "
            "WHERE platform_kb_fts MATCH ? "
        )
        params: list[object] = [fts_expr]

        if chunk_filter is not None:
            eff_status = chunk_filter.effective_status()
            if eff_status:
                sql += "AND c.status = ? "
                params.append(eff_status)
            if chunk_filter.category:
                sql += "AND c.category = ? "
                params.append(chunk_filter.category)
            if chunk_filter.categories:
                ph = ",".join("?" for _ in chunk_filter.categories)
                sql += f"AND c.category IN ({ph}) "
                params.extend(chunk_filter.categories)
            if chunk_filter.source_types:
                ph = ",".join("?" for _ in chunk_filter.source_types)
                sql += f"AND c.source_type IN ({ph}) "
                params.extend(chunk_filter.source_types)
            if chunk_filter.client_platform and chunk_filter.client_platform != "all":
                sql += "AND c.client_platform IN ('all', ?) "
                params.append(chunk_filter.client_platform)
            if chunk_filter.client_version:
                v_code = version_to_code(chunk_filter.client_version, default=-1)
                if v_code >= 0:
                    sql += "AND c.min_version_code <= ? AND c.max_version_code >= ? "
                    params.extend([v_code, v_code])
            if chunk_filter.user_role:
                allowed = expand_role_scopes(chunk_filter.user_role)
                if allowed:
                    ph = ",".join("?" for _ in allowed)
                    sql += f"AND c.user_role IN ({ph}) "
                    params.extend(allowed)
            if chunk_filter.effective_on:
                d_int = date_to_int(chunk_filter.effective_on, default=-1)
                if d_int > 0:
                    sql += "AND c.effective_from_int <= ? AND c.effective_to_int >= ? "
                    params.extend([d_int, d_int])

        sql += "ORDER BY bm25_raw ASC, c.authority_weight DESC LIMIT ?"
        params.append(top_k)

        with self._lock:
            rows = self.conn.execute(sql, params).fetchall()

        hits: list[SparseHit] = []
        for rank_idx, row in enumerate(rows, start=1):
            hits.append(
                SparseHit(
                    child_id=str(row["child_id"]),
                    parent_id=str(row["parent_id"]),
                    doc_id=str(row["doc_id"]),
                    video_id=str(row["category"]),  # carrier slot for RRF reuse
                    source_type=str(row["source_type"]),
                    status=str(row["status"]),
                    location_label=str(row["location_label"]),
                    time_start_sec=None,
                    time_end_sec=None,
                    authority_weight=float(row["authority_weight"]),
                    text=str(row["text"]),
                    score=max(0.0, -float(row["bm25_raw"])),
                    rank=rank_idx,
                )
            )
        return hits


class PlatformRAGPipeline:
    """
    Reuses CreatorOps's core RRF, Qwen3 Embedding/Reranker, and VersionedSemanticCache
    with platform-native metadata pre-filtering & account-isolated caching:
      - client_platform ('web', 'ios', 'android', 'desktop_win', 'desktop_mac', 'all')
      - client_version (numeric semver range matching)
      - user_role (hierarchical scope expansion)
      - effective_on (point-in-time YYYYMMDD policy filtering)
      - category / source_type / status lifecycle governance
    """

    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        vector_store: PlatformVectorStore | None = None,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        default_config: RetrievalConfig | None = None,
        adaptive_rerank: bool = True,
        verify_evidence: bool = True,
        semantic_cache: VersionedSemanticCache[PlatformRetrievalResult] | None = None,
        db_lock: threading.RLock | None = None,
    ) -> None:
        self.conn = conn
        self._db_lock = db_lock or threading.RLock()
        self.vector_store = vector_store
        self.embedder = embedder
        self.reranker = reranker
        self.bm25_store = PlatformSQLiteBM25Store(conn, db_lock=self._db_lock)
        self.default_config = default_config or RetrievalConfig(
            min_rerank_score=0.05,
            sufficient_score_threshold=0.20,
            authority_boost_alpha=0.15,
        )
        self.adaptive_rerank = adaptive_rerank
        self.verify_evidence = verify_evidence
        self.semantic_cache = semantic_cache

    def _clone_cached(
        self,
        cached: PlatformRetrievalResult,
        *,
        query: str,
        tier: str,
        similarity: float,
        timings: dict[str, float],
    ) -> PlatformRetrievalResult:
        trace = replace(cached.trace, original_query=query, timings_ms=timings)
        return replace(
            cached,
            query=query,
            trace=trace,
            cache_metadata={"hit": True, "tier": tier, "similarity": similarity},
        )

    def _apply_platform_governance(
        self,
        scored: Sequence[tuple[FusedCandidate, float | None]],
        *,
        enable_governance: bool,
        min_rerank_score: float,
        authority_boost_alpha: float,
        filter_inactive: bool,
    ) -> tuple[list[tuple[FusedCandidate, float | None, float, tuple[str, ...]]], int, int]:
        inactive_docs: set[str] = set()
        if filter_inactive and scored:
            doc_ids = list(dict.fromkeys(c.doc_id for c, _ in scored))
            ph = ",".join("?" for _ in doc_ids)
            with self._db_lock:
                rows = self.conn.execute(
                    f"SELECT doc_id FROM platform_kb_documents WHERE doc_id IN ({ph}) AND status != 'current'",
                    doc_ids,
                ).fetchall()
            inactive_docs = {str(r["doc_id"]) for r in rows}

        superseded_filtered = 0
        dropped_low_conf = 0
        kept: list[tuple[FusedCandidate, float | None, float, tuple[str, ...]]] = []

        for cand, rr_score in scored:
            if filter_inactive and (cand.status != "current" or cand.doc_id in inactive_docs):
                superseded_filtered += 1
                continue
            base = rr_score if rr_score is not None else cand.rrf_score
            if enable_governance and rr_score is not None and rr_score < min_rerank_score:
                dropped_low_conf += 1
                continue

            notes: list[str] = []
            final_score = base
            if enable_governance and cand.authority_weight != 1.0:
                mult = 1.0 + authority_boost_alpha * (cand.authority_weight - 1.0)
                final_score = base * max(0.5, mult)
                if cand.authority_weight > 1.0:
                    notes.append(f"authority_boost:{cand.source_type}(x{mult:.2f})")
            kept.append((cand, rr_score, final_score, tuple(notes)))

        kept.sort(
            key=lambda item: (
                -item[2],
                -(item[1] if item[1] is not None else 0.0),
                -item[0].rrf_score,
                item[0].child_id,
            )
        )
        return kept, superseded_filtered, dropped_low_conf

    def _hydrate_citations(
        self,
        ranked: Sequence[tuple[FusedCandidate, float | None, float, tuple[str, ...]]],
        *,
        top_k: int,
        max_context_chars: int,
    ) -> tuple[tuple[PlatformCitation, ...], str]:
        if not ranked or top_k <= 0:
            return (), ""
        selected: list[tuple[FusedCandidate, float | None, float, tuple[str, ...]]] = []
        seen_parents: set[str] = set()
        for item in ranked:
            pid = item[0].parent_id
            if pid in seen_parents:
                continue
            seen_parents.add(pid)
            selected.append(item)
            if len(selected) >= top_k:
                break

        parent_ids = [it[0].parent_id for it in selected]
        doc_ids = list(dict.fromkeys(it[0].doc_id for it in selected))
        p_ph = ",".join("?" for _ in parent_ids)
        d_ph = ",".join("?" for _ in doc_ids)

        with self._db_lock:
            parent_rows = {
                str(r["parent_id"]): r
                for r in self.conn.execute(
                    f"SELECT parent_id, content FROM platform_kb_parents WHERE parent_id IN ({p_ph})",
                    parent_ids,
                ).fetchall()
            }
            doc_rows = {
                str(r["doc_id"]): r
                for r in self.conn.execute(
                    f"SELECT doc_id, title, category, status, client_platform, "
                    f"min_client_version, max_client_version, user_role, "
                    f"effective_from, effective_to, entry_path, deep_link, rule_ref "
                    f"FROM platform_kb_documents WHERE doc_id IN ({d_ph})",
                    doc_ids,
                ).fetchall()
            }

        citations: list[PlatformCitation] = []
        blocks: list[str] = []
        used = 0
        for idx, (cand, rr_score, final_score, notes) in enumerate(selected, start=1):
            p_row = parent_rows.get(cand.parent_id)
            d_row = doc_rows.get(cand.doc_id)
            p_content = str(p_row["content"]) if p_row is not None else cand.text
            cid_label = f"P{idx}"
            cit = PlatformCitation(
                citation_id=cid_label,
                child_id=cand.child_id,
                parent_id=cand.parent_id,
                doc_id=cand.doc_id,
                doc_title=str(d_row["title"]) if d_row else cand.doc_id,
                category=str(d_row["category"]) if d_row else cand.video_id,
                source_type=cand.source_type,
                status=str(d_row["status"]) if d_row else cand.status,
                location_label=cand.location_label,
                client_platform=str(d_row["client_platform"]) if d_row else "all",
                min_client_version=str(d_row["min_client_version"]) if d_row else "",
                max_client_version=str(d_row["max_client_version"]) if d_row else "",
                user_role=str(d_row["user_role"]) if d_row else "all",
                effective_from=str(d_row["effective_from"]) if d_row else "",
                effective_to=str(d_row["effective_to"]) if d_row else "",
                entry_path=str(d_row["entry_path"]) if d_row else "",
                deep_link=str(d_row["deep_link"]) if d_row else "",
                rule_ref=str(d_row["rule_ref"]) if d_row else "",
                quote=cand.text,
                parent_content=p_content,
                authority_weight=cand.authority_weight,
                dense_rank=cand.dense_rank,
                bm25_rank=cand.bm25_rank,
                rrf_score=cand.rrf_score,
                rerank_score=rr_score,
                final_score=final_score,
                governance_notes=notes,
            )
            citations.append(cit)
            entry_line = f" | 入口: {cit.entry_path}" if cit.entry_path else ""
            ver_line = ""
            if cit.min_client_version or cit.max_client_version:
                ver_line = (
                    f" | 版本: {cit.min_client_version or '0'}~{cit.max_client_version or 'latest'}"
                )
            block = (
                f"[{cid_label}] {cit.doc_title} ({cit.doc_id}) | 类目: {cit.category} | "
                f"来源: {cit.source_type} | 客户端: {cit.client_platform}{ver_line}{entry_line}\n"
                f"生效期: {cit.effective_from}~{cit.effective_to or '长期'}\n"
                f"原文:\n{p_content}"
            )
            if used + len(block) <= max_context_chars or not blocks:
                blocks.append(block)
                used += len(block) + 2

        return tuple(citations), "\n\n---\n\n".join(blocks)

    def retrieve(
        self,
        query: str,
        *,
        extra_queries: Sequence[str] = (),
        chunk_filter: PlatformChunkFilter | None = None,
        config: RetrievalConfig | None = None,
        creator_id: str | None = None,
        allow_retry: bool = True,
    ) -> PlatformRetrievalResult:
        return self._retrieve(
            query,
            extra_queries=extra_queries,
            chunk_filter=chunk_filter,
            config=config,
            creator_id=creator_id,
            allow_retry=allow_retry,
        )

    def _retrieve(
        self,
        query: str,
        *,
        extra_queries: Sequence[str] = (),
        chunk_filter: PlatformChunkFilter | None = None,
        config: RetrievalConfig | None = None,
        creator_id: str | None = None,
        allow_retry: bool,
    ) -> PlatformRetrievalResult:
        cfg = config or self.default_config
        eff_filter = chunk_filter or PlatformChunkFilter()
        queries = tuple(
            dict.fromkeys(q.strip() for q in (query, *extra_queries) if q and q.strip())
        )
        orig_query = query.strip()
        timings: dict[str, float] = {}
        t_total = time.perf_counter()

        dense_active = (
            cfg.enable_dense and self.vector_store is not None and self.embedder is not None
        )
        sparse_active = cfg.enable_sparse
        rerank_active = cfg.enable_rerank and self.reranker is not None
        cache_active = (
            self.semantic_cache is not None
            and cfg.use_cache
            and not extra_queries
            and bool(orig_query)
        )

        scope_key = ""
        kb_version = 0
        if cache_active:
            assert self.semantic_cache is not None
            # Strict account + client/version/role/date scope isolation
            scope_key = (
                f"acct={creator_id or '__anon__'}|allow_retry={allow_retry}|"
                f"cat={eff_filter.category or '__all__'}|"
                f"{eff_filter.to_milvus_expr()}|{cfg!r}|{self.adaptive_rerank}|{self.verify_evidence}"
            )
            with self._db_lock:
                kb_version = _read_pkb_version(self.conn, eff_filter.category)

            t_c1 = time.perf_counter()
            exact = self.semantic_cache.lookup_exact(scope_key, kb_version, orig_query)
            timings["cache_lookup"] = round((time.perf_counter() - t_c1) * 1000, 2)
            if exact.hit and exact.value is not None:
                timings["total"] = round((time.perf_counter() - t_total) * 1000, 2)
                return self._clone_cached(
                    exact.value,
                    query=orig_query,
                    tier="exact",
                    similarity=1.0,
                    timings=timings,
                )

        dense_lists: list[tuple[str, Sequence[DenseHit]]] = []
        sparse_lists: list[tuple[str, Sequence[SparseHit]]] = []
        primary_q_vec: list[float] | None = None

        if dense_active and queries:
            assert self.embedder is not None
            assert self.vector_store is not None
            t_emb = time.perf_counter()
            q_vecs = self.embedder.embed_queries(queries)
            emb_ms = (time.perf_counter() - t_emb) * 1000.0
            primary_q_vec = q_vecs[0]

            if cache_active:
                assert self.semantic_cache is not None
                t_c2 = time.perf_counter()
                sem = self.semantic_cache.lookup_semantic(scope_key, kb_version, primary_q_vec)
                timings["cache_lookup"] = round(
                    timings.get("cache_lookup", 0.0) + (time.perf_counter() - t_c2) * 1000, 2
                )
                if (
                    sem.hit
                    and sem.value is not None
                    and (
                        not self.verify_evidence
                        or (
                            sem.value.has_sufficient_evidence
                            and not evidence_gaps(orig_query, sem.value.citations)
                        )
                    )
                ):
                    timings["embed_query"] = round(emb_ms, 2)
                    timings["total"] = round((time.perf_counter() - t_total) * 1000, 2)
                    return self._clone_cached(
                        sem.value,
                        query=orig_query,
                        tier="semantic",
                        similarity=sem.similarity,
                        timings=timings,
                    )

            t_vec = time.perf_counter()
            for q_text, q_vec in zip(queries, q_vecs, strict=True):
                raw_hits = self.vector_store.search(
                    q_vec,
                    top_k=cfg.dense_top_k,
                    chunk_filter=eff_filter,
                    consistency_level=cfg.milvus_consistency_level,
                )
                adapted = [
                    DenseHit(
                        child_id=h.child_id,
                        parent_id=h.parent_id,
                        doc_id=h.doc_id,
                        video_id=h.category,
                        source_type=h.source_type,
                        status=h.status,
                        location_label=h.location_label,
                        time_start_sec=0.0,
                        time_end_sec=0.0,
                        authority_weight=h.authority_weight,
                        text=h.text,
                        score=h.score,
                        rank=h.rank,
                    )
                    for h in raw_hits
                ]
                dense_lists.append((q_text, adapted))
            vec_ms = (time.perf_counter() - t_vec) * 1000.0
            timings["embed_query"] = round(emb_ms, 2)
            timings["milvus_search"] = round(vec_ms, 2)
            timings["dense_recall"] = round(emb_ms + vec_ms, 2)
        else:
            if cache_active:
                assert self.semantic_cache is not None
                self.semantic_cache.record_miss()
            timings["dense_recall"] = 0.0

        if sparse_active and queries:
            t_s = time.perf_counter()
            for q_text in queries:
                sparse_lists.append(
                    (
                        q_text,
                        self.bm25_store.search(
                            q_text,
                            top_k=cfg.sparse_top_k,
                            chunk_filter=eff_filter,
                        ),
                    )
                )
            timings["sparse_recall"] = round((time.perf_counter() - t_s) * 1000, 2)
        else:
            timings["sparse_recall"] = 0.0

        dense_count = len({h.child_id for _, lst in dense_lists for h in lst})
        sparse_count = len({h.child_id for _, lst in sparse_lists for h in lst})

        t_rrf = time.perf_counter()
        fused = rrf_fuse(
            dense_lists,
            sparse_lists,
            k=cfg.rrf_k,
            dense_weight=cfg.dense_weight,
            sparse_weight=cfg.sparse_weight,
            top_k=cfg.rrf_top_k,
        )
        timings["rrf_fusion"] = round((time.perf_counter() - t_rrf) * 1000, 2)

        scored_pairs: list[tuple[FusedCandidate, float | None]] = []
        initial = min(8, len(fused)) if self.adaptive_rerank and rerank_active else len(fused)
        expanded = False
        pair_count = 0
        retried = False
        retry_pairs = 0
        retry_helped = False
        timings.update(rerank=0.0, governance=0.0, context_build=0.0)

        def score(batch: Sequence[FusedCandidate], text: str) -> None:
            nonlocal pair_count
            if not batch:
                return
            assert self.reranker is not None
            start = time.perf_counter()
            items = [RerankItem(item_id=c.child_id, text=c.text) for c in batch]
            results = self.reranker.rerank(text, items, top_k=cfg.rerank_top_k)
            by_id = {c.child_id: c for c in batch}
            pair_count += len(batch)
            scored_pairs.extend((by_id[r.item_id], r.score) for r in results if r.item_id in by_id)
            scored_pairs.sort(key=lambda p: -(p[1] or 0.0))
            del scored_pairs[cfg.rerank_top_k :]
            timings["rerank"] += round((time.perf_counter() - start) * 1000, 2)

        if rerank_active:
            score(fused[:initial], orig_query)
        else:
            scored_pairs = [(c, None) for c in fused[: cfg.rerank_top_k]]

        while True:
            start = time.perf_counter()
            kept, sup_filtered, dropped_low = self._apply_platform_governance(
                scored_pairs,
                enable_governance=cfg.enable_governance,
                min_rerank_score=cfg.min_rerank_score,
                authority_boost_alpha=cfg.authority_boost_alpha,
                filter_inactive=(eff_filter.effective_status() == "current"),
            )
            timings["governance"] += round((time.perf_counter() - start) * 1000, 2)
            start = time.perf_counter()
            citations, context_text = self._hydrate_citations(
                kept,
                top_k=cfg.final_top_k,
                max_context_chars=cfg.max_context_chars,
            )
            timings["context_build"] += round((time.perf_counter() - start) * 1000, 2)
            top_score = citations[0].final_score if citations else 0.0
            confident = bool(citations) and (
                not rerank_active
                or (citations[0].rerank_score or 0.0) >= cfg.sufficient_score_threshold
            )
            gaps = evidence_gaps(orig_query, citations) if self.verify_evidence else []
            has_sufficient = confident and not gaps
            if has_sufficient or expanded or initial >= len(fused):
                break
            # Raw cross-encoder scores are comparable across batches of the same query.
            # Never score the initial eight twice on widening.
            expanded = True
            score(fused[initial:], orig_query)

        first_gaps = [g.field for g in gaps]
        if allow_retry and gaps and rerank_active and cfg.final_top_k > 0:
            # A single focused lookup uses exactly the original visibility scope, no cache,
            # and at most eight additional pairs. Only accept a supported missing field.
            focus = gaps[0].focus()
            retried = True
            follow = self._retrieve(
                focus,
                chunk_filter=eff_filter,
                creator_id=creator_id,
                config=replace(cfg, use_cache=False, rrf_top_k=min(8, cfg.rrf_top_k)),
                allow_retry=False,
            )
            timings["focused_retrieval"] = follow.trace.timings_ms["total"]
            retry_pairs = follow.evidence["pairs"]
            queries = (*queries, focus)
            if follow.has_sufficient_evidence:
                # Different queries are not score-comparable. Reserve one slot after rank 1.
                for cit in follow.citations:
                    if (cit.rerank_score or 0.0) < cfg.sufficient_score_threshold:
                        continue
                    if evidence_gaps(gaps[0].question, [cit]):
                        continue
                    idx = 1 if confident and cfg.final_top_k > 1 else 0
                    combined = [it for it in kept if it[0].parent_id != cit.parent_id]
                    candidate = FusedCandidate(
                        child_id=cit.child_id,
                        parent_id=cit.parent_id,
                        doc_id=cit.doc_id,
                        video_id=cit.category,
                        source_type=cit.source_type,
                        status=cit.status,
                        location_label=cit.location_label,
                        text=cit.quote,
                        time_start_sec=None,
                        time_end_sec=None,
                        authority_weight=cit.authority_weight,
                        dense_rank=cit.dense_rank,
                        bm25_rank=cit.bm25_rank,
                        rrf_score=cit.rrf_score,
                    )
                    combined.insert(
                        idx,
                        (
                            candidate,
                            cit.rerank_score,
                            cit.final_score,
                            (*cit.governance_notes, "focused"),
                        ),
                    )
                    refs, ctx = self._hydrate_citations(
                        combined, top_k=cfg.final_top_k, max_context_chars=cfg.max_context_chars
                    )
                    remaining = evidence_gaps(orig_query, refs)
                    if len(remaining) < len(gaps):
                        kept, citations, context_text, gaps = combined, refs, ctx, remaining
                        top_score = citations[0].final_score
                        has_sufficient = not gaps
                        retry_helped = True
                        break
        timings["total"] = round((time.perf_counter() - t_total) * 1000, 2)

        candidate_debug = [
            {
                "child_id": cand.child_id,
                "doc_id": cand.doc_id,
                "category": cand.video_id,
                "source_type": cand.source_type,
                "dense_rank": cand.dense_rank,
                "bm25_rank": cand.bm25_rank,
                "rrf_score": round(cand.rrf_score, 6),
                "rerank_score": round(rr, 4) if rr is not None else None,
                "final_score": round(final_s, 4),
                "notes": list(notes),
            }
            for cand, rr, final_s, notes in kept[: cfg.rerank_top_k]
        ]
        trace = RetrievalTrace(
            original_query=orig_query,
            executed_queries=queries,
            filter_expr=eff_filter.to_milvus_expr(),
            dense_enabled=dense_active,
            sparse_enabled=sparse_active,
            rerank_enabled=rerank_active,
            governance_enabled=cfg.enable_governance,
            dense_candidates=dense_count,
            sparse_candidates=sparse_count,
            fused_candidates=len(fused),
            reranked_candidates=pair_count + retry_pairs,
            returned_citations=len(citations),
            dropped_low_confidence=dropped_low,
            superseded_filtered=sup_filtered,
            timings_ms=timings,
            candidate_debug=candidate_debug,
        )
        result = PlatformRetrievalResult(
            query=orig_query,
            citations=citations,
            context_text=context_text,
            has_sufficient_evidence=has_sufficient,
            top_score=top_score,
            trace=trace,
            evidence={
                "initial": initial if rerank_active else 0,
                "pairs": pair_count + retry_pairs,
                "expanded": expanded,
                "retried": retried,
                "retry_pairs": retry_pairs,
                "retry_helped": retry_helped,
                "first_gaps": first_gaps,
                "missing": [g.field for g in gaps],
            },
            cache_metadata={"hit": False, "creator_scope": creator_id or "__anon__"},
        )
        if cache_active:
            assert self.semantic_cache is not None
            self.semantic_cache.put(
                scope_key,
                kb_version,
                orig_query,
                result,
                query_vector=primary_q_vec,
            )
        return result
