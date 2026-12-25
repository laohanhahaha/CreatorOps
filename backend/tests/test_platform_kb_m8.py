"""Comprehensive M8 tests for CreatorOps platform help & versioned policy KB + Hybrid RAG."""

from __future__ import annotations

import math
import zlib
from collections.abc import Sequence
from pathlib import Path

from fastapi.testclient import TestClient

from creator_ops.api.main import create_app
from creator_ops.config import Settings
from creator_ops.db import PLATFORM_KB_TABLES, init_db
from creator_ops.platform_kb import (
    PLATFORM_KB_CORPUS,
    PlatformChunkFilter,
    PlatformChunkRecord,
    PlatformDenseHit,
    PlatformDocInput,
    PlatformKBIndexer,
    PlatformRAGPipeline,
    date_to_int,
    expand_role_scopes,
    seed_platform_kb,
    version_to_code,
)
from creator_ops.rag.models.base import RerankItem, RerankResult
from creator_ops.rag.pipeline import RetrievalConfig
from creator_ops.serving.semantic_cache import VersionedSemanticCache


class _FakeEmbedder:
    """Deterministic keyword-hashed embedder for fast offline dense retrieval tests."""

    def __init__(self, dim: int = 16) -> None:
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def _encode(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        for tok in text.lower().split():
            # Keep this test double independent of the process's PYTHONHASHSEED.
            vec[zlib.crc32(tok.encode("utf-8")) % self._dim] += 1.0
        for ch in text:
            if "\u4e00" <= ch <= "\u9fff":
                vec[ord(ch) % self._dim] += 0.35
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_queries(
        self,
        queries: Sequence[str],
        *,
        instruction: str | None = None,
    ) -> list[list[float]]:
        del instruction
        return [self._encode(t) for t in queries]


class _FakeReranker:
    """Token-overlap reranker preserving semantic relevance checks."""

    def rerank(
        self,
        query: str,
        items: Sequence[RerankItem],
        *,
        top_k: int | None = None,
        instruction: str | None = None,
    ) -> list[RerankResult]:
        del instruction
        q_chars = {c for c in query if "\u4e00" <= c <= "\u9fff" or c.isalnum()}
        scored: list[RerankResult] = []
        for idx, it in enumerate(items):
            t_chars = {c for c in it.text if "\u4e00" <= c <= "\u9fff" or c.isalnum()}
            overlap = len(q_chars & t_chars) / max(1, len(q_chars))
            scored.append(
                RerankResult(item_id=it.item_id, index=idx, score=round(min(0.99, overlap), 4))
            )
        scored.sort(key=lambda r: (-r.score, r.item_id))
        return scored[:top_k] if top_k is not None else scored


class _InMemoryPlatformVectorStore:
    """Exact metadata-filtering in-memory stand-in for PlatformMilvusStore."""

    def __init__(self) -> None:
        self.rows: dict[str, PlatformChunkRecord] = {}

    def upsert(self, records: Sequence[PlatformChunkRecord]) -> int:
        for r in records:
            self.rows[r.child_id] = r
        return len(records)

    def delete_by_doc_id(self, doc_id: str) -> None:
        self.rows = {k: v for k, v in self.rows.items() if v.doc_id != doc_id}

    def update_doc_status(self, doc_id: str, status: str) -> int:
        updated = 0
        for cid, rec in list(self.rows.items()):
            if rec.doc_id == doc_id:
                self.rows[cid] = PlatformChunkRecord(
                    child_id=rec.child_id,
                    parent_id=rec.parent_id,
                    doc_id=rec.doc_id,
                    category=rec.category,
                    source_type=rec.source_type,
                    status=status,
                    client_platform=rec.client_platform,
                    min_version_code=rec.min_version_code,
                    max_version_code=rec.max_version_code,
                    user_role=rec.user_role,
                    effective_from_int=rec.effective_from_int,
                    effective_to_int=rec.effective_to_int,
                    location_label=rec.location_label,
                    authority_weight=rec.authority_weight,
                    text=rec.text,
                    embedding=rec.embedding,
                )
                updated += 1
        return updated

    def _matches(self, rec: PlatformChunkRecord, filt: PlatformChunkFilter | None) -> bool:
        if filt is None:
            return True
        eff_status = filt.effective_status()
        if eff_status and rec.status != eff_status:
            return False
        if filt.category and rec.category != filt.category:
            return False
        if filt.categories and rec.category not in filt.categories:
            return False
        if filt.source_types and rec.source_type not in filt.source_types:
            return False
        if filt.client_platform and filt.client_platform != "all" and rec.client_platform not in ("all", filt.client_platform):
            return False
        if filt.client_version:
            vc = version_to_code(filt.client_version, default=-1)
            if vc >= 0 and not (rec.min_version_code <= vc <= rec.max_version_code):
                return False
        if filt.user_role and rec.user_role not in expand_role_scopes(filt.user_role):
            return False
        if filt.effective_on:
            di = date_to_int(filt.effective_on, default=-1)
            if di > 0 and not (rec.effective_from_int <= di <= rec.effective_to_int):
                return False
        return True

    def search(
        self,
        query_vector: Sequence[float],
        *,
        top_k: int = 50,
        chunk_filter: PlatformChunkFilter | None = None,
        consistency_level: str | None = None,
    ) -> list[PlatformDenseHit]:
        del consistency_level
        scored: list[tuple[float, PlatformChunkRecord]] = []
        for rec in self.rows.values():
            if not self._matches(rec, chunk_filter):
                continue
            sim = sum(a * b for a, b in zip(query_vector, rec.embedding, strict=True))
            scored.append((sim, rec))
        scored.sort(key=lambda pair: (-pair[0], pair[1].child_id))
        return [
            PlatformDenseHit(
                child_id=r.child_id,
                parent_id=r.parent_id,
                doc_id=r.doc_id,
                category=r.category,
                source_type=r.source_type,
                status=r.status,
                client_platform=r.client_platform,
                min_version_code=r.min_version_code,
                max_version_code=r.max_version_code,
                user_role=r.user_role,
                effective_from_int=r.effective_from_int,
                effective_to_int=r.effective_to_int,
                location_label=r.location_label,
                authority_weight=r.authority_weight,
                text=r.text,
                score=float(sim),
                rank=idx,
            )
            for idx, (sim, r) in enumerate(scored[:top_k], start=1)
        ]


def test_metadata_encoding_and_filter_expr() -> None:
    assert version_to_code("4.10.2") == 4_010_002
    assert version_to_code("4.12.0") > version_to_code("4.10.99")
    assert date_to_int("2026-07-01", default=0) == 20260701
    assert expand_role_scopes("creator") == ("all", "creator")
    assert "incentive_enabled" in expand_role_scopes("partner")

    filt = PlatformChunkFilter(
        category="follower_comment",
        client_platform="android",
        client_version="4.10.2",
        user_role="creator",
        effective_on="2026-12-18",
    )
    expr = filt.to_milvus_expr()
    assert 'status == "current"' in expr
    assert 'category == "follower_comment"' in expr
    assert 'client_platform in ["all", "android"]' in expr
    assert "min_version_code <= 4010002 and max_version_code >= 4010002" in expr
    assert 'user_role in ["all", "creator"]' in expr
    assert "effective_from_int <= 20261218 and effective_to_int >= 20261218" in expr


def test_platform_kb_seed_incremental_and_metadata_filtering(tmp_path: Path) -> None:
    conn = init_db(tmp_path / "pkb.sqlite")
    store = _InMemoryPlatformVectorStore()
    emb = _FakeEmbedder()
    rr = _FakeReranker()
    cache: VersionedSemanticCache = VersionedSemanticCache(similarity_threshold=0.95)
    try:
        tables = {
            r["name"]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        assert set(PLATFORM_KB_TABLES).issubset(tables)

        s1 = seed_platform_kb(conn, vector_store=store, embedder=emb, reset=True)
        assert s1.total_docs == len(PLATFORM_KB_CORPUS)
        assert s1.indexed_docs == len(PLATFORM_KB_CORPUS)
        assert s1.total_children >= s1.total_docs
        # Legacy KB untouched
        assert conn.execute("SELECT COUNT(*) FROM knowledge_documents").fetchone()[0] == 0

        # Second seed skips unchanged docs incrementally
        s2 = seed_platform_kb(conn, vector_store=store, embedder=emb, reset=False)
        assert s2.indexed_docs == 0
        assert s2.skipped_docs == len(PLATFORM_KB_CORPUS)

        pipeline = PlatformRAGPipeline(
            conn,
            vector_store=store,
            embedder=emb,
            reranker=rr,
            semantic_cache=cache,
        )

        # 1. Client + version filtering for "移除粉丝"
        res_android_old = pipeline.retrieve(
            "怎么移除已经关注我的粉丝",
            chunk_filter=PlatformChunkFilter(
                category="follower_comment",
                client_platform="android",
                client_version="4.10.2",
                user_role="creator",
                effective_on="2026-12-18",
            ),
            creator_id="cr_0007",
        )
        assert res_android_old.citations
        assert res_android_old.citations[0].doc_id == "guide_remove_follower_android_legacy"
        assert "我的 > 粉丝" in res_android_old.citations[0].entry_path

        res_android_new = pipeline.retrieve(
            "怎么移除已经关注我的粉丝",
            chunk_filter=PlatformChunkFilter(
                category="follower_comment",
                client_platform="android",
                client_version="4.12.0",
                user_role="creator",
                effective_on="2026-12-18",
            ),
            creator_id="cr_0006",
        )
        assert res_android_new.citations
        assert res_android_new.citations[0].doc_id == "guide_remove_follower_android_v412"
        assert "创作中心 > 互动管理" in res_android_new.citations[0].entry_path

        # 2. Point-in-time effective date filtering: v2 current vs v1 historical
        res_now = pipeline.retrieve(
            "开通创作激励需要哪些条件",
            chunk_filter=PlatformChunkFilter(
                category="monetization",
                user_role="creator",
                effective_on="2026-12-18",
            ),
            creator_id="cr_0001",
        )
        now_docs = {c.doc_id for c in res_now.citations}
        assert "policy_incentive_v2" in now_docs
        assert "policy_incentive_v1" not in now_docs
        v2_cit = next(c for c in res_now.citations if c.doc_id == "policy_incentive_v2")
        assert v2_cit.rule_ref == "creator_incentive_v2"

        res_hist = pipeline.retrieve(
            "开通创作激励需要哪些条件",
            chunk_filter=PlatformChunkFilter(
                category="monetization",
                user_role="creator",
                effective_on="2026-03-15",
                include_superseded_for_history=True,
            ),
            creator_id="cr_0001",
        )
        hist_docs = {c.doc_id for c in res_hist.citations}
        assert "policy_incentive_v1" in hist_docs
        assert "policy_incentive_v2" not in hist_docs

        # 3. Role scope isolation: non-incentive creator cannot see incentive_enabled-only tax doc
        res_creator = pipeline.retrieve(
            "收益结算周期和最低提现额度税务代扣",
            chunk_filter=PlatformChunkFilter(
                category="monetization",
                user_role="creator",
            ),
            creator_id="cr_0001",
        )
        assert "policy_withdrawal_tax" not in {c.doc_id for c in res_creator.citations}

        res_inc = pipeline.retrieve(
            "收益结算周期和最低提现额度税务代扣",
            chunk_filter=PlatformChunkFilter(
                category="monetization",
                user_role="incentive_enabled",
            ),
            creator_id="cr_0002",
        )
        assert "policy_withdrawal_tax" in {c.doc_id for c in res_inc.citations}

        # 4. Account-isolated semantic cache hit & invalidation on doc update
        exact_hit = pipeline.retrieve(
            "开通创作激励需要哪些条件",
            chunk_filter=PlatformChunkFilter(
                category="monetization",
                user_role="creator",
                effective_on="2026-12-18",
            ),
            creator_id="cr_0001",
        )
        assert exact_hit.cache_metadata.get("hit") is True
        assert exact_hit.cache_metadata.get("tier") == "exact"

        # Different creator_id MUST miss (account isolation)
        other_acct = pipeline.retrieve(
            "开通创作激励需要哪些条件",
            chunk_filter=PlatformChunkFilter(
                category="monetization",
                user_role="creator",
                effective_on="2026-12-18",
            ),
            creator_id="cr_0099",
        )
        assert other_acct.cache_metadata.get("hit") is False

        # Updating a monetization doc invalidates cached entries via kb_version bump
        indexer = PlatformKBIndexer(conn, vector_store=store, embedder=emb)
        indexer.index_document(
            PlatformDocInput(
                doc_id="policy_amendment_test_bump",
                category="monetization",
                source_type="policy_amendment",
                title="临时测试公告",
                content="仅用于验证缓存失效机制的补充说明。",
            )
        )
        after_bump = pipeline.retrieve(
            "开通创作激励需要哪些条件",
            chunk_filter=PlatformChunkFilter(
                category="monetization",
                user_role="creator",
                effective_on="2026-12-18",
            ),
            creator_id="cr_0001",
            config=RetrievalConfig(min_rerank_score=0.05),
        )
        assert after_bump.cache_metadata.get("hit") is False
        assert cache.stats()["version_invalidations"] >= 1
    finally:
        conn.close()


def test_platform_kb_api_endpoints(tmp_path: Path) -> None:
    settings = Settings(
        sqlite_path=tmp_path / "api_m8.sqlite",
        milvus_uri="http://127.0.0.1:19599",
    )
    app = create_app(
        settings,
        platform_vector_store=_InMemoryPlatformVectorStore(),
        embedder=_FakeEmbedder(),
        reranker=_FakeReranker(),
        enable_dynamic_batching=False,
    )
    with TestClient(app) as client:
        seed_r = client.post("/api/platform/kb/seed", json={"reset": True, "use_vectors": True})
        assert seed_r.status_code == 200
        assert seed_r.json()["total_docs"] == len(PLATFORM_KB_CORPUS)

        docs = client.get("/api/platform/kb/documents?category=follower_comment")
        assert docs.status_code == 200
        assert len(docs.json()) == 6

        sr = client.post(
            "/api/platform/kb/search",
            json={
                "query": "怎么设置定时发布",
                "client_platform": "web",
                "client_version": "4.12.0",
                "user_role": "verified_creator",
                "effective_on": "2026-12-18",
                "creator_id": "cr_0001",
            },
        )
        assert sr.status_code == 200
        cits = sr.json()["citations"]
        assert cits and cits[0]["doc_id"] == "guide_scheduled_publish_web"
        assert cits[0]["rule_ref"] == "scheduled_publish_v1"

        add_r = client.post(
            "/api/platform/kb/documents",
            json={
                "doc_id": "faq_custom_api_test",
                "category": "studio_guide",
                "source_type": "platform_faq",
                "title": "API 新增测试FAQ",
                "content": "这是一条用于接口验证的自定义文档。",
            },
        )
        assert add_r.status_code == 200
        assert add_r.json()["indexed"] is True

        del_r = client.delete("/api/platform/kb/documents/faq_custom_api_test")
        assert del_r.status_code == 200
        assert del_r.json()["ok"] is True

        metrics = client.get("/api/serving/metrics")
        assert metrics.status_code == 200
        assert "platform_kb_cache" in metrics.json()
