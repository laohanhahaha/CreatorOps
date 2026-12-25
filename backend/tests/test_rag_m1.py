"""Comprehensive M1 RAG engine tests (offline deterministic + FastAPI integration)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

from fastapi.testclient import TestClient

from creator_ops.api.main import create_app
from creator_ops.config import Settings
from creator_ops.db.schema import init_db
from creator_ops.rag.fusion import rrf_fuse
from creator_ops.rag.ingestion import (
    KnowledgeIndexer,
    chunk_document,
    format_timestamp,
    parse_subtitles,
)
from creator_ops.rag.models import RerankItem, RerankResult
from creator_ops.rag.pipeline import RAGPipeline, RetrievalConfig
from creator_ops.rag.storage import ChunkFilter, DenseHit, MilvusChunkRecord
from creator_ops.rag.types import DocumentInput, VideoMeta


class FakeEmbedder:
    """Deterministic character/bigram hash embedder for fast offline testing."""

    def __init__(self, dim: int = 32) -> None:
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def _vec(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        cleaned = text.casefold()
        for i in range(max(1, len(cleaned) - 1)):
            gram = cleaned[i : i + 2]
            bucket = sum(ord(ch) * (j + 1) for j, ch in enumerate(gram)) % self._dim
            vec[bucket] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_queries(
        self, queries: Sequence[str], *, instruction: str | None = None
    ) -> list[list[float]]:
        del instruction
        return [self._vec(q) for q in queries]


class FakeReranker:
    """Deterministic keyword-overlap reranker mimicking cross-encoder scoring."""

    def __init__(self, overrides: dict[str, float] | None = None) -> None:
        self.overrides = overrides or {}

    def rerank(
        self,
        query: str,
        items: Sequence[RerankItem],
        *,
        top_k: int | None = None,
        instruction: str | None = None,
    ) -> list[RerankResult]:
        del instruction
        q_grams = {query[i : i + 2].casefold() for i in range(max(1, len(query) - 1))}
        scored: list[RerankResult] = []
        for idx, item in enumerate(items):
            if item.item_id in self.overrides:
                score = self.overrides[item.item_id]
            else:
                low = item.text.casefold()
                hits = sum(1 for g in q_grams if g in low)
                score = min(0.99, hits / max(1, len(q_grams)))
            scored.append(RerankResult(item_id=item.item_id, index=idx, score=score))
        scored.sort(key=lambda r: (-r.score, r.index))
        return scored[:top_k] if top_k is not None else scored


class InMemoryVectorStore:
    """In-memory VectorStore mirroring MilvusChunkStore filtering and status updates."""

    def __init__(self) -> None:
        self._records: dict[str, MilvusChunkRecord] = {}

    def upsert(self, records: Sequence[MilvusChunkRecord]) -> int:
        for rec in records:
            self._records[rec.child_id] = rec
        return len(records)

    def delete_by_doc_id(self, doc_id: str) -> None:
        self._records = {k: v for k, v in self._records.items() if v.doc_id != doc_id}

    def update_doc_status(self, doc_id: str, status: str) -> int:
        count = 0
        for cid, rec in list(self._records.items()):
            if rec.doc_id == doc_id:
                self._records[cid] = MilvusChunkRecord(
                    child_id=rec.child_id,
                    parent_id=rec.parent_id,
                    doc_id=rec.doc_id,
                    video_id=rec.video_id,
                    source_type=rec.source_type,
                    status=status,
                    software_version=rec.software_version,
                    location_label=rec.location_label,
                    time_start_sec=rec.time_start_sec,
                    time_end_sec=rec.time_end_sec,
                    authority_weight=rec.authority_weight,
                    text=rec.text,
                    embedding=rec.embedding,
                )
                count += 1
        return count

    def search(
        self,
        query_vector: Sequence[float],
        *,
        top_k: int = 50,
        chunk_filter: ChunkFilter | None = None,
        consistency_level: str | None = None,
    ) -> list[DenseHit]:
        del consistency_level
        scored: list[tuple[float, MilvusChunkRecord]] = []
        for rec in self._records.values():
            if chunk_filter is not None:
                if chunk_filter.status and rec.status != chunk_filter.status:
                    continue
                if chunk_filter.video_id and rec.video_id != chunk_filter.video_id:
                    continue
                if chunk_filter.source_types and rec.source_type not in chunk_filter.source_types:
                    continue
                if (
                    chunk_filter.software_version
                    and rec.software_version != chunk_filter.software_version
                ):
                    continue
            sim = sum(a * b for a, b in zip(query_vector, rec.embedding, strict=True))
            scored.append((sim, rec))

        scored.sort(key=lambda pair: (-pair[0], pair[1].child_id))
        return [
            DenseHit(
                child_id=rec.child_id,
                parent_id=rec.parent_id,
                doc_id=rec.doc_id,
                video_id=rec.video_id,
                source_type=rec.source_type,
                status=rec.status,
                location_label=rec.location_label,
                time_start_sec=rec.time_start_sec,
                time_end_sec=rec.time_end_sec,
                authority_weight=rec.authority_weight,
                text=rec.text,
                score=sim,
                rank=idx,
                extra={"software_version": rec.software_version},
            )
            for idx, (sim, rec) in enumerate(scored[:top_k], start=1)
        ]


SAMPLE_SRT = """1
00:01:10,000 --> 00:01:22,500
大家好，这期我们用 vLLM 0.8 在本地部署 Qwen2.5-7B 模型。

2
00:08:14,000 --> 00:08:30,000
如果 RTX 4060 8GB 遇到 CUDA_ERROR_OUT_OF_MEMORY 爆显存，记得加 --gpu-memory-utilization 0.85 并改用 AWQ 4bit 量化。

3
00:08:31,000 --> 00:08:48,000
同时把 --max-model-len 限制到 4096，实测显存占用能压到 6.4 GB 以内。
"""


def test_srt_parsing_and_parent_child_timestamps() -> None:
    segments = parse_subtitles(SAMPLE_SRT)
    assert len(segments) == 3
    assert format_timestamp(segments[1].start_sec) == "08:14"

    doc = DocumentInput(
        doc_id="ep01_sub",
        video_id="ep01",
        source_type="subtitle",
        title="本地部署大模型避坑",
        content=SAMPLE_SRT,
        software_version="vLLM 0.8",
    )
    parents, children = chunk_document(doc)
    assert len(parents) >= 1
    assert len(children) >= 2
    oom_child = next(c for c in children if "CUDA_ERROR_OUT_OF_MEMORY" in c.text)
    assert oom_child.location_label == "08:14"
    assert oom_child.time_start_sec == 494.0
    assert any(p.parent_id == oom_child.parent_id for p in parents)


def test_cross_episode_isolation_and_superseding(tmp_path: Path) -> None:
    conn = init_db(tmp_path / "rag.sqlite")
    vec_store = InMemoryVectorStore()
    embedder = FakeEmbedder()
    indexer = KnowledgeIndexer(conn, vector_store=vec_store, embedder=embedder)

    indexer.upsert_video(VideoMeta(video_id="ep01", title="第一期：vLLM 本地部署", software_version="vLLM 0.8"))
    indexer.upsert_video(VideoMeta(video_id="ep02", title="第二期：Ollama 极速入门", software_version="Ollama 0.6"))

    # Index ep01 subtitle + old resource link + pinned errata superseding old link
    indexer.index_document(
        DocumentInput(doc_id="ep01_sub", video_id="ep01", source_type="subtitle", content=SAMPLE_SRT)
    )
    indexer.index_document(
        DocumentInput(
            doc_id="ep01_res_old",
            video_id="ep01",
            source_type="resource_link",
            content="配套部署脚本和配置文件在旧网盘链接 old.pan.example/ep01 下载。",
        )
    )
    res_errata = indexer.index_document(
        DocumentInput(
            doc_id="ep01_errata",
            video_id="ep01",
            source_type="pinned_errata",
            supersedes_doc_id="ep01_res_old",
            content="旧网盘链接已失效！最新配套部署脚本和配置文件已迁移至 GitHub Releases v2 置顶入口。",
        )
    )
    assert res_errata.superseded_doc_id == "ep01_res_old"

    # Second identical index call must skip unchanged
    repeat = indexer.index_document(
        DocumentInput(
            doc_id="ep01_errata",
            video_id="ep01",
            source_type="pinned_errata",
            supersedes_doc_id="ep01_res_old",
            content="旧网盘链接已失效！最新配套部署脚本和配置文件已迁移至 GitHub Releases v2 置顶入口。",
        )
    )
    assert repeat.skipped_unchanged is True

    # Index ep02 with a different script link
    indexer.index_document(
        DocumentInput(
            doc_id="ep02_res",
            video_id="ep02",
            source_type="resource_link",
            content="第二期 Ollama 配套部署脚本在视频简介置顶评论的 Gitee 仓库下载。",
        )
    )

    pipeline = RAGPipeline(
        conn,
        vector_store=vec_store,
        embedder=embedder,
        reranker=FakeReranker(),
    )

    # 1) Query ep01 for scripts: must return pinned_errata, NEVER old superseded link or ep02!
    r1 = pipeline.retrieve("配套部署脚本在哪下载？", chunk_filter=ChunkFilter(video_id="ep01", status="current"))
    assert r1.citations
    assert r1.citations[0].doc_id == "ep01_errata"
    assert all(c.doc_id != "ep01_res_old" for c in r1.citations)
    assert all(c.video_id == "ep01" for c in r1.citations)

    # 2) Query ep02 for scripts: strictly isolated to ep02
    r2 = pipeline.retrieve("配套部署脚本在哪下载？", chunk_filter=ChunkFilter(video_id="ep02", status="current"))
    assert r2.citations
    assert r2.citations[0].doc_id == "ep02_res"
    assert all(c.video_id == "ep02" for c in r2.citations)

    # 3) Exact error code recall in ep01 hits timestamp 08:14
    r3 = pipeline.retrieve("CUDA_ERROR_OUT_OF_MEMORY 怎么处理", chunk_filter=ChunkFilter(video_id="ep01", status="current"))
    assert r3.citations
    assert r3.citations[0].location_label == "08:14"
    assert r3.trace.sparse_candidates >= 1
    assert r3.trace.dense_candidates >= 1
    conn.close()


def test_authority_boost_never_promotes_irrelevant_errata(tmp_path: Path) -> None:
    conn = init_db(tmp_path / "gov.sqlite")
    vec_store = InMemoryVectorStore()
    embedder = FakeEmbedder()
    indexer = KnowledgeIndexer(conn, vector_store=vec_store, embedder=embedder)

    indexer.index_document(
        DocumentInput(
            doc_id="v1_sub",
            video_id="v1",
            source_type="subtitle",
            content="1\n00:05:40,000 --> 00:05:55,000\n导出码率设为 8 Mbps，编码器选 H.265。\n",
        )
    )
    indexer.index_document(
        DocumentInput(
            doc_id="v1_errata_other",
            video_id="v1",
            source_type="pinned_errata",
            content="更正：素材下载链接已换到评论区二楼。",
        )
    )

    # Force realistic cross-encoder scores: subtitle is relevant (0.91), unrelated errata is irrelevant (0.04)
    reranker = FakeReranker(
        overrides={
            "v1_sub::c0000": 0.91,
            "v1_errata_other::c0000": 0.04,
        }
    )
    pipeline = RAGPipeline(conn, vector_store=vec_store, embedder=embedder, reranker=reranker)
    res = pipeline.retrieve(
        "导出码率设多少？",
        chunk_filter=ChunkFilter(video_id="v1", status="current"),
        config=RetrievalConfig(min_rerank_score=0.25),
    )
    assert len(res.citations) == 1
    assert res.citations[0].doc_id == "v1_sub"
    assert res.trace.dropped_low_confidence >= 1
    conn.close()


def test_rrf_fuse_combines_dense_and_sparse_ranks() -> None:
    d_hits = [
        DenseHit("c1", "p1", "d1", "v1", "subtitle", "current", "01:00", 60, 70, 1.0, "text1", 0.9, rank=1),
        DenseHit("c2", "p2", "d2", "v1", "subtitle", "current", "02:00", 120, 130, 1.0, "text2", 0.8, rank=2),
    ]
    from creator_ops.rag.types import SparseHit

    s_hits = [
        SparseHit("c2", "p2", "d2", "v1", "subtitle", "current", "02:00", 120, 130, 1.0, "text2", 5.0, rank=1),
        SparseHit("c3", "p3", "d3", "v1", "subtitle", "current", "03:00", 180, 190, 1.0, "text3", 4.0, rank=2),
    ]
    fused = rrf_fuse([("q", d_hits)], [("q", s_hits)], k=60, top_k=5)
    # c2 appears in both dense (rank 2) and sparse (rank 1), so it must win RRF
    assert fused[0].child_id == "c2"
    assert fused[0].dense_rank == 2
    assert fused[0].bm25_rank == 1


def test_fastapi_rag_ingest_and_search_endpoints(tmp_path: Path) -> None:
    settings = Settings(sqlite_path=tmp_path / "api_rag.sqlite")
    app = create_app(
        settings,
        vector_store=InMemoryVectorStore(),
        embedder=FakeEmbedder(),
        reranker=FakeReranker(),
    )
    with TestClient(app) as client:
        r_vid = client.post(
            "/api/videos",
            json={"video_id": "ep01", "title": "本地部署 Qwen 教程", "software_version": "vLLM 0.8"},
        )
        assert r_vid.status_code == 200

        r_doc = client.post(
            "/api/documents",
            json={
                "doc_id": "ep01_sub",
                "video_id": "ep01",
                "source_type": "subtitle",
                "content": SAMPLE_SRT,
                "software_version": "vLLM 0.8",
            },
        )
        assert r_doc.status_code == 200
        assert r_doc.json()["indexed"] is True
        assert r_doc.json()["child_count"] >= 2

        r_search = client.post(
            "/api/rag/search",
            json={"query": "8G 显存 CUDA_ERROR_OUT_OF_MEMORY 怎么解决", "video_id": "ep01"},
        )
        assert r_search.status_code == 200
        data = r_search.json()
        assert data["citations"]
        assert data["citations"][0]["location_label"] == "08:14"
        assert data["trace"]["timings_ms"]["total"] >= 0
