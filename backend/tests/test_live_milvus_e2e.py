"""Live end-to-end integration test against Docker Milvus Standalone + RTX 5080 Qwen3 models.

Run with:
    $env:CREATOR_OPS_RUN_LIVE = "1"
    .venv/Scripts/python.exe -m pytest -c backend/pyproject.toml -s backend/tests/test_live_milvus_e2e.py
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from creator_ops.config import get_settings
from creator_ops.db.schema import init_db
from creator_ops.rag.ingestion import KnowledgeIndexer
from creator_ops.rag.models import Qwen3Embedder, Qwen3Reranker
from creator_ops.rag.pipeline import RAGPipeline
from creator_ops.rag.storage import ChunkFilter, MilvusChunkStore
from creator_ops.rag.types import DocumentInput, VideoMeta

EP01_SRT = """1
00:00:15,000 --> 00:00:32,000
欢迎来到本地大模型部署实战第一期，今天我们用 vLLM 0.8 在 Windows WSL2 下部署 Qwen2.5-7B-Instruct。

2
00:08:14,000 --> 00:08:33,000
如果你的 RTX 4060 8GB 显卡启动时遇到 CUDA_ERROR_OUT_OF_MEMORY，不要慌，把 --gpu-memory-utilization 调到 0.85 并使用 AWQ 4bit 量化权重。

3
00:08:34,000 --> 00:08:52,000
另外加上 --max-model-len 4096 和 --enforce-eager，实测峰值显存会稳定在 6.4 GB 左右，不会再爆显存。
"""

EP02_SRT = """1
00:00:20,000 --> 00:00:38,000
第二期我们来看 Ollama 0.6 极速部署方案，适合不想折腾 WSL2 的同学。

2
00:04:12,000 --> 00:04:30,000
Ollama 默认会加载 Q4_K_M 量化模型，执行 ollama run qwen2.5:7b 即可启动，默认端口是 11434。
"""


@pytest.mark.skipif(
    os.environ.get("CREATOR_OPS_RUN_LIVE") != "1",
    reason="Set CREATOR_OPS_RUN_LIVE=1 to run live Milvus + GPU Qwen3 integration test.",
)
def test_live_milvus_and_qwen3_e2e(tmp_path: Path) -> None:
    cfg = get_settings()
    collection = "creator_ops_e2e_smoke"
    store = MilvusChunkStore(
        uri=cfg.milvus_uri,
        collection_name=collection,
        dim=cfg.embedding_dim,
        token=cfg.milvus_token,
    )
    ok, detail = store.ping(timeout=2.0)
    assert ok, f"Milvus must be running for live test: {detail}"

    conn = init_db(tmp_path / "live_e2e.sqlite")
    hf_endpoint = cfg.hf_endpoint or os.environ.get("HF_ENDPOINT") or "https://hf-mirror.com"
    embedder = Qwen3Embedder(
        cfg.embedding_model,
        dim=cfg.embedding_dim,
        device=cfg.model_device,
        dtype=cfg.model_dtype,
        hf_endpoint=hf_endpoint,
    )
    reranker = Qwen3Reranker(
        cfg.reranker_model,
        device=cfg.model_device,
        dtype=cfg.model_dtype,
        hf_endpoint=hf_endpoint,
    )

    try:
        # Clean slate for the temporary E2E collection
        client = store._get_client()
        if client.has_collection(collection):
            client.drop_collection(collection)

        indexer = KnowledgeIndexer(conn, vector_store=store, embedder=embedder)
        indexer.upsert_video(
            VideoMeta(
                video_id="ep01",
                title="第一期：vLLM 0.8 本地部署 Qwen2.5-7B 显存优化",
                software_name="vLLM",
                software_version="0.8",
            )
        )
        indexer.upsert_video(
            VideoMeta(
                video_id="ep02",
                title="第二期：Ollama 0.6 极速本地部署指南",
                software_name="Ollama",
                software_version="0.6",
            )
        )

        indexer.index_document(
            DocumentInput(
                doc_id="ep01_sub",
                video_id="ep01",
                source_type="subtitle",
                title="vLLM 0.8 部署字幕",
                content=EP01_SRT,
                software_version="0.8",
            )
        )
        indexer.index_document(
            DocumentInput(
                doc_id="ep01_res_old",
                video_id="ep01",
                source_type="resource_link",
                title="旧版启动脚本链接",
                content="第一期 vLLM 启动脚本和配置文件在百度网盘旧链接 pan.old.example/v1 下载，提取码 1234。",
            )
        )
        # Supersede old link with pinned errata
        res_err = indexer.index_document(
            DocumentInput(
                doc_id="ep01_errata_res",
                video_id="ep01",
                source_type="pinned_errata",
                title="启动脚本入口更新",
                supersedes_doc_id="ep01_res_old",
                content="置顶更正：旧网盘已失效！第一期 vLLM 启动脚本与配置文件已全部迁移到 GitHub Releases v2 免费下载。",
            )
        )
        assert res_err.superseded_doc_id == "ep01_res_old"

        indexer.index_document(
            DocumentInput(
                doc_id="ep02_sub",
                video_id="ep02",
                source_type="subtitle",
                title="Ollama 0.6 部署字幕",
                content=EP02_SRT,
                software_version="0.6",
            )
        )
        indexer.index_document(
            DocumentInput(
                doc_id="ep02_res",
                video_id="ep02",
                source_type="resource_link",
                title="第二期 Ollama 资料",
                content="第二期 Ollama Modelfile 示例和一键脚本在 Gitee 仓库主页置顶下载。",
            )
        )

        # Ensure Milvus segments are flushed/visible immediately after upsert
        client.flush(collection)

        pipeline = RAGPipeline(
            conn,
            vector_store=store,
            embedder=embedder,
            reranker=reranker,
        )

        # Case 1: Colloquial semantic query -> ep01 08:14
        r_sem = pipeline.retrieve(
            "我的 8G 显卡内存爆了，启动参数怎么调才不会炸？",
            chunk_filter=ChunkFilter(video_id="ep01", status="current"),
        )
        print("\n[Case 1 Semantic OOM]", r_sem.trace.timings_ms, r_sem.trace.candidate_debug[:2])
        assert r_sem.has_sufficient_evidence is True
        assert r_sem.citations[0].location_label == "08:14"
        assert (r_sem.citations[0].rerank_score or 0.0) > 0.7

        # Case 2: Version superseding in live Milvus -> returns pinned_errata, NEVER old link
        r_sup = pipeline.retrieve(
            "第一期的启动脚本和配置文件去哪下？",
            chunk_filter=ChunkFilter(video_id="ep01", status="current"),
        )
        print("[Case 2 Superseding]", r_sup.trace.timings_ms, r_sup.trace.candidate_debug[:2])
        assert r_sup.has_sufficient_evidence is True
        assert r_sup.citations[0].doc_id == "ep01_errata_res"
        assert all(c.doc_id != "ep01_res_old" for c in r_sup.citations)

        # Case 3: Cross-episode isolation -> ep02 query only returns ep02
        r_iso = pipeline.retrieve(
            "默认启动端口是多少？",
            chunk_filter=ChunkFilter(video_id="ep02", status="current"),
        )
        print("[Case 3 Episode Isolation]", r_iso.trace.timings_ms, r_iso.trace.candidate_debug[:2])
        assert r_iso.has_sufficient_evidence is True
        assert r_iso.citations[0].video_id == "ep02"
        assert "11434" in r_iso.citations[0].parent_content

        # Case 4: Unanswerable question -> confidence gate triggers abstention
        r_gap = pipeline.retrieve(
            "你这期视频开头用的纯音乐 BGM 叫什么歌名？",
            chunk_filter=ChunkFilter(video_id="ep01", status="current"),
        )
        print("[Case 4 Abstention]", r_gap.trace.timings_ms, r_gap.trace.dropped_low_confidence)
        assert r_gap.has_sufficient_evidence is False
    finally:
        client = store._get_client()
        if client.has_collection(collection):
            client.drop_collection(collection)
        store.close()
        conn.close()
