"""Live 4-way burst load & performance benchmark on Docker Milvus Standalone + RTX 5080.

Simulates a realistic 200-comment burst after publishing tutorial videos (65% hot repeated /
paraphrased FAQs + 35% unique long-tail questions) plus a live mid-burst `pinned_errata`
version invalidation check:

  M0_serial_strong          : Serial, Milvus Strong consistency, no Dynamic Batching, no Cache (M2 baseline)
  M1_serial_bounded         : Serial, Milvus Bounded consistency, no Dynamic Batching, no Cache
  M2_concurrent_dyn_batch   : Async concurrency=16 + GPU DynamicBatchEmbedder/Reranker + Bounded, no Cache
  M3_full_batch_and_cache   : Async concurrency=16 + GPU Dynamic Batching + VersionedSemanticCache + live invalidation

Usage:
    $env:PYTHONPATH = "d:\\RAG知识库\\backend"
    .venv/Scripts/python.exe -m evals.run_perf_benchmark --burst-size 200
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from creator_ops.config import get_settings
from creator_ops.db.schema import init_db
from creator_ops.rag.ingestion import KnowledgeIndexer
from creator_ops.rag.models import Qwen3Embedder, Qwen3Reranker
from creator_ops.rag.pipeline import RAGPipeline, RetrievalConfig
from creator_ops.rag.storage import ChunkFilter, MilvusChunkStore
from creator_ops.rag.types import RetrievalResult
from creator_ops.serving import DynamicBatchEmbedder, DynamicBatchReranker, VersionedSemanticCache
from creator_ops.workflow import ReviewWorkflowService
from evals.datasets import DOCUMENTS, EVAL_QUERIES, VIDEOS

BACKEND_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = BACKEND_ROOT / "evals" / "results"

# Realistic hot FAQ paraphrases that burst after publishing a tutorial video
HOT_FAQ_VARIANTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "ep01",
        (
            "旧百度网盘提取码 8888 怎么打不开了，脚本现在去哪下？",
            "旧百度网盘链接打不开了，第 1 期脚本现在去哪下？",
            "第 1 期 vLLM 启动脚本现在去哪下载？旧网盘挂了",
        ),
    ),
    (
        "ep01",
        (
            "报错 CUDA_ERROR_OUT_OF_MEMORY 怎么调 --gpu-memory-utilization？",
            "报错 CUDA_ERROR_OUT_OF_MEMORY 时 --gpu-memory-utilization 调多少？",
            "RTX 4060 8GB 遇到 CUDA_ERROR_OUT_OF_MEMORY 怎么调显存利用率？",
        ),
    ),
    (
        "ep02",
        (
            "这期服务的默认监听端口是多少？",
            "这期 Ollama 服务的默认监听端口是多少？",
            "Ollama 本地 API 默认监听端口是多少？",
        ),
    ),
    (
        "ep03",
        (
            "不想装 Docker，Windows 上能不能直接 pip install milvus-lite？",
            "Windows 上能不能不装 Docker 直接 pip install milvus-lite？",
            "Windows 直接 pip install milvus-lite 为什么报错？",
        ),
    ),
    (
        "ep04",
        (
            "RTX 5080 sm_120 报 no kernel image is available 怎么解决？",
            "RTX 5080 sm_120 跑 PyTorch 报 no kernel image is available 怎么办？",
            "5080 显卡装 PyTorch 报 no kernel image 怎么修？",
        ),
    ),
    (
        "ep06",
        (
            "React 19 开发模式下 SSE 回答为什么每次都输出两遍？",
            "为什么 React 19 开发模式 SSE 回答总是输出两遍？",
            "React 19 StrictMode 下 SSE 输出两遍怎么解决？",
        ),
    ),
)


def build_burst_workload(burst_size: int) -> list[tuple[str | None, str]]:
    """Build deterministic realistic creator burst: ~65% hot repeated/paraphrased FAQs + ~35% unique tail."""
    hot_count = int(burst_size * 0.65)
    tail_count = burst_size - hot_count

    hot_items: list[tuple[str | None, str]] = []
    for i in range(hot_count):
        vid, variants = HOT_FAQ_VARIANTS[i % len(HOT_FAQ_VARIANTS)]
        # Rotate exact & paraphrased phrasings realistically
        variant = variants[(i // len(HOT_FAQ_VARIANTS)) % len(variants)]
        hot_items.append((vid, variant))

    tail_pool = [(q.video_id, q.query) for q in EVAL_QUERIES]
    tail_items = [tail_pool[i % len(tail_pool)] for i in range(tail_count)]

    # Interleave hot & tail deterministically so concurrent waves mirror live traffic
    workload: list[tuple[str | None, str]] = []
    hi = 0
    ti = 0
    for idx in range(burst_size):
        if hi < len(hot_items) and (idx % 3 != 2 or ti >= len(tail_items)):
            workload.append(hot_items[hi])
            hi += 1
        elif ti < len(tail_items):
            workload.append(tail_items[ti])
            ti += 1
    return workload


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(len(ordered) * pct / 100.0) - 1))
    return ordered[idx]


@dataclass(frozen=True, slots=True)
class PerfModeResult:
    name: str
    description: str
    requests: int
    concurrency: int
    wall_sec: float
    qps: float
    projected_1000_sec: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    cache_hit_rate: float
    exact_hits: int
    semantic_hits: int
    avg_embed_batch: float
    avg_rerank_pairs_batch: float
    gpu_peak_vram_mb: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _gpu_peak_mb() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    except Exception:
        pass
    return 0.0


def _reset_gpu_peak() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


async def _run_burst_mode(
    *,
    name: str,
    description: str,
    pipeline: RAGPipeline,
    workload: list[tuple[str | None, str]],
    concurrency: int,
    config: RetrievalConfig,
    batch_emb: DynamicBatchEmbedder | None = None,
    batch_rr: DynamicBatchReranker | None = None,
    cache: VersionedSemanticCache[RetrievalResult] | None = None,
) -> PerfModeResult:
    _reset_gpu_peak()
    latencies: list[float] = []
    sem = asyncio.Semaphore(concurrency)

    async def _one(vid: str | None, query: str) -> None:
        async with sem:
            t0 = time.perf_counter()
            await asyncio.to_thread(
                pipeline.retrieve,
                query,
                chunk_filter=ChunkFilter(video_id=vid, status="current"),
                config=config,
            )
            latencies.append((time.perf_counter() - t0) * 1000.0)

    t_start = time.perf_counter()
    if concurrency == 1:
        for vid, q in workload:
            await _one(vid, q)
    else:
        await asyncio.gather(*(_one(vid, q) for vid, q in workload))
    wall_sec = max(1e-6, time.perf_counter() - t_start)

    qps = len(workload) / wall_sec
    c_stats = cache.stats() if cache is not None else {}
    e_stats = batch_emb.stats() if batch_emb is not None else {}
    r_stats = batch_rr.stats() if batch_rr is not None else {}

    res = PerfModeResult(
        name=name,
        description=description,
        requests=len(workload),
        concurrency=concurrency,
        wall_sec=round(wall_sec, 2),
        qps=round(qps, 2),
        projected_1000_sec=round(1000.0 / qps, 1),
        p50_ms=round(_percentile(latencies, 50.0), 1),
        p95_ms=round(_percentile(latencies, 95.0), 1),
        p99_ms=round(_percentile(latencies, 99.0), 1),
        mean_ms=round(sum(latencies) / len(latencies), 1),
        cache_hit_rate=float(c_stats.get("hit_rate", 0.0)),
        exact_hits=int(c_stats.get("exact_hits", 0)),
        semantic_hits=int(c_stats.get("semantic_hits", 0)),
        avg_embed_batch=float(e_stats.get("avg_texts_per_batch", 1.0)),
        avg_rerank_pairs_batch=float(r_stats.get("avg_pairs_per_batch", 0.0)),
        gpu_peak_vram_mb=_gpu_peak_mb(),
    )
    print(
        f"[{res.name}] wall={res.wall_sec}s QPS={res.qps} 1000req={res.projected_1000_sec}s "
        f"P50={res.p50_ms}ms P95={res.p95_ms}ms cache={res.cache_hit_rate * 100:.1f}% "
        f"(exact={res.exact_hits}, sem={res.semantic_hits}) "
        f"emb_bs={res.avg_embed_batch} rr_pairs={res.avg_rerank_pairs_batch} "
        f"vram={res.gpu_peak_vram_mb}MB",
        flush=True,
    )
    return res


def render_perf_markdown(
    results: list[PerfModeResult],
    *,
    burst_size: int,
    invalidation_check: dict[str, Any],
) -> str:
    base_qps = results[0].qps if results else 1.0
    lines: list[str] = [
        "# CreatorOps M5 服务性能与高并发压测报告",
        "",
        f"- **运行时间 (UTC)**: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S')}",
        "- **压测硬件**: RTX 5080 Laptop GPU (16GB VRAM) + Docker Milvus Standalone (单容器)",
        f"- **压测负载**: {burst_size} 条突发评论（65% 热门重复/同义改写咨询 + 35% 长尾独立提问）",
        "",
        "## 1. 四组渐进优化压测对比",
        "",
        "| 压测模式 | 并发 | 总耗时(s) | 吞吐 (QPS) | 加速比 | 1000条预计耗时 | P50(ms) | P95(ms) | P99(ms) | 缓存命中率 | Emb均批 | Rerank均对数 | 峰值显存(MB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        speedup = r.qps / base_qps if base_qps > 0 else 1.0
        lines.append(
            f"| `{r.name}` | {r.concurrency} | {r.wall_sec:.2f} | **{r.qps:.2f}** | **{speedup:.2f}x** "
            f"| {r.projected_1000_sec:.1f}s | {r.p50_ms:.1f} | {r.p95_ms:.1f} | {r.p99_ms:.1f} "
            f"| {r.cache_hit_rate * 100:.1f}% ({r.exact_hits}+{r.semantic_hits}) "
            f"| {r.avg_embed_batch:.2f} | {r.avg_rerank_pairs_batch:.1f} | {r.gpu_peak_vram_mb:.0f} |"
        )

    lines += [
        "",
        "## 2. 版本化缓存一致性验证（置顶更正热更新）",
        "",
        f"- **更新前命中文档**: `{invalidation_check['before_doc_id']}`（缓存状态：`{invalidation_check['before_cache_tier']}`）",
        f"- **发布置顶更正**: `{invalidation_check['errata_doc_id']}` 覆盖 `{invalidation_check['superseded_doc_id']}`，`kb_version` 递增至 `v{invalidation_check['new_kb_version']}`",
        f"- **更新后即刻查询命中**: `{invalidation_check['after_doc_id']}`（陈旧缓存泄露率：**{invalidation_check['stale_leak_rate']}**，触发版本失效清理 `{invalidation_check['version_invalidations']}` 条）",
    ]
    return "\n".join(lines) + "\n"


async def run_perf_benchmark(
    *,
    burst_size: int = 200,
    concurrency: int = 16,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> tuple[list[PerfModeResult], dict[str, Any], Path, Path]:
    cfg = get_settings()
    collection = "creator_ops_perf_bench"
    store = MilvusChunkStore(
        uri=cfg.milvus_uri,
        collection_name=collection,
        dim=cfg.embedding_dim,
        token=cfg.milvus_token,
        default_consistency_level="Bounded",
    )
    ok, detail = store.ping(timeout=2.0)
    if not ok:
        raise RuntimeError(f"Milvus must be running: {detail}")

    hf_endpoint = cfg.hf_endpoint or os.environ.get("HF_ENDPOINT") or "https://hf-mirror.com"
    raw_emb = Qwen3Embedder(
        cfg.embedding_model,
        dim=cfg.embedding_dim,
        device=cfg.model_device,
        dtype=cfg.model_dtype,
        batch_size=32,
        hf_endpoint=hf_endpoint,
    )
    raw_rr = Qwen3Reranker(
        cfg.reranker_model,
        device=cfg.model_device,
        dtype=cfg.model_dtype,
        batch_size=32,
        hf_endpoint=hf_endpoint,
    )

    workload = build_burst_workload(burst_size)
    results: list[PerfModeResult] = []
    invalidation_check: dict[str, Any] = {}

    with tempfile.TemporaryDirectory() as tmp:
        conn = init_db(Path(tmp) / "perf.sqlite")
        db_lock = threading.RLock()
        try:
            client = store._get_client()
            if client.has_collection(collection):
                client.drop_collection(collection)

            indexer = KnowledgeIndexer(conn, vector_store=store, embedder=raw_emb)
            review_svc = ReviewWorkflowService(conn, indexer)
            for vid in VIDEOS:
                indexer.upsert_video(vid)
            for doc in DOCUMENTS:
                indexer.index_document(doc)
            client.flush(collection)

            # Warm up both GPU models & Milvus segment load before timing
            warm_pipe = RAGPipeline(
                conn, vector_store=store, embedder=raw_emb, reranker=raw_rr, db_lock=db_lock
            )
            warm_pipe.retrieve("warmup RTX 5080 vLLM", chunk_filter=ChunkFilter(status="current"))

            # Mode 0: Baseline Serial + Milvus Strong (exact M2 baseline)
            m0 = await _run_burst_mode(
                name="M0_serial_strong",
                description="Serial baseline, Milvus Strong consistency, no batching, no cache",
                pipeline=warm_pipe,
                workload=workload,
                concurrency=1,
                config=RetrievalConfig(milvus_consistency_level="Strong", use_cache=False),
            )
            results.append(m0)

            # Mode 1: Serial + Milvus Bounded
            m1 = await _run_burst_mode(
                name="M1_serial_bounded",
                description="Serial, Milvus Bounded read consistency, no batching, no cache",
                pipeline=warm_pipe,
                workload=workload,
                concurrency=1,
                config=RetrievalConfig(milvus_consistency_level="Bounded", use_cache=False),
            )
            results.append(m1)

            # Mode 2: Concurrent + GPU Dynamic Batching + Bounded (NO cache)
            b_emb_2 = DynamicBatchEmbedder(raw_emb, max_batch_size=32, max_wait_ms=10.0)
            b_rr_2 = DynamicBatchReranker(raw_rr, max_batch_pairs=32, max_wait_ms=12.0)
            try:
                pipe_2 = RAGPipeline(
                    conn,
                    vector_store=store,
                    embedder=b_emb_2,
                    reranker=b_rr_2,
                    db_lock=db_lock,
                )
                m2 = await _run_burst_mode(
                    name="M2_concurrent_dyn_batch",
                    description="Concurrent workers + GPU Dynamic Batching + Bounded, no cache",
                    pipeline=pipe_2,
                    workload=workload,
                    concurrency=concurrency,
                    config=RetrievalConfig(milvus_consistency_level="Bounded", use_cache=False),
                    batch_emb=b_emb_2,
                    batch_rr=b_rr_2,
                )
                results.append(m2)
            finally:
                b_emb_2.close()
                b_rr_2.close()

            # Mode 3: Full Optimized (Concurrent + GPU Dynamic Batching + VersionedSemanticCache)
            b_emb_3 = DynamicBatchEmbedder(raw_emb, max_batch_size=32, max_wait_ms=10.0)
            b_rr_3 = DynamicBatchReranker(raw_rr, max_batch_pairs=32, max_wait_ms=12.0)
            sem_cache: VersionedSemanticCache[RetrievalResult] = VersionedSemanticCache(
                similarity_threshold=0.92, max_entries=2000
            )
            try:
                pipe_3 = RAGPipeline(
                    conn,
                    vector_store=store,
                    embedder=b_emb_3,
                    reranker=b_rr_3,
                    semantic_cache=sem_cache,
                    db_lock=db_lock,
                )
                m3 = await _run_burst_mode(
                    name="M3_full_batch_and_cache",
                    description="Concurrent + GPU Dynamic Batching + VersionedSemanticCache",
                    pipeline=pipe_3,
                    workload=workload,
                    concurrency=concurrency,
                    config=RetrievalConfig(milvus_consistency_level="Bounded", use_cache=True),
                    batch_emb=b_emb_3,
                    batch_rr=b_rr_3,
                    cache=sem_cache,
                )
                results.append(m3)

                # Live versioned cache invalidation verification after burst!
                probe_q = "第 2 期 Ollama 配套脚本和模板下载链接在哪？"
                pipe_3.retrieve(probe_q, chunk_filter=ChunkFilter(video_id="ep02", status="current"))
                before_hit = pipe_3.retrieve(
                    probe_q, chunk_filter=ChunkFilter(video_id="ep02", status="current")
                )
                err_res = review_svc.publish_errata(
                    video_id="ep02",
                    title="第 2 期脚本链接热更新",
                    content="置顶更正：Gitee 旧链接已迁移！第 2 期 Ollama 配套脚本和模板已迁至 GitHub Releases v3。",
                    supersedes_doc_id="ep02_res",
                )
                client.flush(collection)
                after_hit = pipe_3.retrieve(
                    probe_q, chunk_filter=ChunkFilter(video_id="ep02", status="current")
                )
                stale_leaked = any(c.doc_id == "ep02_res" for c in after_hit.citations)
                invalidation_check = {
                    "before_doc_id": before_hit.citations[0].doc_id if before_hit.citations else None,
                    "before_cache_tier": "exact" if before_hit.trace.timings_ms.get("cache_hit") == 1.0 else "miss",
                    "errata_doc_id": err_res.doc_id,
                    "superseded_doc_id": err_res.superseded_doc_id,
                    "new_kb_version": err_res.kb_version,
                    "after_doc_id": after_hit.citations[0].doc_id if after_hit.citations else None,
                    "stale_leak_rate": "100.0%" if stale_leaked else "0.0%",
                    "version_invalidations": sem_cache.stats()["version_invalidations"],
                }
                print("[Invalidation Check]", invalidation_check, flush=True)
                assert not stale_leaked and after_hit.citations[0].doc_id == err_res.doc_id
            finally:
                b_emb_3.close()
                b_rr_3.close()
        finally:
            client = store._get_client()
            if client.has_collection(collection):
                client.drop_collection(collection)
            store.close()
            conn.close()

    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / "perf_benchmark_report_live.md"
    json_path = output_dir / "perf_benchmark_results_live.json"
    md_path.write_text(
        render_perf_markdown(results, burst_size=burst_size, invalidation_check=invalidation_check),
        encoding="utf-8",
    )
    json_path.write_text(
        json.dumps(
            {
                "burst_size": burst_size,
                "concurrency": concurrency,
                "results": [r.to_dict() for r in results],
                "invalidation_check": invalidation_check,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved M5 report -> {md_path}")
    print(f"Saved M5 JSON   -> {json_path}")
    return results, invalidation_check, md_path, json_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run M5 live performance & load benchmark")
    parser.add_argument("--burst-size", type=int, default=200)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    asyncio.run(
        run_perf_benchmark(
            burst_size=args.burst_size,
            concurrency=args.concurrency,
            output_dir=args.output_dir,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
