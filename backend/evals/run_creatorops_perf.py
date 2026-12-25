"""M12 Performance Benchmark: SQL analytics, semantic cache speedup, and dynamic GPU batching."""

from __future__ import annotations

import concurrent.futures
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

from creator_ops.config import get_settings
from creator_ops.db import open_db
from creator_ops.domain import (
    compute_content_strategy_insights,
    compute_conversion_funnel,
    compute_follower_trends,
    evaluate_eligibility,
)
from creator_ops.platform import PlatformRepository
from creator_ops.platform_kb import PlatformChunkFilter, PlatformMilvusStore, PlatformRAGPipeline
from creator_ops.rag.models import Qwen3Embedder, Qwen3Reranker
from creator_ops.rag.pipeline import RetrievalConfig
from creator_ops.serving import DynamicBatchEmbedder, DynamicBatchReranker, VersionedSemanticCache

OUT_DIR = Path(__file__).resolve().parent / "results" / "creatorops_m12"


def _stats(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "mean_ms": 0.0, "max_ms": 0.0}
    s = sorted(vals)
    return {
        "p50_ms": round(s[min(len(s) - 1, round(0.50 * (len(s) - 1)))], 2),
        "p95_ms": round(s[min(len(s) - 1, round(0.95 * (len(s) - 1)))], 2),
        "mean_ms": round(statistics.mean(s), 2),
        "max_ms": round(max(s), 2),
    }


def _bench_fn(fn: Any, n: int = 30) -> dict[str, float]:
    # 3 warmup calls
    for _ in range(3):
        fn()
    times: list[float] = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return _stats(times)


def run_perf() -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = get_settings()
    conn = open_db(cfg.resolved_sqlite_path())
    repo = PlatformRepository(conn)
    ctr_vid = repo.list_scenarios(scenario_type="ctr_drop", flagship_only=True)[0]["video_id"]

    # 1. SQL analytics latency over 100 creators / 3,000 videos / 200k daily rows
    sql_bench = {
        "get_creator_profile": _bench_fn(lambda: repo.get_creator_profile("cr_0001")),
        "evaluate_eligibility": _bench_fn(
            lambda: evaluate_eligibility(repo, "cr_0001", rule_id="creator_incentive_v2")
        ),
        "compute_conversion_funnel": _bench_fn(
            lambda: compute_conversion_funnel(repo, "cr_0001", str(ctr_vid))
        ),
        "compute_follower_trends_30d": _bench_fn(
            lambda: compute_follower_trends(repo, "cr_0005", days=30)
        ),
        "compute_content_insights_90d": _bench_fn(
            lambda: compute_content_strategy_insights(repo, "cr_0001", days=90)
        ),
    }

    # 2. RAG latency: uncached vs exact cache vs account-isolated miss vs dynamic batch burst
    store = PlatformMilvusStore(
        uri=cfg.milvus_uri,
        collection_name=cfg.platform_milvus_collection,
        dim=cfg.embedding_dim,
        token=cfg.milvus_token,
    )
    hf_endpoint = cfg.hf_endpoint or os.environ.get("HF_ENDPOINT") or "https://hf-mirror.com"
    raw_emb = Qwen3Embedder(
        cfg.embedding_model,
        dim=cfg.embedding_dim,
        device=cfg.model_device,
        dtype=cfg.model_dtype,
        max_length=cfg.embedding_max_length,
        hf_endpoint=hf_endpoint,
    )
    raw_rr = Qwen3Reranker(
        cfg.reranker_model,
        device=cfg.model_device,
        dtype=cfg.model_dtype,
        max_length=cfg.reranker_max_length,
        hf_endpoint=hf_endpoint,
    )
    batch_emb = DynamicBatchEmbedder(raw_emb, max_batch_size=32, max_wait_ms=10.0)
    batch_rr = DynamicBatchReranker(raw_rr, max_batch_pairs=32, max_wait_ms=12.0)
    cache: VersionedSemanticCache[Any] = VersionedSemanticCache(similarity_threshold=0.92, max_entries=1000)
    pipe_serial = PlatformRAGPipeline(conn, adaptive_rerank=False, verify_evidence=False, vector_store=store, embedder=raw_emb, reranker=raw_rr, semantic_cache=cache)
    pipe_batch = PlatformRAGPipeline(conn, adaptive_rerank=False, verify_evidence=False, vector_store=store, embedder=batch_emb, reranker=batch_rr, semantic_cache=None)

    queries = [
        ("怎么移除一个已经关注我的粉丝？", PlatformChunkFilter(client_platform="android", client_version="4.10.2", user_role="creator")),
        ("怎么设置定时发布？", PlatformChunkFilter(client_platform="web", client_version="4.12.0", user_role="verified_creator")),
        ("开通创作激励需要什么条件？", PlatformChunkFilter(user_role="creator")),
        ("严重违规记录保留多久怎么申诉？", PlatformChunkFilter(user_role="creator")),
        ("怎么开启封面 A/B 测试？", PlatformChunkFilter(client_platform="web", client_version="4.12.0", user_role="creator")),
        ("24小时快照和滚动30天窗口口径是什么？", PlatformChunkFilter(user_role="creator")),
    ] * 2  # 12 concurrent requests

    try:
        # Warm GPU once
        pipe_serial.retrieve(queries[0][0], chunk_filter=queries[0][1], config=RetrievalConfig(use_cache=False))

        uncached_times: list[float] = []
        for q, f in queries[:6]:
            t0 = time.perf_counter()
            pipe_serial.retrieve(q, chunk_filter=f, config=RetrievalConfig(use_cache=False))
            uncached_times.append((time.perf_counter() - t0) * 1000.0)

        # Populate exact cache for cr_0001
        pipe_serial.retrieve(
            "开通创作激励需要什么条件？",
            chunk_filter=PlatformChunkFilter(user_role="creator"),
            creator_id="cr_0001",
            config=RetrievalConfig(use_cache=True),
        )
        cache_hit_times: list[float] = []
        for _ in range(20):
            t0 = time.perf_counter()
            r_hit = pipe_serial.retrieve(
                "开通创作激励需要什么条件？",
                chunk_filter=PlatformChunkFilter(user_role="creator"),
                creator_id="cr_0001",
                config=RetrievalConfig(use_cache=True),
            )
            cache_hit_times.append((time.perf_counter() - t0) * 1000.0)
            assert r_hit.cache_metadata.get("hit") is True

        # Cross-account cache isolation check (cr_0002 MUST miss cr_0001's bucket!)
        cross_res = pipe_serial.retrieve(
            "开通创作激励需要什么条件？",
            chunk_filter=PlatformChunkFilter(user_role="creator"),
            creator_id="cr_0002",
            config=RetrievalConfig(use_cache=True),
        )
        cross_account_isolated = cross_res.cache_metadata.get("hit") is False

        # Serial burst (12 queries)
        t_s0 = time.perf_counter()
        serial_burst: list[float] = []
        for q, f in queries:
            t1 = time.perf_counter()
            pipe_serial.retrieve(q, chunk_filter=f, config=RetrievalConfig(use_cache=False))
            serial_burst.append((time.perf_counter() - t1) * 1000.0)
        serial_wall_ms = (time.perf_counter() - t_s0) * 1000.0

        # Concurrent dynamic batch burst (12 queries, 6 workers)
        t_b0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            batch_burst = list(
                ex.map(
                    lambda pair: _timed_retrieve(pipe_batch, pair[0], pair[1]),
                    queries,
                )
            )
        batch_wall_ms = (time.perf_counter() - t_b0) * 1000.0

        emb_stats = batch_emb.stats()
        rr_stats = batch_rr.stats()
    finally:
        batch_emb.close()
        batch_rr.close()
        store.close()
        conn.close()

    uncached_stats = _stats(uncached_times)
    cached_stats = _stats(cache_hit_times)
    speedup = round(uncached_stats["p50_ms"] / max(0.01, cached_stats["p50_ms"]), 1)

    payload = {
        "sql_analytics_ms": sql_bench,
        "rag_uncached_ms": uncached_stats,
        "rag_exact_cache_ms": cached_stats,
        "cache_p50_speedup_x": speedup,
        "cross_account_cache_isolated": cross_account_isolated,
        "serial_12q": {
            "wall_ms": round(serial_wall_ms, 2),
            "qps": round(len(queries) / max(0.001, serial_wall_ms / 1000.0), 2),
            **_stats(serial_burst),
        },
        "dynamic_batch_12q_6workers": {
            "wall_ms": round(batch_wall_ms, 2),
            "qps": round(len(queries) / max(0.001, batch_wall_ms / 1000.0), 2),
            **_stats(batch_burst),
            "embedder_batching": emb_stats,
            "reranker_batching": rr_stats,
        },
    }
    (OUT_DIR / "perf_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return payload


def _timed_retrieve(pipe: PlatformRAGPipeline, q: str, f: PlatformChunkFilter) -> float:
    t0 = time.perf_counter()
    pipe.retrieve(q, chunk_filter=f, config=RetrievalConfig(use_cache=False))
    return (time.perf_counter() - t0) * 1000.0


def main() -> None:
    res = run_perf()
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
