"""M12 Track A: 6-config Hybrid RAG & metadata governance ablation over CreatorOps platform KB."""

from __future__ import annotations

import argparse
import json
import os
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from creator_ops.config import get_settings
from creator_ops.db import open_db
from creator_ops.platform_kb import PlatformChunkFilter, PlatformMilvusStore, PlatformRAGPipeline
from creator_ops.rag.models import Qwen3Embedder, Qwen3Reranker
from creator_ops.rag.pipeline import RetrievalConfig

from .creatorops_datasets import PLATFORM_KB_EVAL_QUERIES, PlatformKBEvalQuery

OUT_DIR = Path(__file__).resolve().parent / "results" / "creatorops_m12"


@dataclass(frozen=True, slots=True)
class AblationConfig:
    name: str
    retrieval: RetrievalConfig
    use_metadata_filter: bool = True


ABLATION_CONFIGS: tuple[AblationConfig, ...] = (
    AblationConfig(
        name="bm25_only",
        retrieval=RetrievalConfig(
            enable_dense=False, enable_sparse=True, enable_rerank=False, enable_governance=False, use_cache=False, final_top_k=5
        ),
    ),
    AblationConfig(
        name="dense_only",
        retrieval=RetrievalConfig(
            enable_dense=True, enable_sparse=False, enable_rerank=False, enable_governance=False, use_cache=False, final_top_k=5
        ),
    ),
    AblationConfig(
        name="hybrid_rrf",
        retrieval=RetrievalConfig(
            enable_dense=True, enable_sparse=True, enable_rerank=False, enable_governance=False, use_cache=False, final_top_k=5
        ),
    ),
    AblationConfig(
        name="hybrid_rerank_no_gov",
        retrieval=RetrievalConfig(
            enable_dense=True, enable_sparse=True, enable_rerank=True, enable_governance=False, use_cache=False, final_top_k=5
        ),
    ),
    AblationConfig(
        name="hybrid_rerank_no_meta",
        retrieval=RetrievalConfig(
            enable_dense=True, enable_sparse=True, enable_rerank=True, enable_governance=True, use_cache=False, final_top_k=5, min_rerank_score=0.05, sufficient_score_threshold=0.20
        ),
        use_metadata_filter=False,
    ),
    AblationConfig(
        name="full_creatorops",
        retrieval=RetrievalConfig(
            enable_dense=True, enable_sparse=True, enable_rerank=True, enable_governance=True, use_cache=False, final_top_k=5, min_rerank_score=0.05, sufficient_score_threshold=0.20
        ),
        use_metadata_filter=True,
    ),
)


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, round((p / 100.0) * (len(s) - 1))))
    return round(s[idx], 2)


def _dedupe_docs(doc_ids: list[str]) -> list[str]:
    return list(dict.fromkeys(doc_ids))


def run_ablation() -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = get_settings()
    conn = open_db(cfg.resolved_sqlite_path())
    store = PlatformMilvusStore(
        uri=cfg.milvus_uri,
        collection_name=cfg.platform_milvus_collection,
        dim=cfg.embedding_dim,
        token=cfg.milvus_token,
    )
    hf_endpoint = cfg.hf_endpoint or os.environ.get("HF_ENDPOINT") or "https://hf-mirror.com"
    emb = Qwen3Embedder(
        cfg.embedding_model,
        dim=cfg.embedding_dim,
        device=cfg.model_device,
        dtype=cfg.model_dtype,
        max_length=cfg.embedding_max_length,
        hf_endpoint=hf_endpoint,
    )
    rr = Qwen3Reranker(
        cfg.reranker_model,
        device=cfg.model_device,
        dtype=cfg.model_dtype,
        max_length=cfg.reranker_max_length,
        hf_endpoint=hf_endpoint,
    )
    pipe = PlatformRAGPipeline(conn, adaptive_rerank=False, verify_evidence=False, vector_store=store, embedder=emb, reranker=rr)

    # Warm GPU kernels once
    pipe.retrieve("预热查询：创作激励开通条件", chunk_filter=PlatformChunkFilter(user_role="creator"))

    summary_rows: list[dict[str, Any]] = []
    trace_path = OUT_DIR / "ablation_trace.jsonl"
    try:
        with trace_path.open("w", encoding="utf-8") as tf:
            for ab in ABLATION_CONFIGS:
                ans_total = 0
                hit1 = 0
                hit3 = 0
                recall5_sum = 0.0
                mrr_sum = 0.0
                forbidden_leaks = 0
                role_queries = 0
                role_leaks = 0
                abstain_total = 0
                abstain_ok = 0
                latencies: list[float] = []

                for q in PLATFORM_KB_EVAL_QUERIES:
                    filt = _build_filter(q, use_meta=ab.use_metadata_filter)
                    res = pipe.retrieve(q.query, chunk_filter=filt, config=ab.retrieval)
                    docs = _dedupe_docs([c.doc_id for c in res.citations])
                    lat_ms = float(res.trace.timings_ms.get("total", 0.0))
                    latencies.append(lat_ms)

                    has_forb = any(fd in docs for fd in q.forbidden_doc_ids)
                    if has_forb:
                        forbidden_leaks += 1
                    if q.tag == "role_blocked":
                        role_queries += 1
                        if has_forb:
                            role_leaks += 1

                    if q.expect_abstain:
                        abstain_total += 1
                        # Proper abstention: empty citations OR reranker judged insufficient
                        if (not docs) or (not res.has_sufficient_evidence):
                            abstain_ok += 1
                    else:
                        ans_total += 1
                        exp = set(q.expected_doc_ids)
                        if docs and docs[0] in exp:
                            hit1 += 1
                        if any(d in exp for d in docs[:3]):
                            hit3 += 1
                        recall5_sum += len(exp & set(docs[:5])) / max(1, len(exp))
                        rr_val = 0.0
                        for rank_i, d in enumerate(docs[:5], start=1):
                            if d in exp:
                                rr_val = 1.0 / rank_i
                                break
                        mrr_sum += rr_val

                    tf.write(
                        json.dumps(
                            {
                                "config": ab.name,
                                "query_id": q.query_id,
                                "tag": q.tag,
                                "returned_docs": docs,
                                "expected_docs": list(q.expected_doc_ids),
                                "forbidden_docs": list(q.forbidden_doc_ids),
                                "has_sufficient_evidence": res.has_sufficient_evidence,
                                "forbidden_leak": has_forb,
                                "latency_ms": lat_ms,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

                row = {
                    "config": ab.name,
                    "answerable_n": ans_total,
                    "doc_hit_at_1": round(hit1 / max(1, ans_total), 4),
                    "doc_hit_at_3": round(hit3 / max(1, ans_total), 4),
                    "doc_recall_at_5": round(recall5_sum / max(1, ans_total), 4),
                    "doc_mrr_at_5": round(mrr_sum / max(1, ans_total), 4),
                    "forbidden_leak_count": forbidden_leaks,
                    "forbidden_leak_rate": round(forbidden_leaks / len(PLATFORM_KB_EVAL_QUERIES), 4),
                    "role_leak_rate": round(role_leaks / max(1, role_queries), 4),
                    "abstention_acc": round(abstain_ok / max(1, abstain_total), 4),
                    "latency_p50_ms": _pct(latencies, 50),
                    "latency_p95_ms": _pct(latencies, 95),
                    "latency_mean_ms": round(statistics.mean(latencies), 2) if latencies else 0.0,
                }
                summary_rows.append(row)
    finally:
        store.close()
        conn.close()

    payload = {
        "total_queries": len(PLATFORM_KB_EVAL_QUERIES),
        "answerable_queries": sum(1 for q in PLATFORM_KB_EVAL_QUERIES if not q.expect_abstain),
        "abstain_queries": sum(1 for q in PLATFORM_KB_EVAL_QUERIES if q.expect_abstain),
        "configs": [asdict(a) for a in ABLATION_CONFIGS],
        "results": summary_rows,
    }
    (OUT_DIR / "ablation_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md = [
        "# CreatorOps M12 Track A · 平台知识库检索消融实验",
        "",
        f"评测集规模：{len(PLATFORM_KB_EVAL_QUERIES)} 条（可答 {payload['answerable_queries']} / 应拒答或越权拦截 {payload['abstain_queries']}），实时 Milvus + RTX 5080 Qwen3-0.6B 双模型。",
        "",
        "| 配置 | Doc Hit@1 | Doc Hit@3 | Recall@5 | MRR@5 | 越权/错版泄漏 | 拒答准确率 | P50 (ms) | P95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        md.append(
            f"| `{r['config']}` | {r['doc_hit_at_1']*100:.1f}% | {r['doc_hit_at_3']*100:.1f}% | "
            f"{r['doc_recall_at_5']*100:.1f}% | {r['doc_mrr_at_5']:.3f} | "
            f"{r['forbidden_leak_count']} ({r['forbidden_leak_rate']*100:.1f}%) | "
            f"{r['abstention_acc']*100:.1f}% | {r['latency_p50_ms']:.1f} | {r['latency_p95_ms']:.1f} |"
        )
    (OUT_DIR / "ablation_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return payload


def _build_filter(q: PlatformKBEvalQuery, *, use_meta: bool) -> PlatformChunkFilter:
    if not use_meta:
        return PlatformChunkFilter(category=q.category, status="current")
    return PlatformChunkFilter(
        category=q.category,
        status="current",
        client_platform=q.client_platform,
        client_version=q.client_version,
        user_role=q.user_role,
        effective_on=q.effective_on,
        include_superseded_for_history=q.include_superseded_for_history,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.parse_args()
    res = run_ablation()
    print(json.dumps(res["results"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
