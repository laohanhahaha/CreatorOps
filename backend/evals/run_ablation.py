"""6-way RAG ablation study runner for Creator AI Tutorial v1 (live Milvus+GPU or offline).

Usage:
    # Live Milvus Standalone + RTX 5080 Qwen3-Embedding-0.6B + Qwen3-Reranker-0.6B:
    .venv/Scripts/python.exe -m evals.run_ablation --mode live

    # Fast deterministic offline smoke check:
    .venv/Scripts/python.exe -m evals.run_ablation --mode offline
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from creator_ops.config import get_settings
from creator_ops.db.schema import init_db
from creator_ops.rag.ingestion import KnowledgeIndexer
from creator_ops.rag.models import Embedder, Qwen3Embedder, Qwen3Reranker, Reranker
from creator_ops.rag.pipeline import RAGPipeline, RetrievalConfig
from creator_ops.rag.query import IdentityQueryPlanner, QueryPlanner, SynonymExpansionQueryPlanner
from creator_ops.rag.storage import ChunkFilter, MilvusChunkStore, VectorStore
from creator_ops.rag.types import Citation, RetrievalResult, RetrievalTrace
from evals.datasets import DOCUMENTS, EVAL_QUERIES, VIDEOS
from evals.metrics import ExperimentSummary, QueryEvalOutcome, evaluate_query, summarize_experiment

BACKEND_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = BACKEND_ROOT / "evals" / "results" / "reviewed"


@dataclass(frozen=True, slots=True)
class AblationSpec:
    """Declarative specification for one ablation experiment."""

    name: str
    description: str
    config: RetrievalConfig
    use_video_filter: bool = True
    use_status_filter: bool = True
    use_synonym_expansion: bool = False


ABLATION_SPECS: tuple[AblationSpec, ...] = (
    AblationSpec(
        name="E0_bm25_naive",
        description="BM25 only, no video pre-filter, no superseded filtering (naive baseline)",
        config=RetrievalConfig(
            enable_dense=False,
            enable_sparse=True,
            enable_rerank=False,
            enable_governance=False,
        ),
        use_video_filter=False,
        use_status_filter=False,
    ),
    AblationSpec(
        name="E1_bm25_filtered",
        description="BM25 only + strict video_id & status=current pre-filtering",
        config=RetrievalConfig(
            enable_dense=False,
            enable_sparse=True,
            enable_rerank=False,
            enable_governance=False,
        ),
    ),
    AblationSpec(
        name="E2_dense_filtered",
        description="Milvus Dense (Qwen3-Embedding-0.6B) only + strict pre-filtering",
        config=RetrievalConfig(
            enable_dense=True,
            enable_sparse=False,
            enable_rerank=False,
            enable_governance=False,
        ),
    ),
    AblationSpec(
        name="E3_hybrid_rrf",
        description="Hybrid (Milvus Dense + SQLite FTS5 BM25) + RRF(k=60), no reranker",
        config=RetrievalConfig(
            enable_dense=True,
            enable_sparse=True,
            enable_rerank=False,
            enable_governance=False,
        ),
    ),
    AblationSpec(
        name="E4_hybrid_rerank_gov",
        description="Full Pipeline: Hybrid RRF + Qwen3-Reranker-0.6B + Authority Governance & Confidence Gate",
        config=RetrievalConfig(
            enable_dense=True,
            enable_sparse=True,
            enable_rerank=True,
            enable_governance=True,
            min_rerank_score=0.05,
            sufficient_score_threshold=0.20,
            authority_boost_alpha=0.15,
        ),
    ),
    AblationSpec(
        name="E5_hybrid_expand_rerank_gov",
        description="Full Pipeline + deterministic technical SynonymExpansionQueryPlanner",
        config=RetrievalConfig(
            enable_dense=True,
            enable_sparse=True,
            enable_rerank=True,
            enable_governance=True,
            min_rerank_score=0.05,
            sufficient_score_threshold=0.20,
            authority_boost_alpha=0.15,
        ),
        use_synonym_expansion=True,
    ),
)


def _fmt_pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def render_markdown_report(
    summaries: list[ExperimentSummary],
    *,
    execution: dict[str, Any],
) -> str:
    mode = execution["mode"]
    corpus_stats = execution["corpus_stats"]
    lines: list[str] = [
        "# Creator Ops RAG 离线消融评测报告（`creator_ai_v1`）",
        "",
        f"- 本次采集开始于 {execution['started_utc']}。",
        f"- 设备为 {execution.get('gpu', '离线替身')}，向量模型 {execution.get('embedding', 'FakeEmbedder')} ({execution.get('embedding_device', 'CPU')})，精排模型 {execution.get('reranker', 'FakeReranker')} ({execution.get('reranker_device', 'CPU')})。",
        f"- **运行模式**: `{mode}`",
        f"- **知识库规模**: {corpus_stats['videos']} 期视频 / {corpus_stats['documents']} 篇多源文档 / "
        f"{corpus_stats['parents']} 个父块 / {corpus_stats['children']} 个子块",
        f"- **评测集规模**: {summaries[0].total_queries} 条标注评论（可答 {summaries[0].answerable_queries} 条，无答案/拒答 {summaries[0].unanswerable_queries} 条，覆盖 7 类难度场景）",
        "",
        "## 1. 总体消融对比",
        "",
        "| 实验配置 | R@1 | R@3 | R@5 | MRR@5 | NDCG@5 | 标注词覆盖@5 | 串期混入@5 | 禁用文档命中@5 | 可答放行率 | 无答案拦截率 | 平均耗时(ms) | P95(ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        lines.append(
            f"| `{s.name}` | {_fmt_pct(s.recall_at_1)} | {_fmt_pct(s.recall_at_3)} | {_fmt_pct(s.recall_at_5)} "
            f"| {s.mrr_at_5:.4f} | {s.ndcg_at_5:.4f} | {_fmt_pct(s.keyword_coverage_at_5)} "
            f"| {_fmt_pct(s.cross_episode_leakage_rate)} | {_fmt_pct(s.stale_hit_rate)} "
            f"| {_fmt_pct(s.answerable_sufficient_rate)} | {_fmt_pct(s.abstention_accuracy)} "
            f"| {s.mean_latency_ms:.1f} | {s.p95_latency_ms:.1f} |"
        )

    lines += [
        "",
        "## 2. 证据完整性与门控",
        "",
        "| 组 | Hit@1 | Hit@3 | Hit@5 | 完整@5 | 复合题完整@5 | 可答放行 | 证据完整且放行 | 无答案拦截 | 触发扩展 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for s in summaries:
        multi = s.by_category["multi_hop_compound"]
        lines.append(
            f"| {s.name[:2]} | {_fmt_pct(s.hit_at_1)} | {_fmt_pct(s.hit_at_3)} | {_fmt_pct(s.hit_at_5)} "
            f"| {_fmt_pct(s.complete_at_5)} | {_fmt_pct(multi['complete_at_5'])} "
            f"| {s.answerable_accepted}/{s.answerable_queries} | {s.sufficient_and_complete}/{s.answerable_queries} "
            f"| {s.unanswered_blocked}/{s.unanswerable_queries} | {', '.join(s.expanded_ids) or '无'} |"
        )
    lines += [
        "",
        "### 指标口径",
        "",
        "- 76 道可答题按独立证据组标注。Hit@K 表示至少命中一组，R@K 为每题命中组比例的均值，完整@5 要求找全全部组。复合题共 10 道。",
        "- MRR 按第一组的首次命中计算。NDCG 每组只计首次命中，理想排序每个位置覆盖一组。标注词覆盖只计算命中标注的父块。",
        "- 串期混入统计指定视频的 65 道可答题，禁用文档命中统计明确列出旧文档的 11 题。任一 Top-5 引用触发即计入。",
        "- 检索按返回的父块计分。放行仅指系统判定证据充足。14 道无答案题用于统计拦截。未测生成正确性或最终引用。",
        "- 本集参与过阈值校准，结果用于开发回归。各组顺序执行一次，耗时为预热后单次检索，不含建库与生成。",
        "",
        "### 分场景 Hit@1 与无答案拦截率",
        "",
    ]
    categories = [
        "exact_tech",
        "colloquial_semantic",
        "cross_episode_ambiguous",
        "errata_superseding",
        "cross_video_lookup",
        "multi_hop_compound",
        "unanswerable_abstention",
    ]
    header = "| 场景类别 | " + " | ".join(f"`{s.name}`" for s in summaries) + " |"
    sep = "|---|" + "|".join("---:" for _ in summaries) + "|"
    lines.extend([header, sep])
    for cat in categories:
        row_cells = [f"`{cat}`"]
        for s in summaries:
            stats = s.by_category.get(cat, {})
            if cat == "unanswerable_abstention":
                row_cells.append(_fmt_pct(stats.get("abstention_accuracy", 0.0)))
            else:
                row_cells.append(_fmt_pct(stats.get("hit_at_1", 0.0)))
        lines.append("| " + " | ".join(row_cells) + " |")

    lines += ["", "## 3. 阶段耗时拆解（Mean ms）", ""]
    lines.append(
        "| 实验配置 | dense_recall | sparse_recall | rrf_fusion | rerank | governance | context_build | total |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for s in summaries:
        st = s.stage_mean_ms
        lines.append(
            f"| `{s.name}` | {st.get('dense_recall', 0.0):.2f} | {st.get('sparse_recall', 0.0):.2f} "
            f"| {st.get('rrf_fusion', 0.0):.2f} | {st.get('rerank', 0.0):.2f} "
            f"| {st.get('governance', 0.0):.2f} | {st.get('context_build', 0.0):.2f} "
            f"| {st.get('total', 0.0):.2f} |"
        )

    full_summary = next((s for s in summaries if s.name == "E4_hybrid_rerank_gov"), summaries[-1])
    lines += [
        "",
        f"## 4. 主配置 `{full_summary.name}` 错例分析（共 {len(full_summary.failures)} 条）",
        "",
    ]
    if not full_summary.failures:
        lines.append("本轮主配置在全部 90 条评测样本上零错例。")
    else:
        lines.append(
            "| ID | 类别 | 视频 | 问题 | 期望文档 | Top-1 命中 | Rerank 分 | 判定足够 | 备注 |"
        )
        lines.append("|---|---|---|---|---|---|---:|---|---|")
        for f in full_summary.failures:
            note_parts: list[str] = []
            if f["missing_groups"]:
                note_parts.append("缺少 " + "、".join(" 或 ".join(g) for g in f["missing_groups"]))
            if f["stale_hit"]:
                note_parts.append("stale_hit")
            if f["cross_episode_leak"]:
                note_parts.append("cross_leak")
            if f["answerable"] and not f["has_sufficient_evidence"]:
                note_parts.append("false_abstain")
            if not f["answerable"] and f["has_sufficient_evidence"]:
                note_parts.append("false_accept")
            if f["answerable"] and f["first_rank"] != 1:
                note_parts.append(f"rank={f['first_rank']}")
            score_str = f"{f['top_rerank_score']:.4f}" if f["top_rerank_score"] is not None else "-"
            lines.append(
                f"| {f['query_id']} | `{f['category']}` | {f['video_id'] or 'ALL'} "
                f"| {f['query'].replace('|', '｜')} | {','.join(f['expected_docs']) or '-'} "
                f"| {f['top_doc_id'] or '-'} ({f['top_location'] or '-'}) | {score_str} "
                f"| {f['has_sufficient_evidence']} | {', '.join(note_parts)} |"
            )

    if full_summary.gate_sweep:
        lines += [
            "",
            "## 5. E4 放行阈值敏感性",
            "",
            "固定候选过滤下限 0.05 和原始排序，复用本次 Top-1 精排分。仅模拟放行决策，没有更改生产配置。",
            "",
            "| 阈值 | 可答放行 | 无答案拦截 | 误拦 | 误放 |",
            "|---|---:|---:|---:|---:|",
        ]
        for threshold, counts in full_summary.gate_sweep.items():
            accepted, blocked = counts["accepted"], counts["blocked"]
            a, b = full_summary.answerable_queries, full_summary.unanswerable_queries
            lines.append(
                f"| {threshold} | {accepted}/{a} | {blocked}/{b} | {a - accepted} | {b - blocked} |"
            )
    return "\n".join(lines) + "\n"


def run_ablation(
    *,
    mode: str = "live",
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> tuple[list[ExperimentSummary], Path, Path]:
    """Execute the 6-way ablation suite and persist Markdown + JSON reports."""
    cfg = get_settings()
    collection = f"creator_ops_eval_{uuid4().hex}"
    execution: dict[str, object] = {"mode": mode, "started_utc": datetime.now(UTC).isoformat()}
    records: list[dict[str, object]] = []
    queries_by_id = {q.query_id: q for q in EVAL_QUERIES}

    vector_store: VectorStore
    embedder: Embedder
    reranker: Reranker
    milvus_store: MilvusChunkStore | None = None

    if mode == "live":
        milvus_store = MilvusChunkStore(
            uri=cfg.milvus_uri,
            collection_name=collection,
            dim=cfg.embedding_dim,
            token=cfg.milvus_token,
        )
        ok, detail = milvus_store.ping(timeout=2.0)
        if not ok:
            raise RuntimeError(f"Milvus must be running in live mode: {detail}")
        hf_endpoint = cfg.hf_endpoint or os.environ.get("HF_ENDPOINT") or "https://hf-mirror.com"
        vector_store = milvus_store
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
    else:
        from tests.test_rag_m1 import FakeEmbedder, FakeReranker, InMemoryVectorStore

        vector_store = InMemoryVectorStore()
        embedder = FakeEmbedder(dim=64)
        reranker = FakeReranker()

    with tempfile.TemporaryDirectory() as tmp:
        conn = init_db(Path(tmp) / "ablation.sqlite")
        try:
            indexer = KnowledgeIndexer(conn, vector_store=vector_store, embedder=embedder)
            for vid in VIDEOS:
                indexer.upsert_video(vid)

            total_parents = 0
            total_children = 0
            for doc in DOCUMENTS:
                res = indexer.index_document(doc)
                total_parents += res.parent_count
                total_children += res.child_count

            if milvus_store is not None:
                milvus_store._get_client().flush(collection)

            corpus_stats = {
                "videos": len(VIDEOS),
                "documents": len(DOCUMENTS),
                "parents": total_parents,
                "children": total_children,
            }

            # Warm up GPU embedder + reranker before recording timed latencies
            warmup_pipe = RAGPipeline(
                conn,
                vector_store=vector_store,
                embedder=embedder,
                reranker=reranker,
            )
            warmup_pipe.retrieve("warmup RTX 5080 vLLM", chunk_filter=ChunkFilter(status="current"))
            if isinstance(embedder, Qwen3Embedder) and isinstance(reranker, Qwen3Reranker):
                import torch

                execution.update(
                    embedding=cfg.embedding_model,
                    reranker=cfg.reranker_model,
                    embedding_device=embedder.active_device,
                    reranker_device=reranker.active_device,
                    gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                    torch=str(torch.__version__),
                    dtype=cfg.model_dtype,
                    collection=collection,
                )
                print(execution, flush=True)

            summaries: list[ExperimentSummary] = []
            for spec in ABLATION_SPECS:
                planner: QueryPlanner = (
                    SynonymExpansionQueryPlanner()
                    if spec.use_synonym_expansion
                    else IdentityQueryPlanner()
                )
                pipeline = RAGPipeline(
                    conn,
                    vector_store=vector_store,
                    embedder=embedder,
                    reranker=reranker,
                    query_planner=planner,
                    default_config=spec.config,
                )
                outcomes: list[QueryEvalOutcome] = []
                for q in EVAL_QUERIES:
                    c_filter = ChunkFilter(
                        video_id=q.video_id if spec.use_video_filter else None,
                        status="current" if spec.use_status_filter else None,
                    )
                    res = pipeline.retrieve(q.query, chunk_filter=c_filter)
                    records.append(
                        {"experiment": spec.name, "query_id": q.query_id, "result": res.to_dict()}
                    )
                    outcomes.append(evaluate_query(q, res, k=5))
                summary = summarize_experiment(spec.name, spec.description, outcomes, queries_by_id)
                summaries.append(summary)
                print(
                    f"[{summary.name}] R@1={_fmt_pct(summary.recall_at_1)} "
                    f"R@5={_fmt_pct(summary.recall_at_5)} MRR={summary.mrr_at_5:.4f} "
                    f"Leak={_fmt_pct(summary.cross_episode_leakage_rate)} "
                    f"Stale={_fmt_pct(summary.stale_hit_rate)} "
                    f"Abstain={_fmt_pct(summary.abstention_accuracy)} "
                    f"Mean={summary.mean_latency_ms:.1f}ms"
                )
        finally:
            if milvus_store is not None:
                client = milvus_store._get_client()
                if client.has_collection(collection):
                    client.drop_collection(collection)
                milvus_store.close()
            conn.close()

    output_dir.mkdir(parents=True, exist_ok=True)
    execution.update(corpus_stats=corpus_stats, specs=[asdict(s) for s in ABLATION_SPECS])
    (output_dir / f"ablation_trace_{mode}.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in [execution, *records]),
        encoding="utf-8",
    )
    return save_reports(summaries, execution, output_dir)


def save_reports(
    summaries: list[ExperimentSummary],
    execution: dict[str, Any],
    output_dir: Path,
) -> tuple[list[ExperimentSummary], Path, Path]:
    mode = execution["mode"]
    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / f"ablation_report_{mode}.md"
    json_path = output_dir / f"ablation_results_{mode}.json"
    md_path.write_text(render_markdown_report(summaries, execution=execution), encoding="utf-8")
    json_path.write_text(
        json.dumps(
            {
                **execution,
                "metrics_version": "passage_groups_v2",
                "summaries": [s.to_dict() for s in summaries],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved report -> {md_path}")
    return summaries, md_path, json_path


def replay(trace: Path, output_dir: Path) -> tuple[list[ExperimentSummary], Path, Path]:
    """Score saved retrievals without loading models or contacting Milvus."""
    queries = {q.query_id: q for q in EVAL_QUERIES}
    summaries: list[ExperimentSummary] = []
    with trace.open(encoding="utf-8") as stream:
        execution = json.loads(stream.readline())
        if execution["mode"] not in ("live", "offline") or execution["specs"] != [
            asdict(s) for s in ABLATION_SPECS
        ]:
            raise ValueError("Unknown run mode or mismatched ablation settings")
        for spec in ABLATION_SPECS:
            outcomes = []
            for q in EVAL_QUERIES:
                row = json.loads(stream.readline())
                data = row["result"]
                if (row["experiment"], row["query_id"], data["query"]) != (
                    spec.name,
                    q.query_id,
                    q.query,
                ):
                    raise ValueError(f"Unexpected trace at {spec.name}/{q.query_id}")
                data["citations"] = tuple(Citation(**c) for c in data["citations"])
                data["trace"] = RetrievalTrace(**data["trace"])
                outcomes.append(evaluate_query(q, RetrievalResult(**data)))
            summaries.append(summarize_experiment(spec.name, spec.description, outcomes, queries))
        if stream.read().strip():
            raise ValueError("Unexpected extra trace rows")
    return save_reports(summaries, execution, output_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Creator Ops M2 RAG ablation experiments")
    parser.add_argument("--mode", choices=["live", "offline"], default="live")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--replay", type=Path, help="Rescore a saved JSONL trace instead of retrieving"
    )
    args = parser.parse_args(argv)
    if args.replay:
        replay(args.replay, args.output_dir)
    else:
        run_ablation(mode=args.mode, output_dir=args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
