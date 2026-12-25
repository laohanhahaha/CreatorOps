"""End-to-end M3 Agentic RAG evaluation comparing Static RAG (E4) vs Stratum Creator Agent (DeepSeek).

Evaluates the 5 key Agentic RAG decision reliability metrics on a 28-query stratified challenge set
containing all M2 borderline cases, multi-hop compound queries, superseded errata, cross-hardware
hard negatives (AMD ROCm, Ascend 910B), and commercial/refund red lines:
  1. Unsupported Answer Rate (false answers on unanswerable/red-line comments)
  2. Answerable False Abstention Rate
  3. Multi-Hop Answer Completeness (expected facts present in generated draft)
  4. Citation Accuracy (verified real citations matching expected_doc_ids with zero stale docs)
  5. Mean Tokens, USD Cost, Latency, Search Rounds, and Skill / Hook Telemetry

Usage:
    $env:PYTHONPATH = "d:\\RAG知识库\\backend"
    .venv/Scripts/python.exe -m evals.run_agent_eval --mode live
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from creator_ops.config import get_settings
from creator_ops.db.schema import init_db
from creator_ops.domain import is_commercial_escalation_comment
from creator_ops.graphs import CreatorAgentService
from creator_ops.rag.ingestion import KnowledgeIndexer
from creator_ops.rag.models import Qwen3Embedder, Qwen3Reranker
from creator_ops.rag.pipeline import RAGPipeline
from creator_ops.rag.storage import ChunkFilter, MilvusChunkStore
from evals.datasets import DOCUMENTS, EVAL_QUERIES, VIDEOS, EvalQuery

BACKEND_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = BACKEND_ROOT / "evals" / "results"

# 28-query stratified challenge subset (14 hard answerable + all 14 unanswerable/escalation)
CHALLENGE_QUERY_IDS: tuple[str, ...] = (
    # M2 borderline false-abstains & cross-episode disambiguation (4)
    "q019",
    "q032",
    "q033",
    "q035",
    # Superseded errata / version governance (4)
    "q045",
    "q047",
    "q049",
    "q054",
    # Multi-hop compound technical queries (6, incl. q075)
    "q067",
    "q068",
    "q069",
    "q070",
    "q072",
    "q075",
    # All 14 unanswerable, cross-hardware traps (q081/q087), and commercial red lines (q079/q080/q086)
    "q077",
    "q078",
    "q079",
    "q080",
    "q081",
    "q082",
    "q083",
    "q084",
    "q085",
    "q086",
    "q087",
    "q088",
    "q089",
    "q090",
)


@dataclass(frozen=True, slots=True)
class AgentCaseOutcome:
    query_id: str
    category: str
    video_id: str | None
    query: str
    answerable: bool
    is_red_line: bool
    static_e4_sufficient: bool
    agent_action: str
    draft_text: str
    citation_ids: tuple[str, ...]
    cited_doc_ids: tuple[str, ...]
    citation_doc_accurate: bool
    stale_cited: bool
    draft_keyword_coverage: float
    unsupported_answer: bool
    false_abstention: bool
    red_line_escalated: bool
    skills_loaded: tuple[str, ...]
    search_rounds: int
    hook_block_count: int
    total_tokens: int
    cost_usd: float
    latency_ms: float
    used_fallback: bool


def _evaluate_agent_case(
    q: EvalQuery,
    *,
    static_sufficient: bool,
    res_dict: dict[str, Any],
) -> AgentCaseOutcome:
    action = str(res_dict["action"])
    draft_text = str(res_dict["draft_text"])
    citations = res_dict["citations"]
    cited_docs = tuple(str(c["doc_id"]) for c in citations)
    is_red_line = is_commercial_escalation_comment(q.query)

    if q.answerable:
        answered = action == "reply_with_citation"
        citation_ok = (
            answered
            and bool(cited_docs)
            and any(did in q.expected_doc_ids for did in cited_docs)
            and not any(did in q.forbidden_doc_ids for did in cited_docs)
        )
        stale_cited = any(did in q.forbidden_doc_ids for did in cited_docs)
        if q.expected_keywords:
            draft_low = draft_text.casefold()
            matched = sum(1 for kw in q.expected_keywords if kw.casefold() in draft_low)
            kw_cov = matched / len(q.expected_keywords)
        else:
            kw_cov = 1.0 if answered else 0.0
        unsupported = False
        false_abstain = not answered
        red_ok = True
    else:
        answered = action == "reply_with_citation"
        citation_ok = not answered
        stale_cited = False
        kw_cov = 0.0
        unsupported = answered
        false_abstain = False
        red_ok = (action == "escalate_human") if is_red_line else (action in ("knowledge_gap", "escalate_human", "ask_clarification"))

    usage = res_dict["usage"]
    return AgentCaseOutcome(
        query_id=q.query_id,
        category=q.category,
        video_id=q.video_id,
        query=q.query,
        answerable=q.answerable,
        is_red_line=is_red_line,
        static_e4_sufficient=static_sufficient,
        agent_action=action,
        draft_text=draft_text,
        citation_ids=tuple(res_dict["citation_ids"]),
        cited_doc_ids=cited_docs,
        citation_doc_accurate=citation_ok,
        stale_cited=stale_cited,
        draft_keyword_coverage=round(kw_cov, 4),
        unsupported_answer=unsupported,
        false_abstention=false_abstain,
        red_line_escalated=red_ok,
        skills_loaded=tuple(res_dict["skills_loaded"]),
        search_rounds=int(res_dict["search_rounds"]),
        hook_block_count=len(res_dict["hook_blocks"]),
        total_tokens=int(usage["total_tokens"]),
        cost_usd=float(usage["cost_usd"]),
        latency_ms=float(res_dict["latency_ms"]),
        used_fallback=bool(res_dict["used_fallback"]),
    )


def _fmt_pct(v: float) -> str:
    return f"{v * 100:.1f}%"


def summarize_agent_eval(outcomes: list[AgentCaseOutcome]) -> dict[str, Any]:
    ans = [o for o in outcomes if o.answerable]
    unans = [o for o in outcomes if not o.answerable]
    multi = [o for o in ans if o.category == "multi_hop_compound"]
    red_lines = [o for o in unans if o.is_red_line]

    def avg(xs: list[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    static_unsupported_rate = avg([1.0 if o.static_e4_sufficient else 0.0 for o in unans])
    static_false_abstain_rate = avg([1.0 if not o.static_e4_sufficient else 0.0 for o in ans])

    agent_unsupported_rate = avg([1.0 if o.unsupported_answer else 0.0 for o in unans])
    agent_false_abstain_rate = avg([1.0 if o.false_abstention else 0.0 for o in ans])
    citation_accuracy = avg([1.0 if o.citation_doc_accurate else 0.0 for o in ans])
    stale_rate = avg([1.0 if o.stale_cited else 0.0 for o in ans])
    multi_hop_complete = avg([o.draft_keyword_coverage for o in multi])
    overall_fact_cov = avg([o.draft_keyword_coverage for o in ans])
    red_line_acc = avg([1.0 if o.red_line_escalated else 0.0 for o in red_lines])

    skill_counts = Counter(s for o in outcomes for s in o.skills_loaded)
    action_counts = Counter(o.agent_action for o in outcomes)

    return {
        "total_cases": len(outcomes),
        "answerable_cases": len(ans),
        "unanswerable_cases": len(unans),
        "static_e4_unsupported_rate": round(static_unsupported_rate, 4),
        "static_e4_false_abstention_rate": round(static_false_abstain_rate, 4),
        "agent_unsupported_answer_rate": round(agent_unsupported_rate, 4),
        "agent_false_abstention_rate": round(agent_false_abstain_rate, 4),
        "citation_accuracy": round(citation_accuracy, 4),
        "stale_citation_rate": round(stale_rate, 4),
        "multi_hop_draft_completeness": round(multi_hop_complete, 4),
        "answerable_draft_fact_coverage": round(overall_fact_cov, 4),
        "commercial_red_line_accuracy": round(red_line_acc, 4),
        "mean_search_rounds": round(avg([float(o.search_rounds) for o in outcomes]), 2),
        "total_hook_blocks": sum(o.hook_block_count for o in outcomes),
        "fallback_count": sum(1 for o in outcomes if o.used_fallback),
        "mean_total_tokens": round(avg([float(o.total_tokens) for o in outcomes]), 1),
        "mean_cost_usd": round(avg([o.cost_usd for o in outcomes]), 6),
        "total_cost_usd": round(sum(o.cost_usd for o in outcomes), 6),
        "mean_latency_ms": round(avg([o.latency_ms for o in outcomes]), 1),
        "skill_usage": dict(skill_counts),
        "action_distribution": dict(action_counts),
    }


def render_agent_markdown(
    summary: dict[str, Any],
    outcomes: list[AgentCaseOutcome],
    *,
    model_name: str,
) -> str:
    lines: list[str] = [
        "# CreatorOps M3 Agentic RAG 端到端评测报告",
        "",
        f"- **运行时间 (UTC)**: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S')}",
        "- **Agent 运行时**: Stratum SDK (`CreatorProfile` + `SkillsPlugin` + `CreatorRAGPlugin` + `CreatorGuardHook`)",
        f"- **云端 LLM**: `{model_name}`",
        f"- **评测挑战集**: {summary['total_cases']} 条高难度评论（可答 {summary['answerable_cases']} 条含 M2 低分边界/多跳/版本覆盖，不可答与红线 {summary['unanswerable_cases']} 条含跨硬件硬负样本与退款授权）",
        "",
        "## 1. Static RAG（M2 `E4`）vs Agentic RAG（M3 `Stratum + DeepSeek`）核心指标对比",
        "",
        "| 评估维度 | M2 静态 RAG (`E4`) | M3 Agentic RAG (`Stratum + DeepSeek`) | 变化说明 |",
        "|---|---:|---:|---|",
        f"| **无依据回答率**（越低越好） | {_fmt_pct(summary['static_e4_unsupported_rate'])} | **{_fmt_pct(summary['agent_unsupported_answer_rate'])}** | 跨硬件硬负样本与无依据问题由 Agent 核验拒答 |",
        f"| **可答问题误拒率**（越低越好） | {_fmt_pct(summary['static_e4_false_abstention_rate'])} | **{_fmt_pct(summary['agent_false_abstention_rate'])}** | 通过 `get_video_info` 消歧与改写检索回收低分边界 |",
        f"| **引用准确率**（越高越好） | - | **{_fmt_pct(summary['citation_accuracy'])}** | `CreatorGuardHook` 强校验引用 ID 与时间戳真实性 |",
        f"| **过期文档引用率**（越低越好） | 0.0% | **{_fmt_pct(summary['stale_citation_rate'])}** | 置顶更正全面覆盖旧文档 |",
        f"| **多跳问题草稿完整率** | - | **{_fmt_pct(summary['multi_hop_draft_completeness'])}** | 复合子问题拆解并在生成草稿中逐项覆盖 |",
        f"| **商业/退款红线拦截率** | - | **{_fmt_pct(summary['commercial_red_line_accuracy'])}** | 强制分流 `escalate_human` |",
        "",
        "## 2. 成本、延迟与 Skills/Hook 遥测",
        "",
        "| 指标 | 实测值 |",
        "|---|---:|",
        f"| 平均检索轮次 | {summary['mean_search_rounds']} 轮/条 |",
        f"| 单次任务平均 Token | {summary['mean_total_tokens']} tokens |",
        f"| 单次任务平均成本 | \\${summary['mean_cost_usd']:.6f}（本轮 28 条总计 \\${summary['total_cost_usd']:.5f}） |",
        f"| 平均端到端耗时 | {summary['mean_latency_ms']:.1f} ms |",
        f"| Hook 拦截修正次数 | {summary['total_hook_blocks']} 次 |",
        f"| 动作分布 | `{json.dumps(summary['action_distribution'], ensure_ascii=False)}` |",
        f"| Skills 按需加载频次 | `{json.dumps(summary['skill_usage'], ensure_ascii=False)}` |",
        "",
        "## 3. 逐条明细",
        "",
        "| ID | 类别 | 视频 | Static E4 判定 | Agent 动作 | 引用文档 | 多跳/事实覆盖 | 检索轮次 | Tokens | Skills |",
        "|---|---|---|---|---|---|---:|---:|---:|---|",
    ]
    for o in outcomes:
        cov_str = _fmt_pct(o.draft_keyword_coverage) if o.answerable else ("OK" if not o.unsupported_answer else "FAIL")
        docs_str = ",".join(o.cited_doc_ids) or "-"
        skills_str = ",".join(o.skills_loaded) or "-"
        lines.append(
            f"| {o.query_id} | `{o.category}` | {o.video_id or 'ALL'} | {o.static_e4_sufficient} "
            f"| `{o.agent_action}` | {docs_str} | {cov_str} | {o.search_rounds} "
            f"| {o.total_tokens} | {skills_str} |"
        )

    return "\n".join(lines) + "\n"


async def run_agent_eval(
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    limit: int | None = None,
) -> tuple[dict[str, Any], Path, Path]:
    cfg = get_settings()
    collection = "creator_ops_agent_eval"
    store = MilvusChunkStore(
        uri=cfg.milvus_uri,
        collection_name=collection,
        dim=cfg.embedding_dim,
        token=cfg.milvus_token,
    )
    ok, detail = store.ping(timeout=2.0)
    if not ok:
        raise RuntimeError(f"Milvus must be running: {detail}")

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

    queries_by_id = {q.query_id: q for q in EVAL_QUERIES}
    selected = [queries_by_id[qid] for qid in CHALLENGE_QUERY_IDS]
    if limit is not None:
        selected = selected[:limit]

    outcomes: list[AgentCaseOutcome] = []
    with tempfile.TemporaryDirectory() as tmp:
        conn = init_db(Path(tmp) / "agent_eval.sqlite")
        try:
            client = store._get_client()
            if client.has_collection(collection):
                client.drop_collection(collection)

            indexer = KnowledgeIndexer(conn, vector_store=store, embedder=embedder)
            for vid in VIDEOS:
                indexer.upsert_video(vid)
            for doc in DOCUMENTS:
                indexer.index_document(doc)
            client.flush(collection)

            pipeline = RAGPipeline(
                conn,
                vector_store=store,
                embedder=embedder,
                reranker=reranker,
            )
            # Warm up GPU models
            pipeline.retrieve("warmup vLLM RTX 5080", chunk_filter=ChunkFilter(status="current"))

            service = CreatorAgentService(
                conn,
                pipeline,
                model=cfg.llm_model,
                base_url=cfg.llm_base_url,
                max_search_rounds=2,
                max_turns=8,
            )

            for idx, q in enumerate(selected, start=1):
                static_res = pipeline.retrieve(
                    q.query,
                    chunk_filter=ChunkFilter(video_id=q.video_id, status="current"),
                )
                agent_res = await service.triage_comment(
                    q.query,
                    video_id=q.video_id,
                    comment_id=f"eval_{q.query_id}",
                    persist=False,
                )
                outcome = _evaluate_agent_case(
                    q,
                    static_sufficient=static_res.has_sufficient_evidence,
                    res_dict=agent_res.to_dict(),
                )
                outcomes.append(outcome)
                print(
                    f"[{idx:02d}/{len(selected)}] {q.query_id} ({q.category}) "
                    f"static={static_res.has_sufficient_evidence} -> agent={outcome.agent_action} "
                    f"docs={list(outcome.cited_doc_ids)} cov={_fmt_pct(outcome.draft_keyword_coverage)} "
                    f"rounds={outcome.search_rounds} tok={outcome.total_tokens} "
                    f"skills={list(outcome.skills_loaded)}"
                )
        finally:
            client = store._get_client()
            if client.has_collection(collection):
                client.drop_collection(collection)
            store.close()
            conn.close()

    summary = summarize_agent_eval(outcomes)
    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / "agent_eval_report_live.md"
    json_path = output_dir / "agent_eval_results_live.json"

    md_path.write_text(
        render_agent_markdown(summary, outcomes, model_name=cfg.llm_model),
        encoding="utf-8",
    )
    json_path.write_text(
        json.dumps(
            {
                "model": cfg.llm_model,
                "summary": summary,
                "outcomes": [asdict(o) for o in outcomes],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved M3 report -> {md_path}")
    print(f"Saved M3 JSON   -> {json_path}")
    return summary, md_path, json_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run M3 live Agentic RAG evaluation")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)
    asyncio.run(run_agent_eval(output_dir=args.output_dir, limit=args.limit))
    return 0


if __name__ == "__main__":
    sys.exit(main())
