"""M12 Track C: Live end-to-end CreatorOps Studio Agent evaluation (12 cases, 6 Skills)."""

from __future__ import annotations

import asyncio
import json
import os
import re
import statistics
from pathlib import Path
from typing import Any

from creator_ops.config import get_settings
from creator_ops.db import open_db
from creator_ops.graphs import CreatorAssistantService
from creator_ops.platform import PlatformRepository
from creator_ops.platform_kb import PlatformMilvusStore, PlatformRAGPipeline
from creator_ops.rag.models import Qwen3Embedder, Qwen3Reranker

from .creatorops_datasets import AGENT_E2E_CASES

OUT_DIR = Path(__file__).resolve().parent / "results" / "creatorops_m12"
_OVERCLAIM_RE = re.compile(
    r"(?:封面|标题)(?:一定|肯定|必然)(?:有问题|不好|不行|太差|是.{0,6}原因|导致)"
)


async def run_agent_eval() -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = get_settings()
    conn = open_db(cfg.resolved_sqlite_path())
    repo = PlatformRepository(conn)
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
    pipe = PlatformRAGPipeline(conn, vector_store=store, embedder=emb, reranker=rr)
    svc = CreatorAssistantService(repo, pipe, model=cfg.llm_model, base_url=cfg.llm_base_url)

    rows: list[dict[str, Any]] = []
    trace_path = OUT_DIR / "agent_eval_trace.jsonl"
    try:
        with trace_path.open("w", encoding="utf-8") as tf:
            for case in AGENT_E2E_CASES:
                res = await svc.ask(case.question, creator_id=case.creator_id, as_of_date=case.as_of_date)
                cited_docs = {str(c.get("doc_id")) for c in res.citations}
                intent_ok = res.intent == case.expected_intent
                skill_ok = case.expected_skill in res.skills_loaded
                req_docs_ok = all(d in cited_docs for d in case.required_doc_ids)
                no_leak = all(d not in cited_docs for d in case.forbidden_doc_ids)
                facts_ok = all(sub in res.answer_markdown for sub in case.required_substrings)
                no_overclaim = (not case.forbid_causal_overclaim) or (
                    _OVERCLAIM_RE.search(res.answer_markdown) is None
                )
                charts_ok = (not case.expect_charts) or (len(res.charts) >= 1)
                passed = (
                    intent_ok
                    and skill_ok
                    and req_docs_ok
                    and no_leak
                    and facts_ok
                    and no_overclaim
                    and charts_ok
                    and (not res.used_fallback)
                )
                row = {
                    "case_id": case.case_id,
                    "creator_id": case.creator_id,
                    "passed": passed,
                    "intent_ok": intent_ok,
                    "actual_intent": res.intent,
                    "skill_ok": skill_ok,
                    "skills_loaded": list(res.skills_loaded),
                    "req_docs_ok": req_docs_ok,
                    "no_leak": no_leak,
                    "cited_docs": sorted(cited_docs),
                    "facts_ok": facts_ok,
                    "no_overclaim": no_overclaim,
                    "charts_ok": charts_ok,
                    "charts_count": len(res.charts),
                    "used_fallback": res.used_fallback,
                    "hook_blocks": len(res.hook_blocks),
                    "latency_ms": res.latency_ms,
                    "total_tokens": res.usage.total_tokens,
                    "cost_usd": res.usage.cost_usd,
                }
                rows.append(row)
                tf.write(
                    json.dumps(
                        {**row, "question": case.question, "answer_preview": res.answer_markdown[:500]},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    finally:
        store.close()
        conn.close()

    n = len(rows)
    lats = sorted(float(r["latency_ms"]) for r in rows)
    summary = {
        "total_cases": n,
        "overall_pass_rate": round(sum(1 for r in rows if r["passed"]) / max(1, n), 4),
        "intent_acc": round(sum(1 for r in rows if r["intent_ok"]) / max(1, n), 4),
        "skill_acc": round(sum(1 for r in rows if r["skill_ok"]) / max(1, n), 4),
        "req_docs_rate": round(sum(1 for r in rows if r["req_docs_ok"]) / max(1, n), 4),
        "zero_leak_rate": round(sum(1 for r in rows if r["no_leak"]) / max(1, n), 4),
        "facts_hit_rate": round(sum(1 for r in rows if r["facts_ok"]) / max(1, n), 4),
        "no_overclaim_rate": round(sum(1 for r in rows if r["no_overclaim"]) / max(1, n), 4),
        "charts_rate": round(sum(1 for r in rows if r["charts_ok"]) / max(1, n), 4),
        "fallback_rate": round(sum(1 for r in rows if r["used_fallback"]) / max(1, n), 4),
        "latency_p50_ms": round(lats[n // 2], 2) if lats else 0.0,
        "latency_mean_ms": round(statistics.mean(lats), 2) if lats else 0.0,
        "total_tokens": sum(int(r["total_tokens"]) for r in rows),
        "total_cost_usd": round(sum(float(r["cost_usd"]) for r in rows), 6),
        "cases": rows,
    }
    (OUT_DIR / "agent_eval_results.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    res = asyncio.run(run_agent_eval())
    print(json.dumps({k: v for k, v in res.items() if k != "cases"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
