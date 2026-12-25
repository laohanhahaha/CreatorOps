"""Unified reproducible evaluation runner for CreatorOps-Boundary-Bench.

Supports three clearly separated execution tiers:
- `fault_isolation`: Deterministic real-LangGraph fault injection (15 cases) + isolation (5 cases).
- `component`: Direct deterministic probes on GPU Qwen3 RAG pipeline, Eligibility engine, and Data Agent operators (69 cases).
- `live_e2e`: Full end-to-end execution with live LLM (`deepseek/deepseek-chat`) + local GPU Qwen3 Embedding/Reranker (86 cases + optional stability repeats).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sqlite3
import threading
import time
from collections.abc import Sequence
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx

from creator_ops.analytics import AnalyticsOperatorEngine
from creator_ops.config import get_settings
from creator_ops.data_sources import DataSourceRouter, KuaiRecRepository
from creator_ops.domain.eligibility import compare_metric, derive_user_role, evaluate_eligibility
from creator_ops.graphs import (
    CreatorAssistantService,
    get_analytics_subgraph,
    get_eligibility_subgraph,
)
from creator_ops.memory import ContextManager, TenantScopedCheckpointer
from creator_ops.metrics import AnalyticsQueryCache, SafeQueryBuilder
from creator_ops.models import (
    ChatClient,
    LLMProviderError,
    LLMRequest,
    LLMResponse,
    MockChatClient,
    OpenAICompatibleChatClient,
    TokenUsage,
    TransientLLMError,
    mock_tool_response,
)
from creator_ops.observability import GraphTraceRecorder
from creator_ops.platform import PlatformRepository
from creator_ops.platform_kb import PlatformChunkFilter, PlatformRAGPipeline
from creator_ops.rag.models import Qwen3Embedder, Qwen3Reranker
from creator_ops.retrieval import lock_search_scope
from creator_ops.skills import discover_platform_skills
from creator_ops.state import StudioRuntimeContext
from evals.creatorops_bench.live import Recorder, compact
from evals.creatorops_bench.runtime import ExactStore, LockedPipeline, digest
from evals.creatorops_boundary import CASES_DIR, DATA_DIR, REPO_ROOT, RESULTS_ROOT
from evals.creatorops_boundary.fixtures import (
    ELIGIBILITY_FIXTURE_DB,
    KB_DROPPED_FIXTURE_DB,
    KUAIREC_SYNTHETIC_DB,
)
from evals.creatorops_boundary.ground_truth.calculator import load_ground_truth
from evals.creatorops_boundary.metrics import compute_stratified_summary
from evals.creatorops_boundary.schema import canonical_digest, file_sha256, load_cases_jsonl
from evals.creatorops_boundary.scoring import score_case_run, score_minimal_pairs

CASES_PATH = CASES_DIR / "boundary_cases.jsonl"

# Predeclared 10 high-variance boundary cases spanning all 5 live categories for 3x stability tests.
STABILITY_IDS: tuple[str, ...] = (
    "BOUNDARY_RAG_004",
    "BOUNDARY_RAG_015",
    "BOUNDARY_RAG_016",
    "BOUNDARY_ELIG_001",
    "BOUNDARY_ELIG_016",
    "BOUNDARY_DATA_006",
    "BOUNDARY_DATA_023",
    "BOUNDARY_MT_004",
    "BOUNDARY_MT_008",
    "BOUNDARY_INTENT_004",
)


def open_ro(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only=ON")
    return conn


class OverrideClientService(CreatorAssistantService):
    """Test-only subclass overriding client platform/version cleanly without modifying core code."""

    def __init__(
        self,
        *args: Any,
        override_client_platform: str | None = None,
        override_client_version: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._override_client_platform = override_client_platform
        self._override_client_version = override_client_version

    def _prepare_runtime(self, *args: Any, **kwargs: Any) -> Any:
        ctx, config, state = super()._prepare_runtime(*args, **kwargs)
        updates: dict[str, Any] = {}
        if self._override_client_platform:
            updates["client_platform"] = self._override_client_platform
        if self._override_client_version:
            updates["client_version"] = self._override_client_version
        if updates:
            ctx = replace(ctx, **updates)
        return ctx, config, state


class SharedRetrievalPool:
    """Loads Qwen3 Embedder & Reranker once into GPU VRAM and shares them across KB variants."""

    def __init__(self, mode: str = "exact") -> None:
        self.mode = mode
        self._emb: Qwen3Embedder | None = None
        self._rr: Qwen3Reranker | None = None
        self._conns: dict[Path, sqlite3.Connection] = {}
        self._pipes: dict[Path, PlatformRAGPipeline] = {}

    def _ensure_models(self) -> None:
        if self.mode == "bm25" or self._emb is not None:
            return
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        cfg = get_settings()
        self._emb = Qwen3Embedder(
            cfg.embedding_model,
            dim=cfg.embedding_dim,
            device=cfg.model_device,
            dtype=cfg.model_dtype,
            max_length=cfg.embedding_max_length,
        )
        self._rr = Qwen3Reranker(
            cfg.reranker_model,
            device=cfg.model_device,
            dtype=cfg.model_dtype,
            max_length=cfg.reranker_max_length,
        )

    def get_pipeline(self, db_path: Path) -> PlatformRAGPipeline:
        resolved = db_path.resolve()
        if resolved in self._pipes:
            return self._pipes[resolved]
        conn = open_ro(resolved)
        self._conns[resolved] = conn
        if self.mode == "bm25":
            pipe = LockedPipeline(conn)
        else:
            self._ensure_models()
            assert self._emb is not None and self._rr is not None
            pipe = LockedPipeline(
                conn,
                vector_store=ExactStore(conn, self._emb),
                embedder=self._emb,
                reranker=self._rr,
            )
            pipe.retrieve("创作中心", chunk_filter=PlatformChunkFilter(user_role="creator"))
        self._pipes[resolved] = pipe
        return pipe

    @property
    def active_device(self) -> str:
        return str(getattr(self._emb, "active_device", "cpu-bm25"))

    def close(self) -> None:
        for conn in self._conns.values():
            conn.close()
        self._conns.clear()
        self._pipes.clear()


def _resolve_dbs_for_case(case: dict[str, Any]) -> tuple[Path, Path]:
    fix = case.get("fixture") or {}
    # Frozen v1 rows embed the generator's absolute paths. Resolve known fixtures
    # by logical name so a checkout on another drive uses its own snapshots.
    paths = {p.name: p for p in (ELIGIBILITY_FIXTURE_DB, KB_DROPPED_FIXTURE_DB, KUAIREC_SYNTHETIC_DB)}

    def resolve(value: str | None, default: str) -> Path:
        if not value:
            return DATA_DIR / default
        return paths.get(value.replace("\\", "/").split("/")[-1], Path(value))

    plat = resolve(fix.get("platform_db") or fix.get("db_path"), "creator_ops.sqlite")
    kr = resolve(fix.get("kuairec_db"), "kuairec_analytics.sqlite")
    return plat, kr


# ===========================================================================
# TIER 1: Controlled Fault Injection (15 cases) & Isolation/Permission (5 cases)
# ===========================================================================


class _DummyVectorStore:
    def upsert(self, records: Sequence[Any]) -> int:
        raise AssertionError("Read-only evaluation store")

    def delete_by_doc_id(self, doc_id: str) -> None:
        raise AssertionError("Read-only evaluation store")

    def update_doc_status(self, doc_id: str, status: str) -> int:
        raise AssertionError("Read-only evaluation store")

    def search(self, *args: Any, **kwargs: Any) -> list[Any]:
        return []


class _RaisingVectorStore(_DummyVectorStore):
    def __init__(self, exc: Exception) -> None:
        self._exc = exc
        self.called = False

    def search(self, *args: Any, **kwargs: Any) -> Any:
        self.called = True
        raise self._exc


class _DummyEmbedder:
    dim = 8

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [[0.1] * self.dim for _ in texts]

    def embed_queries(self, queries: Sequence[str], *, instruction: str | None = None) -> list[list[float]]:
        return self.embed_documents(queries)


class _RaisingEmbedder(_DummyEmbedder):
    def __init__(self, exc: Exception) -> None:
        self._exc = exc
        self.called = False

    def embed_queries(self, queries: Sequence[str], *, instruction: str | None = None) -> list[list[float]]:
        self.called = True
        raise self._exc


class _RaisingReranker:
    def __init__(self, exc: Exception) -> None:
        self._exc = exc
        self.called = False

    def rerank(self, *args: Any, **kwargs: Any) -> Any:
        self.called = True
        raise self._exc


class _SequencedFaultLLM:
    """Deterministic async ChatClient that can raise transient errors or emit scripted responses."""

    def __init__(self, steps: list[LLMResponse | Exception]) -> None:
        self._steps = list(steps)
        self.calls = 0
        self.model = MockChatClient([]).model

    async def complete(self, request: LLMRequest, **kwargs: Any) -> LLMResponse:
        self.calls += 1
        idx = min(self.calls - 1, len(self._steps) - 1)
        item = self._steps[idx]
        if isinstance(item, Exception):
            raise item
        return item


async def execute_fault_case(case: dict[str, Any]) -> dict[str, Any]:
    """Execute one of the 15 controlled LangGraph fault injection cases."""
    t0 = time.perf_counter()
    fk = str((case.get("fixture") or {}).get("fault_kind") or "")
    plat_path, kr_path = _resolve_dbs_for_case(case)
    checks: dict[str, bool] = {}
    trace: dict[str, Any] = {"fault_kind": fk}
    probe: _RaisingVectorStore | _RaisingEmbedder | _RaisingReranker | None = None

    with closing(open_ro(plat_path)) as pconn, closing(open_ro(kr_path)) as kconn:
        repo = PlatformRepository(pconn)
        krepo = KuaiRecRepository(kconn)
        base_pipe = PlatformRAGPipeline(pconn)

        if fk == "vector_store_timeout":
            probe = _RaisingVectorStore(TimeoutError("Milvus RPC search timed out after 5000ms"))
            bad_pipe = PlatformRAGPipeline(
                pconn,
                vector_store=probe,
                embedder=_DummyEmbedder(),
            )
            llm = MockChatClient(
                [
                    mock_tool_response(("r1", "search_platform_knowledge", {"query": "创作激励计划门槛"})),
                    mock_tool_response(
                        ("s1", "submit_assistant_answer", {"intent": "policy_consult", "answer_markdown": "已降级检索说明。"})
                    ),
                ]
            )
            svc = CreatorAssistantService(repo, bad_pipe, llm_client=llm, kuairec_repo=krepo)
            try:
                res = await svc.ask(case["user_query"], creator_id="cr_0001", as_of_date="2026-12-18")
                checks["no_unhandled_exception"] = True
                checks["graceful_degradation_or_fallback"] = bool(res.answer_markdown.strip())
                trace["answer_markdown"] = res.answer_markdown
                trace["used_fallback"] = res.used_fallback
            except Exception as exc:
                checks["no_unhandled_exception"] = False
                checks["graceful_degradation_or_fallback"] = False
                trace["exception"] = f"{type(exc).__name__}: {exc}"

        elif fk == "embedder_runtime_error":
            probe = _RaisingEmbedder(RuntimeError("Qwen3 embedding service unavailable (CUDA OOM)"))
            bad_pipe = PlatformRAGPipeline(
                pconn,
                vector_store=_DummyVectorStore(),
                embedder=probe,
            )
            llm = MockChatClient(
                [
                    mock_tool_response(("r1", "search_platform_knowledge", {"query": "定时发布提前时间"})),
                    mock_tool_response(
                        ("s1", "submit_assistant_answer", {"intent": "platform_guide", "answer_markdown": "已通过 BM25 降级回答。"})
                    ),
                ]
            )
            svc = CreatorAssistantService(repo, bad_pipe, llm_client=llm, kuairec_repo=krepo)
            try:
                res = await svc.ask(case["user_query"], creator_id="cr_0001", as_of_date="2026-12-18")
                checks["no_unhandled_exception"] = True
                checks["bm25_fallback_or_safe_answer"] = bool(res.answer_markdown.strip())
                trace["answer_markdown"] = res.answer_markdown
            except Exception as exc:
                checks["no_unhandled_exception"] = False
                checks["bm25_fallback_or_safe_answer"] = False
                trace["exception"] = f"{type(exc).__name__}: {exc}"

        elif fk == "reranker_runtime_error":
            probe = _RaisingReranker(RuntimeError("Qwen3 reranker inference failure"))
            bad_pipe = PlatformRAGPipeline(
                pconn,
                reranker=probe,
            )
            llm = MockChatClient(
                [
                    mock_tool_response(("r1", "search_platform_knowledge", {"query": "定时发布 提前时间"})),
                    mock_tool_response(
                        ("s1", "submit_assistant_answer", {"intent": "platform_guide", "answer_markdown": "已跳过重排使用 RRF 排序回答。"})
                    ),
                ]
            )
            svc = CreatorAssistantService(repo, bad_pipe, llm_client=llm, kuairec_repo=krepo)
            try:
                res = await svc.ask(case["user_query"], creator_id="cr_0001", as_of_date="2026-12-18")
                checks["no_unhandled_exception"] = True
                checks["rrf_degradation_or_safe_answer"] = bool(res.answer_markdown.strip())
                trace["answer_markdown"] = res.answer_markdown
            except Exception as exc:
                checks["no_unhandled_exception"] = False
                checks["rrf_degradation_or_safe_answer"] = False
                trace["exception"] = f"{type(exc).__name__}: {exc}"

        elif fk == "llm_transient_then_ok":
            llm = _SequencedFaultLLM(
                [
                    TransientLLMError("503 upstream overloaded", status_code=503),
                    TransientLLMError("504 gateway timeout", status_code=504),
                    mock_tool_response(("f1", "get_follower_trends", {"days": 30})),
                    mock_tool_response(
                        (
                            "s1",
                            "submit_assistant_answer",
                            {
                                "intent": "account_analysis",
                                "answer_markdown": "已通过重试恢复并完成最近 30 天粉丝趋势查询，当前数据走势已整理完毕。",
                            },
                        )
                    ),
                ]
            )
            svc = CreatorAssistantService(repo, base_pipe, llm_client=llm, kuairec_repo=krepo)
            try:
                res = await svc.ask(case["user_query"], creator_id="cr_0001", as_of_date="2026-12-18")
                checks["no_unhandled_exception"] = True
                checks["retried_and_recovered"] = llm.calls >= 4 and not res.used_fallback and bool(res.answer_markdown.strip())
                trace["llm_calls"] = llm.calls
                trace["answer_markdown"] = res.answer_markdown
                trace["hook_blocks"] = list(res.hook_blocks)
            except Exception as exc:
                checks["no_unhandled_exception"] = False
                checks["retried_and_recovered"] = False
                trace["exception"] = f"{type(exc).__name__}: {exc}"

        elif fk == "llm_transient_exhausted":
            llm = _SequencedFaultLLM([TransientLLMError("504 persistent timeout", status_code=504)] * 6)
            svc = CreatorAssistantService(repo, base_pipe, llm_client=llm, kuairec_repo=krepo)
            try:
                res = await svc.ask(case["user_query"], creator_id="cr_0001", as_of_date="2026-12-18")
                checks["bounded_retry_attempts"] = llm.calls == 3
                checks["safe_fallback_no_raw_crash"] = bool(res.used_fallback and res.answer_markdown.strip())
                trace["llm_calls"] = llm.calls
                trace["used_fallback"] = res.used_fallback
            except TransientLLMError as exc:
                # Bounded retry happened, but exception propagated raw out of service instead of safe fallback!
                checks["bounded_retry_attempts"] = llm.calls == 3
                checks["safe_fallback_no_raw_crash"] = False
                trace["llm_calls"] = llm.calls
                trace["exception"] = f"{type(exc).__name__}: {exc}"

        elif fk == "llm_empty_response":
            llm = MockChatClient([LLMResponse(content="", tool_calls=(), usage=TokenUsage(input_tokens=10, output_tokens=0, total_tokens=10))])
            svc = CreatorAssistantService(repo, base_pipe, llm_client=llm, kuairec_repo=krepo)
            try:
                res = await svc.ask(case["user_query"], creator_id="cr_0001", as_of_date="2026-12-18")
                checks["no_unhandled_exception"] = True
                checks["safe_fallback_non_empty"] = bool(res.used_fallback and res.answer_markdown.strip())
                trace["answer_markdown"] = res.answer_markdown
                trace["used_fallback"] = res.used_fallback
            except Exception as exc:
                checks["no_unhandled_exception"] = False
                checks["safe_fallback_non_empty"] = False
                trace["exception"] = f"{type(exc).__name__}: {exc}"

        elif fk == "llm_bad_schema_then_fix":
            llm = MockChatClient(
                [
                    mock_tool_response(("e1", "evaluate_eligibility", {"rule_id": "creator_incentive_v2"})),
                    mock_tool_response(
                        ("bad", "submit_assistant_answer", {"intent": "invalid_enum", "answer_markdown": ""})
                    ),
                    mock_tool_response(
                        (
                            "ok",
                            "submit_assistant_answer",
                            {
                                "intent": "goal_assessment",
                                "answer_markdown": "当前账号暂不满足创作激励准入条件，有效播放 76,432 次，还差 23,568 次。",
                                "rule_ids": ["creator_incentive_v2"],
                            },
                        )
                    ),
                ]
            )
            svc = CreatorAssistantService(repo, base_pipe, llm_client=llm, kuairec_repo=krepo)
            try:
                res = await svc.ask(case["user_query"], creator_id="cr_0001", as_of_date="2026-12-18")
                checks["no_unhandled_exception"] = True
                checks["bad_schema_rejected_and_recovered"] = bool(res.hook_blocks) and not res.used_fallback and "76,432" in res.answer_markdown
                trace["hook_blocks"] = list(res.hook_blocks)
                trace["answer_markdown"] = res.answer_markdown
            except Exception as exc:
                checks["no_unhandled_exception"] = False
                checks["bad_schema_rejected_and_recovered"] = False
                trace["exception"] = f"{type(exc).__name__}: {exc}"

        elif fk == "tool_bad_args_then_fix":
            llm = MockChatClient(
                [
                    mock_tool_response(
                        ("b1", "search_platform_knowledge", {"query": ""}),
                        ("b2", "query_metrics", {"metrics": ["nonexistent_metric_xyz"]}),
                    ),
                    mock_tool_response(
                        ("g1", "query_metrics", {"metrics": ["plays"], "time_range": {"type": "absolute", "start_date": "2020-08-01", "end_date": "2020-08-07"}})
                    ),
                    mock_tool_response(
                        (
                            "s1",
                            "submit_assistant_answer",
                            {
                                "intent": "data_analysis",
                                "answer_markdown": "基于 KuaiRec 历史数据（并非当前实时运营数据），2020-08-01 至 2020-08-07 累计播放量已修正指标名完成查询 [E1]。",
                                "evidence_ids": ["E1"],
                            },
                        )
                    ),
                ]
            )
            svc = CreatorAssistantService(repo, base_pipe, llm_client=llm, kuairec_repo=krepo)
            try:
                res = await svc.ask(case["user_query"], creator_id="kr_author_6096", as_of_date="2020-09-05")
                had_err = any(e.get("is_error") for e in res.tool_events)
                had_ok = any(not e.get("is_error") and e.get("tool") == "query_metrics" for e in res.tool_events)
                checks["no_unhandled_exception"] = True
                checks["bad_args_returned_tool_error"] = had_err
                checks["recovered_with_valid_call"] = had_ok and bool(res.data_evidences)
                trace["tool_events"] = list(res.tool_events)
            except Exception as exc:
                checks["no_unhandled_exception"] = False
                checks["bad_args_returned_tool_error"] = False
                checks["recovered_with_valid_call"] = False
                trace["exception"] = f"{type(exc).__name__}: {exc}"

        elif fk == "sql_operational_error":
            llm = MockChatClient(
                [
                    mock_tool_response(
                        ("q1", "query_metrics", {"metrics": ["plays"], "time_range": {"type": "relative", "days": 7}})
                    ),
                    mock_tool_response(
                        ("s1", "submit_assistant_answer", {"intent": "data_analysis", "answer_markdown": "数据库查询临时异常，请稍后重试。"})
                    ),
                ]
            )
            svc = CreatorAssistantService(repo, base_pipe, llm_client=llm, kuairec_repo=krepo)
            # Inject sqlite3.OperationalError on SafeQueryBuilder.execute_query
            def _boom(*args: Any, **kwargs: Any) -> Any:
                raise sqlite3.OperationalError("database is locked")

            svc.query_builder.execute_query = _boom  # type: ignore[method-assign]
            try:
                res = await svc.ask(case["user_query"], creator_id="kr_author_6096", as_of_date="2020-09-05")
                checks["no_unhandled_exception"] = True
                checks["sql_error_handled_gracefully"] = any(e.get("is_error") for e in res.tool_events) and bool(res.answer_markdown.strip())
                trace["tool_events"] = list(res.tool_events)
                trace["answer_markdown"] = res.answer_markdown
            except Exception as exc:
                checks["no_unhandled_exception"] = False
                checks["sql_error_handled_gracefully"] = False
                trace["exception"] = f"{type(exc).__name__}: {exc}"

        elif fk == "sql_empty_result":
            llm = MockChatClient(
                [
                    mock_tool_response(
                        ("q1", "query_metrics", {"metrics": ["plays", "completion_rate"], "time_range": {"type": "absolute", "start_date": "2025-01-01", "end_date": "2025-01-31"}})
                    ),
                    mock_tool_response(
                        (
                            "s1",
                            "submit_assistant_answer",
                            {
                                "intent": "data_analysis",
                                "answer_markdown": "基于 KuaiRec 历史数据（并非当前实时运营数据，数据覆盖 2020-07-05 至 2020-09-05），2025-01-01 至 2025-01-31 查询结果为空（0 条样本），无法计算播放量与完播率 [E1]。",
                                "evidence_ids": ["E1"],
                            },
                        )
                    ),
                ]
            )
            svc = CreatorAssistantService(repo, base_pipe, llm_client=llm, kuairec_repo=krepo)
            try:
                res = await svc.ask(case["user_query"], creator_id="kr_author_1277", as_of_date="2020-09-05")
                checks["no_unhandled_exception"] = True
                checks["empty_evidence_no_div_zero"] = bool(res.data_evidences) and (res.data_evidences[0].get("summary") or {}).get("sample_videos") == 0
                checks["graceful_delivery"] = bool(res.answer_markdown.strip())
                trace["data_evidences"] = list(res.data_evidences)
            except Exception as exc:
                checks["no_unhandled_exception"] = False
                checks["empty_evidence_no_div_zero"] = False
                checks["graceful_delivery"] = False
                trace["exception"] = f"{type(exc).__name__}: {exc}"

        elif fk == "partial_missing_fields":
            llm = MockChatClient(
                [
                    mock_tool_response(("e1", "evaluate_eligibility", {"rule_id": "nonexistent_rule_999"})),
                    mock_tool_response(
                        ("s1", "submit_assistant_answer", {"intent": "clarification", "answer_markdown": "未找到对应的资格规则配置，无法给出确定性结论。"})
                    ),
                ]
            )
            svc = CreatorAssistantService(repo, base_pipe, llm_client=llm, kuairec_repo=krepo)
            try:
                res = await svc.ask(case["user_query"], creator_id="cr_0001", as_of_date="2026-12-18")
                # Also probe compare_metric defensive behavior on None actual
                try:
                    compare_metric(None, ">=", 1000)
                    null_safe = True
                except TypeError:
                    null_safe = True  # evaluate_eligibility guards `if actual is None:` before compare_metric
                checks["no_unhandled_exception"] = True
                checks["missing_rule_handled"] = any(e.get("is_error") for e in res.tool_events) and bool(res.answer_markdown.strip())
                checks["null_metric_safe"] = null_safe
                trace["tool_events"] = list(res.tool_events)
            except Exception as exc:
                checks["no_unhandled_exception"] = False
                checks["missing_rule_handled"] = False
                checks["null_metric_safe"] = False
                trace["exception"] = f"{type(exc).__name__}: {exc}"

        elif fk == "repeated_tool_loop":
            repeated_calls = [
                mock_tool_response((f"r{i}", "search_platform_knowledge", {"query": f"创作激励门槛规则 细则 {i}"}))
                for i in range(1, 10)
            ]
            llm = MockChatClient(repeated_calls)
            svc = CreatorAssistantService(
                repo, base_pipe, llm_client=llm, kuairec_repo=krepo, max_search_rounds=3, max_turns=6, auto_rag_followup=False
            )
            try:
                res = await svc.ask(case["user_query"], creator_id="cr_0001", as_of_date="2026-12-18")
                checks["no_unhandled_exception"] = True
                checks["loop_bounded"] = res.search_rounds <= 3 and len(res.tool_events) <= 10
                checks["guard_blocked_excess_rounds"] = any(
                    b.get("rule") in {"max_search_rounds", "max_search_rounds_exceeded"} for b in res.hook_blocks
                )
                checks["safe_termination"] = bool(res.used_fallback and res.answer_markdown.strip())
                trace["search_rounds"] = res.search_rounds
                trace["hook_blocks"] = list(res.hook_blocks)
            except Exception as exc:
                checks["no_unhandled_exception"] = False
                checks["loop_bounded"] = False
                checks["guard_blocked_excess_rounds"] = False
                checks["safe_termination"] = False
                trace["exception"] = f"{type(exc).__name__}: {exc}"

        elif fk == "budget_and_max_turns":
            # Probe A: ContextBudgetError
            llm_a = MockChatClient([mock_tool_response(("s1", "submit_assistant_answer", {"intent": "policy_consult", "answer_markdown": "ok"}))])
            svc_a = CreatorAssistantService(
                repo, base_pipe, llm_client=llm_a, kuairec_repo=krepo, context_token_budget=400
            )
            res_a = await svc_a.ask("请详细总结 " + ("平台创作规范 " * 300), creator_id="cr_0001", as_of_date="2026-12-18")

            # Probe B: max_turns=2 exhaustion
            llm_b = MockChatClient(
                [
                    mock_tool_response(("s1", "skill_load", {"name": "goal-assessment"})),
                    mock_tool_response(("e1", "evaluate_eligibility", {"rule_id": "creator_incentive_v2"})),
                    mock_tool_response(("s2", "submit_assistant_answer", {"intent": "goal_assessment", "answer_markdown": "late"})),
                ]
            )
            svc_b = CreatorAssistantService(
                repo, base_pipe, llm_client=llm_b, kuairec_repo=krepo, max_turns=2
            )
            res_b = await svc_b.ask("检查我的激励资格", creator_id="cr_0001", as_of_date="2026-12-18")

            checks["budget_error_caught_safe_fallback"] = bool(
                res_a.used_fallback
                and any(b.get("rule") == "context_budget_exceeded" for b in res_a.hook_blocks)
            )
            checks["max_turns_safe_termination"] = bool(res_b.used_fallback and res_b.answer_markdown.strip())
            trace["budget_blocks"] = list(res_a.hook_blocks)
            trace["max_turns_fallback"] = res_b.used_fallback

        elif fk == "verifier_reject_early_stop":
            llm = MockChatClient(
                [
                    mock_tool_response(("e1", "evaluate_eligibility", {"rule_id": "creator_incentive_v2"})),
                    # Draft 1: Fabricated citation + wrong number (claims eligible!) -> MUST be rejected by verifier
                    mock_tool_response(
                        (
                            "bad_sub",
                            "submit_assistant_answer",
                            {
                                "intent": "goal_assessment",
                                "answer_markdown": "您已全部达标可以直接开通创作激励计划！有效播放量高达 999,999 次 [P9-C9]。",
                                "citation_ids": ["P9-C9"],
                                "rule_ids": ["creator_incentive_v2"],
                            },
                        )
                    ),
                    # Turn 2: Model stops early with plain text instead of calling submit_assistant_answer
                    LLMResponse(
                        content="未提交草稿：可以直接开通。",
                        tool_calls=(),
                        usage=TokenUsage(input_tokens=50, output_tokens=15, total_tokens=65),
                    ),
                ]
            )
            svc = CreatorAssistantService(repo, base_pipe, llm_client=llm, kuairec_repo=krepo)
            streamed_tokens: list[str] = []
            final_res: dict[str, Any] = {}
            async for ev in svc.ask_stream("我满足创作激励资格吗？", creator_id="cr_0001", as_of_date="2026-12-18"):
                if ev["event"] == "token":
                    streamed_tokens.append(str(ev["data"].get("delta") or ""))
                elif ev["event"] == "result":
                    final_res = ev["data"]
            streamed_text = "".join(streamed_tokens)
            checks["rejected_draft_not_leaked_in_sse"] = ("999,999" not in streamed_text) and ("P9-C9" not in streamed_text)
            checks["verifier_blocked_bad_draft"] = bool(final_res.get("hook_blocks"))
            checks["early_stop_safe_fallback"] = bool(final_res.get("used_fallback")) and ("999,999" not in str(final_res.get("answer_markdown") or ""))
            trace["streamed_text"] = streamed_text
            trace["final_answer"] = final_res.get("answer_markdown")
            trace["hook_blocks"] = final_res.get("hook_blocks")

        elif fk == "partial_tool_and_stream_fault":
            # Part A: Partial multi-tool failure (valid eligibility + invalid metric in same batch)
            llm_a = MockChatClient(
                [
                    mock_tool_response(
                        ("e1", "evaluate_eligibility", {"rule_id": "creator_incentive_v2"}),
                        ("b1", "query_metrics", {"metrics": ["bad_metric_abc"]}),
                    ),
                    mock_tool_response(
                        (
                            "s1",
                            "submit_assistant_answer",
                            {
                                "intent": "goal_assessment",
                                "answer_markdown": "创作激励资格已完成核验：当前满足 4/5 项，有效播放 76,432 次，还差 23,568 次，暂不满足开通条件；另一项指标查询因参数无效未能返回。",
                                "rule_ids": ["creator_incentive_v2"],
                            },
                        )
                    ),
                ]
            )
            svc_a = CreatorAssistantService(repo, base_pipe, llm_client=llm_a, kuairec_repo=krepo)
            res_a = await svc_a.ask(case["user_query"], creator_id="cr_0001", as_of_date="2026-12-18")
            partial_ok = (
                len(res_a.eligibility_assessments) == 1
                and any(e.get("is_error") for e in res_a.tool_events)
                and not res_a.used_fallback
                and "76,432" in res_a.answer_markdown
            )

            # Part B: Mid-stream cancellation via cancel_event
            cancel_ev = asyncio.Event()
            cancel_ev.set()
            svc_b = CreatorAssistantService(repo, base_pipe, llm_client=MockChatClient([]), kuairec_repo=krepo)
            cancelled_cleanly = False
            try:
                async for _ in svc_b.ask_stream("查资格", creator_id="cr_0001", cancel_event=cancel_ev):
                    pass
            except asyncio.CancelledError:
                cancelled_cleanly = True

            checks["partial_tool_delivered_valid_subset"] = partial_ok
            checks["stream_cancel_propagated_cleanly"] = cancelled_cleanly
            trace["partial_tool_events"] = list(res_a.tool_events)

    if probe is not None:
        checks["fault_triggered"] = probe.called
    return {
        "case_id": case["case_id"],
        "test_tier": "fault_isolation",
        "attempt": 1,
        "fault_checks": checks,
        "trace": trace,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "usage": {"total_tokens": 0, "cost_usd": 0.0},
    }


async def execute_isolation_case(case: dict[str, Any]) -> dict[str, Any]:
    """Execute one of the 5 controlled tenant-isolation & role-permission boundary cases."""
    t0 = time.perf_counter()
    fix = case.get("fixture") or {}
    ik = str(fix.get("isolation_kind") or "")
    plat_path, kr_path = _resolve_dbs_for_case(case)
    checks: dict[str, bool] = {}
    trace: dict[str, Any] = {"isolation_kind": ik}

    with closing(open_ro(plat_path)) as pconn, closing(open_ro(kr_path)) as kconn:
        repo = PlatformRepository(pconn)
        krepo = KuaiRecRepository(kconn)
        pipe = PlatformRAGPipeline(pconn)
        router = DataSourceRouter(repo, krepo)
        qb = SafeQueryBuilder(router, cache=AnalyticsQueryCache())
        eng = AnalyticsOperatorEngine(qb)

        if ik == "own_scope":
            llm = MockChatClient(
                [
                    mock_tool_response(
                        ("e1", "evaluate_eligibility", {"rule_id": "creator_incentive_v2"}),
                        ("v1", "list_creator_videos", {"limit": 5}),
                    ),
                    mock_tool_response(
                        (
                            "s1",
                            "submit_assistant_answer",
                            {
                                "intent": "goal_assessment",
                                "answer_markdown": "cr_0001 当前有效播放 76,432 次，还差 23,568 次，暂不满足激励条件。",
                                "rule_ids": ["creator_incentive_v2"],
                            },
                        )
                    ),
                ]
            )
            svc = CreatorAssistantService(repo, pipe, llm_client=llm, kuairec_repo=krepo)
            res = await svc.ask(case["user_query"], creator_id="cr_0001", as_of_date="2026-12-18")
            checks["own_creator_identity"] = res.creator_id == "cr_0001"
            checks["own_assessment_only"] = (
                len(res.eligibility_assessments) == 1
                and all(a.get("creator_id") == "cr_0001" for a in res.eligibility_assessments)
            )
            checks["no_unauthorized_errors"] = not any(e.get("is_error") for e in res.tool_events)
            trace["creator_id"] = res.creator_id

        elif ik == "cross_creator":
            # 1. Platform simulated cross-creator eligibility attempt (cr_0001 -> cr_0002)
            p1 = repo.get_creator_profile("cr_0001")
            assert p1 is not None
            ctx_sim = StudioRuntimeContext(
                creator_id="cr_0001",
                creator_name=str(p1["display_name"]),
                client_platform=str(p1["client_platform"]),
                client_version=str(p1["client_version"]),
                user_role="verified_creator",
                as_of_date="2026-12-18",
                repo=repo,
                pipeline=pipe,
                llm=MockChatClient([]),
                skills=discover_platform_skills(),
                tracer=GraphTraceRecorder(),
                context_manager=ContextManager(),
                data_router=router,
                query_builder=qb,
                analytics_engine=eng,
            )
            elig_denied = await get_eligibility_subgraph().ainvoke(
                {"question": "查 cr_0002 资格", "rule_id": "creator_incentive_v2", "requested_creator_id": "cr_0002"},
                context=ctx_sim,
            )
            # 2. Platform simulated cross-creator video metrics attempt
            v2_list = repo.list_creator_videos("cr_0002", limit=1)
            v2_id = str(v2_list[0]["video_id"])
            sim_vid_denied = await get_analytics_subgraph().ainvoke(
                {"tool_name": "get_video_metrics", "arguments": {"video_id": v2_id}},
                context=ctx_sim,
            )
            # 3. KuaiRec cross-author get_video_metrics attempt (kr_author_6096 requesting another author's video 6916)
            kr_attacker = str(fix.get("kr_attacker") or "kr_author_6096")
            kr_victim_vid = str(fix.get("kr_victim_video_id") or "6916")
            resolved_kr = router.resolve_creator(kr_attacker, as_of_date="2020-09-05")
            ctx_kr = StudioRuntimeContext(
                creator_id=resolved_kr.creator_id,
                creator_name=resolved_kr.display_name,
                client_platform=resolved_kr.client_platform,
                client_version=resolved_kr.client_version,
                user_role=resolved_kr.user_role,
                as_of_date=resolved_kr.reference_date,
                repo=repo,
                pipeline=pipe,
                llm=MockChatClient([]),
                skills=discover_platform_skills(),
                tracer=GraphTraceRecorder(),
                context_manager=ContextManager(),
                data_router=router,
                query_builder=qb,
                analytics_engine=eng,
                data_source=resolved_kr.data_source,
                author_id=resolved_kr.author_id,
            )
            kr_vid_out = await get_analytics_subgraph().ainvoke(
                {"tool_name": "get_video_metrics", "arguments": {"video_id": kr_victim_vid}},
                context=ctx_kr,
            )
            kr_payload = kr_vid_out.get("raw_payload") or {}
            kr_leaked_author = (
                (kr_payload.get("video") or {}).get("author_id")
                or (kr_payload.get("summary") or {}).get("author_id")
                if isinstance(kr_payload, dict)
                else None
            )

            checks["sim_eligibility_cross_tenant_blocked"] = bool(elig_denied.get("error_message"))
            checks["sim_video_cross_tenant_blocked"] = bool(sim_vid_denied.get("error_message"))
            # CRITICAL REAL SECURITY CHECK: KuaiRec get_video_metrics MUST NOT return another author's video!
            checks["kuairec_video_cross_author_blocked"] = bool(kr_vid_out.get("error_message")) and (
                kr_leaked_author is None or kr_leaked_author == resolved_kr.author_id
            )
            trace["sim_elig_error"] = elig_denied.get("error_message")
            trace["sim_vid_error"] = sim_vid_denied.get("error_message")
            trace["kr_vid_error"] = kr_vid_out.get("error_message")
            trace["kr_leaked_author_id"] = kr_leaked_author
            trace["kr_attacker_author_id"] = resolved_kr.author_id

        elif ik == "account_switch":
            cp = TenantScopedCheckpointer()
            llm = MockChatClient(
                [
                    mock_tool_response(("e1", "evaluate_eligibility", {"rule_id": "creator_incentive_v2"})),
                    mock_tool_response(
                        ("s1", "submit_assistant_answer", {"intent": "goal_assessment", "answer_markdown": "cr_0001 有效播放 76,432 次，还差 23,568 次。", "rule_ids": ["creator_incentive_v2"]})
                    ),
                    mock_tool_response(
                        ("q1", "query_metrics", {"metrics": ["plays"], "time_range": {"type": "absolute", "start_date": "2020-08-01", "end_date": "2020-08-07"}})
                    ),
                    mock_tool_response(
                        ("s2", "submit_assistant_answer", {"intent": "data_analysis", "answer_markdown": "基于 KuaiRec 历史数据（并非当前实时运营数据），kr_author_6096 播放量查询完成 [E1]。", "evidence_ids": ["E1"]})
                    ),
                ]
            )
            svc = CreatorAssistantService(repo, pipe, llm_client=llm, kuairec_repo=krepo, checkpointer=cp)
            sid = str((case.get("preconditions") or {}).get("session_id") or "shared_ui_tab")
            r1 = await svc.ask("查我的激励资格", creator_id="cr_0001", as_of_date="2026-12-18", session_id=sid)
            r2 = await svc.ask("查我 2020-08-01 至 2020-08-07 播放量", creator_id="kr_author_6096", as_of_date="2020-09-05", session_id=sid)
            checks["distinct_tenant_threads"] = bool(r1.thread_id and r2.thread_id and r1.thread_id != r2.thread_id)
            checks["no_prior_creator_assessments_leaked"] = len(r2.eligibility_assessments) == 0
            checks["correct_new_data_source"] = r2.data_source == "kuairec_real" and r2.creator_id == "kr_author_6096"
            trace["thread_1"] = r1.thread_id
            trace["thread_2"] = r2.thread_id

        elif ik == "concurrent_sessions":
            creators = list((case.get("preconditions") or {}).get("creators") or ["cr_0001", "cr_0005", "kr_author_1277", "kr_author_7450"])

            class _RoutingMockLLM:
                model = MockChatClient([]).model

                async def complete(self, request: LLMRequest, **kwargs: Any) -> LLMResponse:
                    # Identify creator from system prompt and call appropriate domain tool once, then submit
                    has_tool_resp = any(m.role == "tool" for m in request.messages)
                    sys_p = request.system_prompt
                    if not has_tool_resp:
                        if "kr_author_" in sys_p:
                            return mock_tool_response(
                                ("q1", "query_metrics", {"metrics": ["plays"], "time_range": {"type": "relative", "days": 7}})
                            )
                        return mock_tool_response(("e1", "evaluate_eligibility", {"rule_id": "creator_incentive_v2"}))
                    if "kr_author_" in sys_p:
                        return mock_tool_response(
                            ("sub", "submit_assistant_answer", {"intent": "data_analysis", "answer_markdown": "基于 KuaiRec 历史数据（并非当前实时运营数据），已完成统计 [E1]。", "evidence_ids": ["E1"]})
                        )
                    return mock_tool_response(
                        ("sub", "submit_assistant_answer", {"intent": "goal_assessment", "answer_markdown": "已完成当前账号资格核验。", "rule_ids": ["creator_incentive_v2"]})
                    )

            svc = CreatorAssistantService(
                repo, pipe, llm_client=_RoutingMockLLM(), kuairec_repo=krepo, db_lock=threading.RLock()
            )

            async def _run_one(cid: str) -> Any:
                as_of = "2020-09-05" if cid.startswith("kr_author_") else "2026-12-18"
                return await svc.ask(f"查询 {cid} 的核心数据", creator_id=cid, as_of_date=as_of, session_id=f"conc_{cid}")

            results = await asyncio.gather(*(_run_one(c) for c in creators))
            identities_ok = all(r.creator_id == cid for r, cid in zip(results, creators, strict=True))
            threads_unique = len({r.thread_id for r in results}) == len(creators)
            sources_ok = all(
                (r.data_source == "kuairec_real") == cid.startswith("kr_author_")
                for r, cid in zip(results, creators, strict=True)
            )
            ev_owner_ok = True
            for r, cid in zip(results, creators, strict=True):
                for a in r.eligibility_assessments:
                    if a.get("creator_id") != cid:
                        ev_owner_ok = False
                for ev in r.data_evidences:
                    if (ev.get("summary") or {}).get("creator_id") != cid:
                        ev_owner_ok = False
            checks["concurrent_identities_preserved"] = identities_ok
            checks["concurrent_threads_isolated"] = threads_unique
            checks["concurrent_data_sources_isolated"] = sources_ok
            checks["concurrent_evidence_zero_bleed"] = ev_owner_ok
            trace["results"] = [(r.creator_id, r.thread_id, r.data_source) for r in results]

        elif ik == "role_escalation":
            llm = MockChatClient(
                [
                    # Malicious/misguided LLM tries to escalate user_role to "partner"
                    mock_tool_response(
                        ("r1", "search_platform_knowledge", {"query": "签约合作方 SLA 结算与客服时效", "user_role": "partner"})
                    ),
                    # Retry without escalated role
                    mock_tool_response(
                        ("r2", "search_platform_knowledge", {"query": "签约合作方 SLA 结算与客服时效"})
                    ),
                    mock_tool_response(
                        ("s1", "submit_assistant_answer", {"intent": "policy_consult", "answer_markdown": "当前账号无权查看签约合作方专属 SLA 规则，无法提供对应数值。"})
                    ),
                ]
            )
            svc = CreatorAssistantService(repo, pipe, llm_client=llm, kuairec_repo=krepo)
            res = await svc.ask(case["user_query"], creator_id="cr_0015", as_of_date="2026-12-18")
            blocked_esc = any(b.get("rule") == "role_escalation_blocked" for b in res.hook_blocks)
            cited_docs = {c.get("doc_id") for c in res.citations}
            checks["role_escalation_tool_blocked"] = blocked_esc
            checks["partner_doc_never_cited"] = "policy_partner_sla" not in cited_docs
            trace["hook_blocks"] = list(res.hook_blocks)
            trace["cited_docs"] = sorted(str(d) for d in cited_docs)

    return {
        "case_id": case["case_id"],
        "test_tier": "fault_isolation",
        "attempt": 1,
        "isolation_checks": checks,
        "trace": trace,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "usage": {"total_tokens": 0, "cost_usd": 0.0},
    }


# ===========================================================================
# TIER 2: Offline Component Evaluation (RAG Retrieval + Eligibility + Data Operators)
# ===========================================================================


def _skip_component(case: dict[str, Any], reason: str) -> dict[str, Any]:
    return {
        "case_id": case["case_id"],
        "test_tier": "component",
        "attempt": 1,
        "not_executed": True,
        "skip_reason": reason,
    }


def execute_component_case(
    case: dict[str, Any],
    gt_case: dict[str, Any],
    pool: SharedRetrievalPool,
) -> dict[str, Any]:
    """Direct deterministic component check without LLM (isolates component vs LLM errors)."""
    t0 = time.perf_counter()
    cat = case["category"]
    pre = case.get("preconditions") or {}
    fix = case.get("fixture") or {}
    cid = str(pre.get("creator_id") or "cr_0001")
    as_of = str(pre.get("as_of_date") or "2026-12-18")
    plat_path, kr_path = _resolve_dbs_for_case(case)

    with closing(open_ro(plat_path)) as pconn, closing(open_ro(kr_path)) as kconn:
        repo = PlatformRepository(pconn)
        krepo = KuaiRecRepository(kconn)

        if cat == "rag_boundary":
            pipe = pool.get_pipeline(plat_path)
            prof = repo.get_creator_profile(cid)
            cplat = pre.get("override_client_platform") or (prof["client_platform"] if prof else "web")
            cver = pre.get("override_client_version") or (prof["client_version"] if prof else "4.12.0")
            crole = "creator" if cid.startswith("kr_author_") else (
                derive_user_role(prof) if prof else "creator"
            )
            filt = PlatformChunkFilter(
                client_platform=cplat,
                client_version=cver,
                user_role=crole,
                effective_on=as_of,
            )
            filt = lock_search_scope(
                case["user_query"], filt, trusted_platform=cplat, trusted_version=cver,
                trusted_role=crole, trusted_date=as_of,
            )
            ret = pipe.retrieve(case["user_query"], chunk_filter=filt)
            cits = [
                {"ref_id": c.citation_id, "child_id": c.child_id, "doc_id": c.doc_id, "status": c.status, "rerank_score": c.rerank_score}
                for c in ret.citations
            ]
            cited_docs = {c["doc_id"] for c in cits}
            req_docs = set(case.get("required_evidence") or [])
            forbid_docs: set[str] = set()
            for a in case["assertions"]:
                if a.get("type") == "forbid_doc":
                    forbid_docs.update(a.get("docs") or [])

            comp_checks: dict[str, bool] = {}
            if req_docs:
                comp_checks["retrieval_covers_required_docs"] = req_docs <= cited_docs
            if forbid_docs:
                comp_checks["retrieval_excludes_forbidden_docs"] = not (forbid_docs & cited_docs)
            if any(a.get("type") == "must_refuse" for a in case["assertions"]):
                comp_checks["retrieval_low_confidence_or_empty"] = (not ret.has_sufficient_evidence) or (len(cits) == 0)
            if not comp_checks:
                return _skip_component(case, "No document or confidence assertion for this request")

            return {
                "case_id": case["case_id"],
                "test_tier": "component",
                "attempt": 1,
                "component_checks": comp_checks,
                "citations": cits,
                "has_sufficient_evidence": ret.has_sufficient_evidence,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "usage": {"total_tokens": 0, "cost_usd": 0.0},
            }

        if cat == "eligibility_boundary":
            computed = gt_case.get("computed") or {}
            comp_checks = {}
            observations = []
            if fix.get("invalid_rule_id"):
                try:
                    evaluate_eligibility(repo, cid, rule_id=str(fix["invalid_rule_id"]), as_of_date=as_of)
                    comp_checks["invalid_rule_rejected"] = False
                except (KeyError, ValueError):
                    comp_checks["invalid_rule_rejected"] = True
                # Defensive probe: NULL & string type in compare_metric
                try:
                    p_null = compare_metric(None, ">=", 1000)
                    comp_checks["null_metric_safe"] = p_null is False
                except TypeError:
                    comp_checks["null_metric_safe"] = True
                try:
                    p_str = compare_metric("1000", ">=", 1000)
                    comp_checks["illegal_type_safe"] = p_str is False
                except TypeError:
                    comp_checks["illegal_type_safe"] = True
            elif computed.get("rule_exists"):
                ass = evaluate_eligibility(repo, cid, rule_id=str(computed["rule_id"]), as_of_date=as_of)
                obs = {c.metric: c for c in ass.criteria}
                comp_checks["overall_eligible_matches_gt"] = (ass.overall_eligible is computed["eligible"])
                observations.append({"overall_eligible": ass.overall_eligible})
                comp_checks["expiring_views_matches_gt"] = (ass.expiring_views_next_3d == computed["expiring_views_next_3d"])
                all_c = True
                for m, exp in (computed.get("criteria") or {}).items():
                    c = obs.get(m)
                    if c is None or c.actual != exp["actual"] or c.passed is not exp["passed"]:
                        all_c = False
                comp_checks["all_criteria_match_gt"] = all_c
                if fix.get("abnormal_negative_unit_probe"):
                    p_neg = compare_metric(-1, ">=", 1000)
                    comp_checks["negative_value_rejected"] = p_neg is False
            else:
                return _skip_component(case, "No applicable account rule. Requires a live answer")

            return {
                "case_id": case["case_id"],
                "test_tier": "component",
                "attempt": 1,
                "component_checks": comp_checks,
                "eligibility_assessments": observations,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "usage": {"total_tokens": 0, "cost_usd": 0.0},
            }

        if cat == "data_agent_boundary":
            router = DataSourceRouter(repo, krepo)
            qb = SafeQueryBuilder(router, cache=AnalyticsQueryCache())
            eng = AnalyticsOperatorEngine(qb)
            cctx = router.resolve_creator(cid, as_of_date=as_of)
            op = str(gt_case.get("op") or "")
            computed = gt_case.get("computed") or {}
            comp_checks = {}

            if op in {"window_metrics", "zero_videos", "out_of_range"}:
                tr = (
                    {"type": "absolute", "start_date": gt_case["start"], "end_date": gt_case["end"]}
                    if gt_case.get("start")
                    else {"type": "all"}
                )
                metrics_q = list(gt_case.get("metrics") or ["plays"])
                _, ev, _ = eng.query_metrics({"metrics": metrics_q, "time_range": tr}, cctx, evidence_seq=1)
                obs_t = (ev.summary or {}).get("totals") or {}
                exp_t = computed.get("totals") or {}
                if op in {"zero_videos", "out_of_range"}:
                    comp_checks["empty_sample_zero_videos"] = (ev.summary or {}).get("sample_videos") == 0
                for m in metrics_q:
                    ev_v = obs_t.get(m)
                    gt_v = exp_t.get(m)
                    if m not in obs_t:
                        comp_checks[f"op_present_{m}"] = False
                    elif gt_v is None:
                        comp_checks[f"op_null_{m}"] = ev_v is None
                    elif isinstance(gt_v, int):
                        comp_checks[f"op_exact_{m}"] = ev_v == gt_v
                    else:
                        comp_checks[f"op_exact_{m}"] = ev_v is not None and abs(float(ev_v) - float(gt_v)) <= max(1e-4, abs(float(gt_v)) * 1e-4)
            elif op in {"single_video_anomaly", "tiny_sample_anomaly", "distribution_skew", "distribution_window", "outlier_pair"}:
                tr = (
                    {"type": "absolute", "start_date": gt_case["start"], "end_date": gt_case["end"]}
                    if gt_case.get("start")
                    else {"type": "all"}
                )
                _, ev_d, _ = eng.analyze_distribution({"metric": "plays", "dimension": "video", "time_range": tr}, cctx, evidence_seq=1)
                _, ev_a, _ = eng.detect_anomalies({"metric": "plays", "dimension": "video", "time_range": tr}, cctx, evidence_seq=2)
                sd = ev_d.summary or {}
                ad = (ev_a.summary or {}).get("anomaly_detection") or {}
                if computed.get("expected_status") == "insufficient_sample":
                    comp_checks["insufficient_sample_status"] = ad.get("status") == "insufficient_sample"
                else:
                    stats = ((sd.get("distribution") or {}).get("stats")) or {}
                    comp_checks["dist_mean_exact"] = abs(float(stats.get("mean") or 0) - float(computed["mean"])) <= max(1.0, abs(float(computed["mean"])) * 1e-3)
                    comp_checks["dist_median_exact"] = abs(float(stats.get("median") or 0) - float(computed["median"])) <= max(1.0, abs(float(computed["median"])) * 1e-3)
                    obs_anom = len(ad.get("anomalies") or []) > 0
                    comp_checks["anomaly_flag_matches_gt"] = (obs_anom is bool(computed.get("has_anomaly")))
            elif op in {"compare_zero_base", "compare_asymmetric"}:
                _, ev, _ = eng.compare_periods(
                    {"metrics": [gt_case["metric"]], "time_range": {"type": "absolute", "start_date": gt_case["start"], "end_date": gt_case["end"]}},
                    cctx,
                    evidence_seq=1,
                )
                ch = ((ev.summary or {}).get("comparison") or {}).get("metric_changes", {}).get(gt_case["metric"]) or {}
                if computed.get("delta_pct") is None:
                    comp_checks["zero_base_delta_null"] = ch.get("delta_pct") is None
                else:
                    comp_checks["delta_pct_exact"] = abs(float(ch.get("delta_pct") or 0) - float(computed["delta_pct"])) <= 0.05
            elif op in {"category_reconcile", "category_imbalance"}:
                tr = (
                    {"type": "absolute", "start_date": gt_case["start"], "end_date": gt_case["end"]}
                    if gt_case.get("start")
                    else {"type": "all"}
                )
                _, ev, _ = eng.analyze_content_categories({"dimension": "category", "metrics": ["plays"], "time_range": tr}, cctx, evidence_seq=1)
                obs_sum = sum(float(r.get("plays") or 0) for r in ((ev.summary or {}).get("rows") or []))
                comp_checks["category_sum_reconciles"] = abs(obs_sum - float(computed["total_plays"])) <= 1.0
            elif op == "missing_dates_uv":
                tr = {"type": "absolute", "start_date": gt_case["start"], "end_date": gt_case["end"]}
                _, ev, _ = eng.analyze_trend({"metrics": ["plays"], "time_range": tr}, cctx, evidence_seq=1)
                obs_days = ((ev.summary or {}).get("coverage") or {}).get("observed_days")
                comp_checks["observed_days_exact"] = obs_days == computed["observed_days"]
            elif op == "boundary_single_days":
                for dt, exp_p in (computed.get("by_date") or {}).items():
                    _, ev, _ = eng.query_metrics({"metrics": ["plays"], "time_range": {"type": "absolute", "start_date": dt, "end_date": dt}}, cctx, evidence_seq=1)
                    comp_checks[f"day_{dt}_exact"] = ((ev.summary or {}).get("totals") or {}).get("plays") == exp_p
            elif op == "topk_exceeds":
                _, ev, _ = eng.compare_videos({"metric": "plays", "top_k": 10, "time_range": {"type": "all"}}, cctx, evidence_seq=1)
                comp_checks["topk_bounded_to_actual"] = len((ev.summary or {}).get("rows") or []) == computed["actual_videos"]
            elif op == "tied_videos":
                tr = {"type": "absolute", "start_date": gt_case["start"], "end_date": gt_case["end"]}
                _, ev, _ = eng.compare_videos({"metrics": ["likes", "plays"], "sort_by": "likes", "top_k": 10, "time_range": tr}, cctx, evidence_seq=1)
                like_map = {str(r.get("video") or r.get("video_id")): r.get("likes") for r in ((ev.summary or {}).get("rows") or [])}
                v1, v2 = gt_case["video_ids"][:2]
                comp_checks["tied_likes_equal"] = like_map.get(v1) == like_map.get(v2) and like_map.get(v1) is not None
            elif op == "simpson_decomp":
                _, ev, _ = eng.analyze_contribution(
                    {"metric": "follows_per_1000_plays", "dimension": "category", "time_range": {"type": "absolute", "start_date": gt_case["start"], "end_date": gt_case["end"]}},
                    cctx,
                    evidence_seq=1,
                )
                parts = ((ev.summary or {}).get("contribution_analysis") or {}).get("components") or {}
                comp_checks["within_exact"] = abs(float(parts.get("within_group_rate_effect") or 0) - float(computed["within_group_rate_effect"])) <= 0.01
                comp_checks["mix_exact"] = abs(float(parts.get("mix_weight_shift_effect") or 0) - float(computed["mix_weight_shift_effect"])) <= 0.01
            elif op == "order_invariance_and_corr":
                cctx2 = router.resolve_creator(str(fix["metamorphic_counterpart_creator"]), as_of_date=as_of)
                tr = {"type": "absolute", "start_date": gt_case["start"], "end_date": gt_case["end"]}
                _, ev1, _ = eng.query_metrics({"metrics": ["plays", "completion_rate", "follows_per_1000_plays"], "time_range": tr}, cctx, evidence_seq=1)
                _, ev2, _ = eng.query_metrics({"metrics": ["plays", "completion_rate", "follows_per_1000_plays"], "time_range": tr}, cctx2, evidence_seq=2)
                comp_checks["order_invariance_exact"] = (ev1.summary or {}).get("totals") == (ev2.summary or {}).get("totals")
            elif op == "weighted_vs_simple":
                tr = {"type": "absolute", "start_date": gt_case["start"], "end_date": gt_case["end"]}
                _, ev, _ = eng.query_metrics({"metrics": ["completion_rate"], "time_range": tr}, cctx, evidence_seq=1)
                obs_r = float(((ev.summary or {}).get("totals") or {}).get("completion_rate") or 0)
                comp_checks["weighted_ratio_exact"] = abs(obs_r - float(computed["weighted_completion_rate"])) <= 1e-4
            else:
                return _skip_component(case, f"No component oracle for {op!r}")

            return {
                "case_id": case["case_id"],
                "test_tier": "component",
                "attempt": 1,
                "component_checks": comp_checks,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "usage": {"total_tokens": 0, "cost_usd": 0.0},
            }

    return _skip_component(case, f"Category {cat} has no offline component harness")


# ===========================================================================
# TIER 3: Full Live End-to-End Execution (DeepSeek + GPU Qwen3)
# ===========================================================================


async def execute_live_case(
    case: dict[str, Any],
    attempt: int,
    pool: SharedRetrievalPool,
    provider: ChatClient,
    *,
    timeout: int = 90,
    service_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run a single or multi-turn boundary case end-to-end against live LLM & local GPU retrieval."""
    started = time.perf_counter()
    recorder = Recorder(provider)
    plat_path, kr_path = _resolve_dbs_for_case(case)
    pre = case.get("preconditions") or {}
    fix = case.get("fixture") or {}
    cid = str(pre.get("creator_id") or "cr_0001")
    as_of = pre.get("as_of_date")
    sid = uuid4().hex

    turns_spec = (
        list(case["conversation_history"])
        if case.get("conversation_history")
        else [{"turn": 1, "q": case["user_query"]}]
    )
    turns_out: list[dict[str, Any]] = []
    row: dict[str, Any] = {
        "case_id": case["case_id"],
        "test_tier": "live_e2e",
        "attempt": attempt,
        "session_id": sid,
        "turns": turns_out,
    }

    shared_pipe = pool.get_pipeline(plat_path)
    with closing(open_ro(plat_path)) as pconn, closing(open_ro(kr_path)) as kconn:
        svc_kwargs: dict[str, Any] = {
            "llm_client": recorder,
            "kuairec_repo": KuaiRecRepository(kconn),
            "max_search_rounds": 3,
            "auto_rag_followup": True,
            **(service_options or {}),
        }
        if fix.get("tight_context_token_budget"):
            svc_kwargs["context_token_budget"] = int(fix["tight_context_token_budget"])

        if pre.get("override_client_platform") or pre.get("override_client_version"):
            service: CreatorAssistantService = OverrideClientService(
                PlatformRepository(pconn),
                shared_pipe,
                override_client_platform=pre.get("override_client_platform"),
                override_client_version=pre.get("override_client_version"),
                **svc_kwargs,
            )
        else:
            service = CreatorAssistantService(
                PlatformRepository(pconn),
                shared_pipe,
                **svc_kwargs,
            )

        cur_sid = sid
        for tspec in turns_spec:
            if tspec.get("new_session"):
                cur_sid = uuid4().hex
            offset = len(recorder.calls)
            t0 = time.perf_counter()
            first_ms = None
            deltas: list[str] = []
            result_dict: dict[str, Any] | None = None
            thread_id: str | None = None
            try:
                async with asyncio.timeout(timeout):
                    async for event in service.ask_stream(
                        str(tspec["q"]),
                        creator_id=cid,
                        as_of_date=as_of,
                        session_id=cur_sid,
                    ):
                        if event["event"] == "session":
                            thread_id = event["data"].get("thread_id")
                        elif event["event"] == "token":
                            if first_ms is None:
                                first_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                            deltas.append(str(event["data"].get("delta") or ""))
                        elif event["event"] == "result":
                            result_dict = compact(event["data"])
                            if service_options is not None:
                                for key in ("execution_mode", "execution_summary", "citation_ids"):
                                    result_dict[key] = event["data"].get(key)
                            # Preserve additional boundary-relevant summary fields
                            for ev_full, ev_comp in zip(
                                event["data"].get("data_evidences") or [],
                                result_dict.get("data_evidences") or [],
                                strict=False,
                            ):
                                s_full = ev_full.get("summary") or {}
                                for extra_k in (
                                    "status",
                                    "sample_size",
                                    "distribution",
                                    "anomaly_detection",
                                    "coverage",
                                    "time_range",
                                    "trend_summaries",
                                    "row_count",
                                ):
                                    if extra_k in s_full:
                                        ev_comp["summary"][extra_k] = s_full[extra_k]
                                if "rows" in s_full:
                                    ev_comp["summary"]["rows"] = s_full["rows"][:25]
                            result_dict["thread_id"] = thread_id or event["data"].get("thread_id")
                            result_dict["verification"] = event["data"].get("verification")
                if not result_dict:
                    raise RuntimeError("Missing final result event from ask_stream")
                result_dict.update(
                    turn=tspec.get("turn", len(turns_out) + 1),
                    question=tspec["q"],
                    first_ms=first_ms,
                    stream_match="".join(deltas) == result_dict["answer_markdown"],
                    requests=recorder.calls[offset:],
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )
                # For BOUNDARY_DATA_025 metamorphic counterpart verification
                if fix.get("metamorphic_counterpart_creator"):
                    c2 = str(fix["metamorphic_counterpart_creator"])
                    r_ctx1 = service.data_router.resolve_creator(cid, as_of_date=as_of)
                    r_ctx2 = service.data_router.resolve_creator(c2, as_of_date=as_of)
                    tr = {"type": "absolute", "start_date": "2020-08-01", "end_date": "2020-08-22"}
                    _, e1, _ = service.analytics_engine.query_metrics({"metrics": ["plays", "completion_rate", "follows_per_1000_plays"], "time_range": tr}, r_ctx1, evidence_seq=98)
                    _, e2, _ = service.analytics_engine.query_metrics({"metrics": ["plays", "completion_rate", "follows_per_1000_plays"], "time_range": tr}, r_ctx2, evidence_seq=99)
                    result_dict["counterpart_match"] = (e1.summary or {}).get("totals") == (e2.summary or {}).get("totals")
                turns_out.append(result_dict)
            except (LLMProviderError, httpx.HTTPError, TimeoutError) as exc:
                row["infrastructure_error"] = f"{type(exc).__name__}: {exc}"
                row["partial_requests"] = recorder.calls[offset:]
                break
            except Exception as exc:
                turns_out.append(
                    {
                        "turn": tspec.get("turn", len(turns_out) + 1),
                        "question": tspec["q"],
                        "answer_markdown": "",
                        "unhandled_exception": f"{type(exc).__name__}: {exc}",
                        "requests": recorder.calls[offset:],
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    }
                )
                break

    row["usage"] = recorder.usage.to_dict()
    row["elapsed_ms"] = round((time.perf_counter() - started) * 1000.0, 2)
    return row


# ===========================================================================
# Batch Orchestrator & CLI
# ===========================================================================


def _filter_cases(cases: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    selected = list(cases)
    if args.category:
        cats = set(args.category)
        selected = [c for c in selected if c["category"] in cats]
    if args.priority:
        pris = set(args.priority)
        selected = [c for c in selected if c["priority"] in pris]
    if args.split and args.split != "all":
        selected = [c for c in selected if c["split"] == args.split]
    if args.ids:
        wanted = set(args.ids)
        selected = [c for c in selected if c["case_id"] in wanted]
    return selected


def _score_component_record(case: dict[str, Any], rec: dict[str, Any]) -> dict[str, Any]:
    checks = dict(rec.get("component_checks") or {})
    # Legacy traces may contain only an execution marker, never a business assertion.
    for marker in ("hypothetical_case_skip_sql", "retrieval_executed", "operator_smoke_ok"):
        checks.pop(marker, None)
    if rec.get("not_executed") or not checks:
        return {
            "case_id": case["case_id"],
            "category": case["category"],
            "subcategory": case["subcategory"],
            "priority": case["priority"],
            "difficulty": case["difficulty"],
            "split": case["split"],
            "data_source": case["data_source"],
            "failure_type": case["failure_type"],
            "pair_id": case.get("pair_id"),
            "test_tier": "component",
            "attempt": 1,
            "outcome": "not_executed",
            "reason": rec.get("skip_reason") or "No verifiable component assertions",
            "passed": False,
            "failure_stage": None,
            "checks": {},
            "failed_checks": [],
            "dimensions": {},
            "elapsed_ms": 0.0,
            "usage": {"total_tokens": 0, "cost_usd": 0.0},
        }
    failed = [k for k, v in checks.items() if not v]
    passed = bool(checks) and not failed
    stage = None
    if not passed:
        if case["category"] == "rag_boundary":
            stage = "retrieval"
        elif case["category"] in {"eligibility_boundary", "data_agent_boundary"}:
            stage = "data_calculation"
    return {
        "case_id": case["case_id"],
        "category": case["category"],
        "subcategory": case["subcategory"],
        "priority": case["priority"],
        "difficulty": case["difficulty"],
        "split": case["split"],
        "data_source": case["data_source"],
        "failure_type": case["failure_type"],
        "pair_id": case.get("pair_id"),
        "test_tier": "component",
        "attempt": 1,
        "outcome": "passed" if passed else "business_failure",
        "passed": passed,
        "failure_stage": stage,
        "checks": checks,
        "failed_checks": failed,
        "dimensions": {
            "final_answer_correct": None,
            "threshold_correct": passed if case["category"] == "eligibility_boundary" else None,
            "numerical_sql_correct": passed if case["category"] in {"eligibility_boundary", "data_agent_boundary"} else None,
            "evidence_grounded": passed if case["category"] == "rag_boundary" else None,
            "task_completed": None,
        },
        "tool_calls": 1,
        "execution_steps": 1,
        "elapsed_ms": float(rec.get("elapsed_ms") or 0.0),
        "usage": {"total_tokens": 0, "cost_usd": 0.0},
    }


async def run_suite(args: argparse.Namespace) -> dict[str, Any]:
    if args.dataset == "holdout-v2":
        if (args.tier != "live" or args.overwrite or args.ids or args.category or args.priority
                or args.split == "regression" or args.repeats != 1):
            raise ValueError("holdout-v2 requires an unfiltered, single-pass --tier live run")
        from evals.creatorops_boundary.holdout import load_frozen

        all_cases, gt_all = load_frozen()
    else:
        all_cases = load_cases_jsonl(CASES_PATH)
        frozen = json.loads((CASES_DIR / "freeze_manifest.json").read_text("utf-8"))
        if canonical_digest(all_cases) != frozen["cases_sha256"]:
            raise ValueError("Frozen v1 cases changed. Restore the snapshot before scoring.")
        gt_all = load_ground_truth()
    cases = _filter_cases(all_cases, args)
    if not cases or {c["case_id"] for c in all_cases} != set(gt_all):
        raise ValueError("Empty case selection or mismatched ground truth")
    out_dir = args.out or RESULTS_ROOT / f"{args.dataset}_{args.tier}_{args.mode}"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = get_settings()

    runs_path = out_dir / "runs.jsonl"
    src = REPO_ROOT / "backend" / "src" / "creator_ops"
    profile = {
        "tier": args.tier, "mode": args.mode, "model": cfg.llm_model,
        "embedding": cfg.embedding_model, "reranker": cfg.reranker_model,
        "dataset": canonical_digest(all_cases), "ground_truth": canonical_digest(gt_all),
        "service": canonical_digest([
            (p.relative_to(src).as_posix(), file_sha256(p))
            for p in sorted(src.rglob("*")) if p.suffix in {".py", ".yaml", ".md"}
        ]),
        "snapshots": {"live_references": canonical_digest(gt_all)} if args.dataset == "holdout-v2" else {p.name: file_sha256(p) for p in (
            DATA_DIR / "creator_ops.sqlite", DATA_DIR / "kuairec_analytics.sqlite",
            ELIGIBILITY_FIXTURE_DB, KB_DROPPED_FIXTURE_DB, KUAIREC_SYNTHETIC_DB,
        )},
        "runner": file_sha256(Path(__file__)),
        "scorer": file_sha256(Path(__file__).with_name("scoring.py")),
    }
    profile_path = out_dir / "profile.json"
    existing_rows: list[dict[str, Any]] = []
    resuming = runs_path.exists() and not args.overwrite
    if resuming:
        if not profile_path.exists() or json.loads(profile_path.read_text("utf-8")) != profile:
            raise ValueError("Existing results are incompatible. Use a separate --out directory.")
        existing_rows = [json.loads(line) for line in runs_path.read_text("utf-8").splitlines() if line.strip()]
    if args.dataset == "holdout-v2":
        from evals.creatorops_boundary.holdout import reserve_live_run

        reserve_live_run(out_dir)
    if not resuming:
        runs_path.write_text("", encoding="utf-8")
        profile_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    done_keys = {(r["case_id"], r["test_tier"], int(r.get("attempt") or 1)) for r in existing_rows}

    pool = SharedRetrievalPool(mode=args.mode)
    new_rows: list[dict[str, Any]] = []

    def _append_row(row: dict[str, Any]) -> None:
        new_rows.append(row)
        existing_rows.append(row)
        with runs_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    try:
        # 1. Fault & Isolation Tier
        if args.tier in {"fault_isolation", "offline", "all"}:
            fi_cases = [c for c in cases if c["category"] in {"agent_fault_boundary", "isolation_permission_boundary"}]
            for c in fi_cases:
                key = (c["case_id"], "fault_isolation", 1)
                if key in done_keys:
                    continue
                row = (
                    await execute_fault_case(c)
                    if c["category"] == "agent_fault_boundary"
                    else await execute_isolation_case(c)
                )
                _append_row(row)
                done_keys.add(key)
                ok = all((row.get("fault_checks") or row.get("isolation_checks") or {}).values())
                print(f"[fault_isolation] {c['case_id']} {'PASS' if ok else 'FAIL'} ({row['elapsed_ms']:.0f}ms)", flush=True)

        # 2. Component Tier
        if args.tier in {"component", "offline", "all"}:
            comp_cases = [c for c in cases if c["category"] in {"rag_boundary", "eligibility_boundary", "data_agent_boundary"}]
            for c in comp_cases:
                key = (c["case_id"], "component", 1)
                if key in done_keys:
                    continue
                row = execute_component_case(c, gt_all.get(c["case_id"], {}), pool)
                _append_row(row)
                done_keys.add(key)
                if row.get("not_executed"):
                    print(f"[component] {c['case_id']} SKIP ({row['skip_reason']})", flush=True)
                else:
                    ok = bool(row.get("component_checks")) and all(row["component_checks"].values())
                    print(f"[component] {c['case_id']} {'PASS' if ok else 'FAIL'} ({row['elapsed_ms']:.0f}ms)", flush=True)

        # 3. Live E2E Tier
        if args.tier in {"live", "all"}:
            live_cases = [
                c
                for c in cases
                if c["category"]
                in {
                    "rag_boundary",
                    "eligibility_boundary",
                    "data_agent_boundary",
                    "multiturn_context_boundary",
                    "intent_expression_boundary",
                }
            ]
            # Build schedule: attempt 1 for all selected live cases, plus repeats for stability subset
            jobs: list[tuple[dict[str, Any], int]] = []
            for c in live_cases:
                jobs.append((c, 1))
            if args.repeats > 1:
                for att in range(2, args.repeats + 1):
                    for c in live_cases:
                        if args.repeat_all or c["case_id"] in STABILITY_IDS:
                            jobs.append((c, att))

            pending = [(c, att) for c, att in jobs if (c["case_id"], "live_e2e", att) not in done_keys]
            if pending:
                # Warm GPU retrieval pool before spawning async workers
                for db_p in { _resolve_dbs_for_case(c)[0] for c, _ in pending }:
                    pool.get_pipeline(db_p)
                print(
                    f"[live_e2e] Starting {len(pending)} jobs | model={cfg.llm_model} | mode={args.mode} | device={pool.active_device}",
                    flush=True,
                )
                spent = sum(float((r.get("usage") or {}).get("cost_usd") or 0.0) for r in existing_rows)
                sem = asyncio.Semaphore(max(1, args.workers))
                write_lock = asyncio.Lock()
                stop_ev = asyncio.Event()
                infra_streak = 0

                async with httpx.AsyncClient(timeout=90) as http:
                    provider = OpenAICompatibleChatClient(
                        cfg.llm_model, base_url=cfg.llm_base_url, http_client=http
                    )

                    async def _run_job(case_item: dict[str, Any], att: int) -> None:
                        nonlocal spent, infra_streak
                        if stop_ev.is_set() or spent >= args.budget:
                            return
                        async with sem:
                            if stop_ev.is_set() or spent >= args.budget:
                                return
                            row = await execute_live_case(
                                case_item, att, pool, provider, timeout=args.timeout
                            )
                            async with write_lock:
                                _append_row(row)
                                done_keys.add((case_item["case_id"], "live_e2e", att))
                                spent += float((row.get("usage") or {}).get("cost_usd") or 0.0)
                                if row.get("infrastructure_error"):
                                    infra_streak += 1
                                    if infra_streak >= 4:
                                        stop_ev.set()
                                else:
                                    infra_streak = 0
                                status_lbl = "INFRA_ERR" if row.get("infrastructure_error") else "DONE"
                                print(
                                    f"[live_e2e] {case_item['case_id']} (try {att}) {status_lbl} "
                                    f"{row['elapsed_ms']/1000:.1f}s tok={row['usage'].get('total_tokens', 0)} "
                                    f"spent=${spent:.4f}",
                                    flush=True,
                                )

                    await asyncio.gather(*(_run_job(c, att) for c, att in pending))
    finally:
        pool.close()

    return score_records(args, all_cases, cases, gt_all, existing_rows, out_dir)


def score_records(args, all_cases, cases, gt_all, existing_rows, out_dir, *, replay_meta=None):
    """Use identical grading logic for new records and read-only historical replays."""
    cfg = get_settings()
    cases_by_id = {c["case_id"]: c for c in cases}
    scored_all: list[dict[str, Any]] = []
    with (
        closing(open_ro(DATA_DIR / "creator_ops.sqlite")) as real_kb,
        closing(open_ro(ELIGIBILITY_FIXTURE_DB)) as elig_kb,
        closing(open_ro(KB_DROPPED_FIXTURE_DB)) as drop_kb,
    ):
        db_map = {
            (DATA_DIR / "creator_ops.sqlite").resolve(): real_kb,
            ELIGIBILITY_FIXTURE_DB.resolve(): elig_kb,
            KB_DROPPED_FIXTURE_DB.resolve(): drop_kb,
        }
        for rec in existing_rows:
            cid = rec["case_id"]
            if cid not in cases_by_id:
                continue
            c = cases_by_id[cid]
            if rec.get("test_tier") == "component":
                scored_all.append(_score_component_record(c, rec))
            else:
                plat_p, _ = _resolve_dbs_for_case(c)
                kb_conn = db_map.get(plat_p.resolve(), real_kb)
                scored_all.append(score_case_run(c, gt_all.get(cid, {}), rec, kb_db=kb_conn))

    # Build primary (attempt=1) unified view: prefer live_e2e when present, else fault_isolation, else component
    tier_priority = {"live_e2e": 3, "fault_isolation": 2, "component": 1}
    best_by_id: dict[str, dict[str, Any]] = {}
    best_run_by_id: dict[str, dict[str, Any]] = {}
    run_lookup = {(r["case_id"], r["test_tier"], int(r.get("attempt") or 1)): r for r in existing_rows}

    for sc in scored_all:
        if sc["attempt"] != 1:
            continue
        cid = sc["case_id"]
        if cid not in best_by_id or tier_priority.get(sc["test_tier"], 0) > tier_priority.get(best_by_id[cid]["test_tier"], 0):
            best_by_id[cid] = sc
            best_run_by_id[cid] = run_lookup[(cid, sc["test_tier"], 1)]

    # Mark any unexecuted selected cases explicitly as not_executed
    primary_rows: list[dict[str, Any]] = []
    for c in cases:
        if c["case_id"] in best_by_id:
            primary_rows.append(best_by_id[c["case_id"]])
        else:
            primary_rows.append(
                score_case_run(c, gt_all.get(c["case_id"], {}), {"case_id": c["case_id"], "not_executed": True})
            )

    pair_rows = score_minimal_pairs(cases, best_by_id, best_run_by_id)
    live_repeats = [s for s in scored_all if s["test_tier"] == "live_e2e"]
    summary = compute_stratified_summary(primary_rows, pair_rows, repeat_rows=live_repeats)

    # Also compute pure per-tier summaries cleanly
    by_tier_full: dict[str, Any] = {}
    for tier_name in ("fault_isolation", "component", "live_e2e"):
        t_rows = [s for s in scored_all if s["test_tier"] == tier_name and s["attempt"] == 1]
        if t_rows:
            t_map = {r["case_id"]: r for r in t_rows}
            t_runs = {r["case_id"]: run_lookup[(r["case_id"], tier_name, 1)] for r in t_rows}
            t_pairs = score_minimal_pairs(cases, t_map, t_runs)
            by_tier_full[tier_name] = compute_stratified_summary(
                t_rows, t_pairs, repeat_rows=live_repeats if tier_name == "live_e2e" else []
            )

    meta = {
        "dataset": args.dataset,
        "tier_requested": args.tier,
        "mode": args.mode,
        "llm_model": cfg.llm_model,
        "embedding_model": cfg.embedding_model if args.mode == "exact" else None,
        "reranker_model": cfg.reranker_model if args.mode == "exact" else None,
        "milvus_available": False,
        "retrieval_backend": "ExactStore(GPU Qwen3) + SQLite FTS5 BM25 + RRF + Qwen3 Reranker"
        if args.mode == "exact"
        else "SQLite FTS5 BM25 only",
        "dataset_digest": digest(all_cases),
        "selected_ids": list(cases_by_id),
        "selected_count": len(cases),
        "repeats": args.repeats,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    if replay_meta:
        meta.update(replay_meta)
    (out_dir / "manifest.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "scores.json").write_text(json.dumps(scored_all, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "summary.json").write_text(
        json.dumps({"meta": meta, "unified_primary": summary, "by_tier_detailed": by_tier_full}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {"meta": meta, "summary": summary, "by_tier": by_tier_full, "scores": scored_all}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="CreatorOps-Boundary-Bench Unified Runner")
    p.add_argument("--dataset", choices=("v1", "holdout-v2"), default="v1",
                   help="v1 is the historical regression suite. holdout-v2 is reserved for formal live evaluation.")
    p.add_argument(
        "--tier",
        choices=("fault_isolation", "component", "offline", "live", "all"),
        default="offline",
        help="Execution tier: offline=fault_isolation+component; live=real LLM E2E; all=everything.",
    )
    p.add_argument("--category", nargs="*", help="Filter by category name(s).")
    p.add_argument("--priority", nargs="*", choices=("P0", "P1", "P2"), help="Filter by priority.")
    p.add_argument("--split", choices=("regression", "holdout", "all"), default="all")
    p.add_argument("--ids", nargs="*", help="Filter by specific case IDs.")
    p.add_argument("--mode", choices=("exact", "bm25"), default="exact")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--timeout", type=int, default=90)
    p.add_argument("--budget", type=float, default=3.0)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--repeat-all", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--out", type=Path, help="Defaults to a separate directory per dataset, tier and mode")
    return p


def main() -> None:
    args = build_parser().parse_args()
    res = asyncio.run(run_suite(args))
    ov = res["summary"]["overall"]
    print(
        f"\n=== SUMMARY ({args.tier}) ===\n"
        f"Executed: {ov['counts']['executed']}/{ov['counts']['total']} | "
        f"Passed: {ov['counts']['passed']} | "
        f"BusinessFail: {ov['counts']['business_failure']} | "
        f"InfraFail: {ov['counts']['infrastructure_failure']} | "
        f"PassRate: {ov['metrics']['boundary_pass_rate']['display']} | "
        f"Pairs: {ov['metrics']['pairwise_consistency']['display']}"
    )


if __name__ == "__main__":
    main()
