"""Compiled Main Supervisor Orchestrator Graph and CreatorAssistantService facade."""

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from langgraph.errors import NodeCancelledError
from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy

from creator_ops.agents import AgentRegistry, build_default_agent_registry
from creator_ops.agents.orchestrator import aggregate_workers_node, execute_worker_node
from creator_ops.analytics import AnalyticsOperatorEngine
from creator_ops.data_sources import DataSourceRouter, KuaiRecRepository
from creator_ops.memory import ContextManager, LongTermMemoryStore, TenantScopedCheckpointer
from creator_ops.metrics import AnalyticsQueryCache, SafeQueryBuilder
from creator_ops.models import (
    ChatClient,
    ModelSpec,
    OpenAICompatibleChatClient,
    TransientLLMError,
    resolve_model_spec,
)
from creator_ops.nodes.studio_nodes import (
    SUPERVISOR_MAX_ATTEMPTS,
    agent_reason_node,
    dispatch_tools_node,
    finalize_answer_node,
    prepare_context_node,
    run_verification_subgraph_node,
    safe_fallback_node,
)
from creator_ops.observability import GraphTraceRecorder
from creator_ops.platform import PlatformRepository
from creator_ops.platform_kb import PlatformRAGPipeline
from creator_ops.skills import PLATFORM_SKILLS_DIR, discover_platform_skills
from creator_ops.state import (
    AssistantIntent,
    AssistantQueryResult,
    AssistantTokenUsage,
    StudioGraphState,
    StudioRuntimeContext,
)


def build_studio_graph(*, checkpointer: Any = None) -> Any:
    """
    Compile the native LangGraph StateGraph orchestrating CreatorOps Supervisor + Agents as Tools:
      START -> prepare_context -> agent_reason
      agent_reason -> dispatch_tools | run_verification_subgraph | safe_fallback
      dispatch_tools --(Send fan-out)--> execute_worker --(Reducer fan-in)--> aggregate_workers -> agent_reason | dispatch_tools
      run_verification_subgraph -> finalize_answer | agent_reason | dispatch_tools | safe_fallback
      safe_fallback -> finalize_answer -> END
    """
    llm_retry = RetryPolicy(
        max_attempts=SUPERVISOR_MAX_ATTEMPTS,
        initial_interval=0.5,
        backoff_factor=2.0,
        max_interval=10.0,
        jitter=True,
        retry_on=(TransientLLMError,),
    )
    builder = StateGraph(StudioGraphState, context_schema=StudioRuntimeContext)
    builder.add_node("prepare_context", prepare_context_node)
    builder.add_node("agent_reason", agent_reason_node, retry_policy=llm_retry)
    builder.add_node("dispatch_tools", dispatch_tools_node)
    builder.add_node("execute_worker", execute_worker_node)
    builder.add_node("aggregate_workers", aggregate_workers_node)
    builder.add_node("run_verification_subgraph", run_verification_subgraph_node)
    builder.add_node("safe_fallback", safe_fallback_node)
    builder.add_node("finalize_answer", finalize_answer_node)

    builder.add_edge(START, "prepare_context")
    builder.add_edge("prepare_context", "agent_reason")
    builder.add_edge("execute_worker", "aggregate_workers")
    builder.add_edge("safe_fallback", "finalize_answer")
    builder.add_edge("finalize_answer", END)
    return builder.compile(checkpointer=checkpointer, name="creator_ops_studio_graph")


class CreatorAssistantService:
    """Unified LangGraph Supervisor service powering `/api/assistant/ask` and `/api/assistant/stream`."""

    def __init__(
        self,
        repo: PlatformRepository,
        pipeline: PlatformRAGPipeline,
        *,
        model: ModelSpec | str = "deepseek/deepseek-chat",
        base_url: str | None = None,
        api_key: str | None = None,
        llm_client: ChatClient | None = None,
        skills_dir: Path = PLATFORM_SKILLS_DIR,
        max_search_rounds: int = 3,
        max_tool_calls: int = 20,
        max_turns: int = 12,
        max_correction_attempts: int = 3,
        auto_rag_followup: bool = True,
        enable_llm_query_planner: bool = False,
        enable_llm_evidence_judge: bool = False,
        context_token_budget: int = 96_000,
        tool_preview_max_tokens: int = 8_192,
        checkpointer: TenantScopedCheckpointer | None = None,
        db_lock: Any = None,
        kuairec_repo: KuaiRecRepository | None = None,
        video_retriever: Any | None = None,
        max_analysis_steps: int = 8,
        enable_llm_data_planner: bool = False,
        enable_llm_reflection: bool = False,
        enable_long_term_memory: bool = True,
        max_parallel_workers: int = 4,
        max_delegation_depth: int = 2,
        worker_timeout_sec: float = 45.0,
        agent_registry: AgentRegistry | None = None,
        long_term_memory: LongTermMemoryStore | None = None,
    ) -> None:
        self.repo = repo
        self.pipeline = pipeline
        self.kuairec_repo = kuairec_repo
        self.data_router = DataSourceRouter(repo, kuairec_repo)
        self.analytics_cache = AnalyticsQueryCache()
        self.query_builder = SafeQueryBuilder(self.data_router, cache=self.analytics_cache)
        self.analytics_engine = AnalyticsOperatorEngine(self.query_builder)
        self.video_retriever = video_retriever
        self.agent_registry = agent_registry or build_default_agent_registry()
        self.db_lock = db_lock if db_lock is not None else threading.RLock()
        self.enable_long_term_memory = enable_long_term_memory
        self.long_term_memory: LongTermMemoryStore | None = long_term_memory
        if self.long_term_memory is None and enable_long_term_memory:
            try:
                self.long_term_memory = LongTermMemoryStore(repo.conn, db_lock=self.db_lock)
            except Exception:
                self.long_term_memory = None
        self.model = resolve_model_spec(model, base_url=base_url)
        self.llm: ChatClient = llm_client or OpenAICompatibleChatClient(
            self.model, api_key=api_key
        )
        self.skills_dir = skills_dir
        self.skills = discover_platform_skills(skills_dir)
        self.max_search_rounds = max_search_rounds
        self.max_tool_calls = max_tool_calls
        self.max_turns = max_turns
        self.max_correction_attempts = max_correction_attempts
        self.max_analysis_steps = max_analysis_steps
        self.max_parallel_workers = max_parallel_workers
        self.max_delegation_depth = max_delegation_depth
        self.worker_timeout_sec = worker_timeout_sec
        self.auto_rag_followup = auto_rag_followup
        self.enable_llm_query_planner = enable_llm_query_planner
        self.enable_llm_evidence_judge = enable_llm_evidence_judge
        self.enable_llm_data_planner = enable_llm_data_planner
        self.enable_llm_reflection = enable_llm_reflection
        self.context_manager = ContextManager(
            context_token_budget=context_token_budget,
            tool_preview_max_tokens=tool_preview_max_tokens,
        )
        self.checkpointer = checkpointer or TenantScopedCheckpointer()
        self.graph = build_studio_graph(checkpointer=self.checkpointer.saver)
        self._recent_traces: deque[dict[str, Any]] = deque(maxlen=100)

    def recent_traces(self, *, limit: int = 20, creator_id: str | None = None) -> list[dict[str, Any]]:
        rows = list(self._recent_traces)
        if creator_id:
            rows = [r for r in rows if r.get("creator_id") == creator_id]
        return list(reversed(rows[-max(1, min(limit, 100)) :]))

    def _prepare_runtime(
        self,
        question: str,
        *,
        creator_id: str,
        as_of_date: str | None = None,
        session_id: str | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> tuple[StudioRuntimeContext, dict[str, Any], dict[str, Any]]:
        resolved = self.data_router.resolve_creator(creator_id, as_of_date=as_of_date)
        thread_id, _ = self.checkpointer.resolve_thread_id(resolved.creator_id, session_id=session_id)

        try:
            row = self.repo.conn.execute(
                "SELECT COALESCE(SUM(kb_version), 0) AS total_ver FROM platform_kb_versions"
            ).fetchone()
            kb_ver = int(row["total_ver"]) if row else 0
        except Exception:
            kb_ver = 0
        kb_stale = self.checkpointer.is_kb_stale(thread_id, kb_ver)
        data_stale = self.checkpointer.is_data_stale(
            thread_id, resolved.data_source, resolved.data_version
        )

        request_id = f"req_{uuid.uuid4().hex[:12]}"
        tracer = GraphTraceRecorder(request_id=request_id, session_id=session_id or thread_id)
        ctx = StudioRuntimeContext(
            creator_id=resolved.creator_id,
            creator_name=resolved.display_name,
            client_platform=resolved.client_platform,
            client_version=resolved.client_version,
            user_role=resolved.user_role,
            as_of_date=resolved.reference_date,
            repo=self.repo,
            pipeline=self.pipeline,
            llm=self.llm,
            skills=self.skills,
            tracer=tracer,
            context_manager=self.context_manager,
            db_lock=self.db_lock,
            agent_registry=self.agent_registry,
            long_term_memory=self.long_term_memory,
            request_id=request_id,
            session_id=session_id,
            user_id=resolved.creator_id,
            data_router=self.data_router,
            query_builder=self.query_builder,
            analytics_engine=self.analytics_engine,
            video_retriever=self.video_retriever,
            data_source=resolved.data_source,
            data_version=resolved.data_version,
            author_id=resolved.author_id,
            is_historical_dataset=resolved.is_historical_dataset,
            data_date_min=resolved.date_min,
            data_date_max=resolved.date_max,
            sample_scope_note=resolved.sample_scope_note,
            max_search_rounds=self.max_search_rounds,
            max_tool_calls=self.max_tool_calls,
            max_turns=self.max_turns,
            max_correction_attempts=self.max_correction_attempts,
            max_analysis_steps=self.max_analysis_steps,
            max_parallel_workers=self.max_parallel_workers,
            max_delegation_depth=self.max_delegation_depth,
            worker_timeout_sec=self.worker_timeout_sec,
            auto_rag_followup=self.auto_rag_followup,
            enable_llm_query_planner=self.enable_llm_query_planner,
            enable_llm_evidence_judge=self.enable_llm_evidence_judge,
            enable_llm_data_planner=self.enable_llm_data_planner,
            enable_llm_reflection=self.enable_llm_reflection,
            enable_long_term_memory=self.enable_long_term_memory,
            cancel_event=cancel_event,
            thread_id=thread_id,
            kb_stale=kb_stale,
            data_stale=data_stale,
        )
        config: dict[str, Any] = {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": max(48, (self.max_turns + self.max_tool_calls) * 3),
        }
        initial_state: dict[str, Any] = {"question": question.strip()}
        return ctx, config, initial_state

    def _build_query_result(
        self,
        ctx: StudioRuntimeContext,
        final_state: dict[str, Any],
        *,
        t0: float,
    ) -> AssistantQueryResult:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        usage_raw = ctx.tracer.usage.to_dict()
        usage_summary = AssistantTokenUsage(
            input_tokens=int(usage_raw.get("input_tokens") or 0),
            output_tokens=int(usage_raw.get("output_tokens") or 0),
            cache_read_tokens=int(usage_raw.get("cache_read_tokens") or 0),
            cache_write_tokens=int(usage_raw.get("cache_write_tokens") or 0),
            total_tokens=int(usage_raw.get("total_tokens") or 0),
            cost_usd=round(float(usage_raw.get("cost_usd") or 0.0), 6),
        )
        final_ans = final_state.get("final_answer") or {}
        intent: AssistantIntent = final_ans.get("intent", "clarification")
        answer_md = str(final_ans.get("answer_markdown") or "")
        cids = tuple(str(c) for c in (final_ans.get("citation_ids") or []))
        eids = tuple(str(e) for e in (final_ans.get("evidence_ids") or []))
        rule_ids = tuple(str(r) for r in (final_ans.get("rule_ids") or []))
        entry_paths = tuple(str(e) for e in (final_ans.get("entry_paths") or []))
        follow_ups = tuple(str(s) for s in (final_ans.get("follow_up_suggestions") or []))

        retrieved_raw = final_state.get("retrieved_citations") or {}
        verified_citations = tuple(
            {"ref_id": ref_id, **retrieved_raw[ref_id]}
            for ref_id in cids
            if ref_id in retrieved_raw
        )

        task_results_map = dict(final_state.get("task_results") or {})
        task_results_tuple = tuple(task_results_map.values())
        exec_mode = str(final_state.get("execution_mode") or ctx.tracer.execution_mode or "direct_answer")
        ctx.tracer.execution_mode = exec_mode
        cited_all = list(dict.fromkeys([*cids, *eids]))
        exec_summary = ctx.tracer.execution_summary(
            cited_evidence_ids=cited_all,
            task_results=list(task_results_tuple),
        )
        exec_summary["latency_ms"] = elapsed_ms

        self._recent_traces.append(
            {
                "request_id": ctx.request_id,
                "creator_id": ctx.creator_id,
                "question": str(final_state.get("question") or "")[:160],
                "intent": intent,
                "execution_mode": exec_mode,
                "latency_ms": elapsed_ms,
                "used_fallback": bool(final_state.get("used_fallback", False)),
                **exec_summary,
            }
        )

        return AssistantQueryResult(
            creator_id=ctx.creator_id,
            client_platform=ctx.client_platform,
            client_version=ctx.client_version,
            user_role=ctx.user_role,
            as_of_date=ctx.as_of_date,
            question=str(final_state.get("question") or ""),
            intent=intent,
            answer_markdown=answer_md,
            citation_ids=cids,
            citations=verified_citations,
            rule_ids=rule_ids,
            entry_paths=entry_paths,
            follow_up_suggestions=follow_ups,
            eligibility_assessments=tuple(final_state.get("eligibility_assessments") or ()),
            diagnosis_reports=tuple(final_state.get("diagnosis_reports") or ()),
            charts=tuple(final_state.get("charts") or ()),
            skills_loaded=tuple(final_state.get("skills_loaded") or ()),
            resources_read=tuple(final_state.get("resources_read") or ()),
            search_rounds=int(final_state.get("search_rounds") or 0),
            hook_blocks=tuple(final_state.get("guard_events") or ()),
            retrieval_traces=tuple(final_state.get("retrieval_traces") or ()),
            tool_events=tuple(final_state.get("tool_events") or ()),
            usage=usage_summary,
            latency_ms=elapsed_ms,
            timing=ctx.tracer.timing_view(),
            used_fallback=bool(final_state.get("used_fallback", False)),
            verification=dict(final_state.get("verification_result") or {}),
            subquestion_coverage=tuple(final_state.get("subquestion_coverage") or ()),
            thread_id=ctx.thread_id,
            data_source=ctx.data_source,
            data_date_range={
                "start": ctx.data_date_min,
                "end": ctx.data_date_max,
                "reference_date": ctx.as_of_date,
                "is_historical_dataset": ctx.is_historical_dataset,
            },
            data_evidences=tuple(final_state.get("data_evidences") or ()),
            analysis_plans=tuple(final_state.get("analysis_plans") or ()),
            hypotheses=tuple(final_state.get("hypotheses") or ()),
            analysis_context=dict(final_state.get("analysis_context") or {}),
            request_id=ctx.request_id,
            execution_mode=exec_mode,
            execution_plan=final_state.get("execution_plan"),
            task_results=task_results_tuple,
            evidence_store=dict(final_state.get("evidence_store") or {}),
            handoff_events=tuple(final_state.get("handoff_queue") or ()),
            execution_summary=exec_summary,
        )

    async def ask_stream(
        self,
        question: str,
        *,
        creator_id: str,
        as_of_date: str | None = None,
        session_id: str | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Execute the Studio LangGraph workflow and yield live SSE events + verified final result."""
        t0 = time.perf_counter()
        ctx, config, initial_state = self._prepare_runtime(
            question,
            creator_id=creator_id,
            as_of_date=as_of_date,
            session_id=session_id,
            cancel_event=cancel_event,
        )
        yield {
            "event": "session",
            "data": {
                "request_id": ctx.request_id,
                "creator_id": ctx.creator_id,
                "creator_name": ctx.creator_name,
                "client_platform": ctx.client_platform,
                "client_version": ctx.client_version,
                "user_role": ctx.user_role,
                "as_of_date": ctx.as_of_date,
                "thread_id": ctx.thread_id,
                "orchestrator": "langgraph_multi_agent",
                "agents": list(self.agent_registry.names()),
                "data_source": ctx.data_source,
                "data_version": ctx.data_version,
                "is_historical_dataset": ctx.is_historical_dataset,
                "data_date_range": {"start": ctx.data_date_min, "end": ctx.data_date_max},
            },
        }

        final_state: dict[str, Any] = {}
        try:
            async for namespace, mode, payload in self.graph.astream(
                initial_state,
                config=config,
                context=ctx,
                stream_mode=["custom", "values"],
                subgraphs=True,
            ):
                if mode == "custom" and isinstance(payload, dict) and "event" in payload:
                    yield {"event": str(payload["event"]), "data": dict(payload.get("data") or {})}
                elif mode == "values" and namespace == () and isinstance(payload, dict):
                    final_state = payload
        except NodeCancelledError as exc:
            raise asyncio.CancelledError("Studio graph execution cancelled.") from exc
        finally:
            if not session_id and ctx.thread_id:
                self.checkpointer.reset_thread(ctx.thread_id)

        result = self._build_query_result(ctx, final_state, t0=t0)
        yield {"event": "result", "data": result.to_dict()}
        yield {"event": "done", "data": {}}

    async def ask(
        self,
        question: str,
        *,
        creator_id: str,
        as_of_date: str | None = None,
        session_id: str | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AssistantQueryResult:
        """Execute the exact same Studio LangGraph workflow and return the final verified result."""
        t0 = time.perf_counter()
        ctx, config, initial_state = self._prepare_runtime(
            question,
            creator_id=creator_id,
            as_of_date=as_of_date,
            session_id=session_id,
            cancel_event=cancel_event,
        )
        final_state: dict[str, Any] = {}
        try:
            async for namespace, mode, payload in self.graph.astream(
                initial_state,
                config=config,
                context=ctx,
                stream_mode=["custom", "values"],
                subgraphs=True,
            ):
                if mode == "values" and namespace == () and isinstance(payload, dict):
                    final_state = payload
        except NodeCancelledError as exc:
            raise asyncio.CancelledError("Studio graph execution cancelled.") from exc
        finally:
            if not session_id and ctx.thread_id:
                self.checkpointer.reset_thread(ctx.thread_id)
        return self._build_query_result(ctx, final_state, t0=t0)
