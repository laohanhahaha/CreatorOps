"""Trusted server-injected LangGraph Runtime Context schemas (never modifiable by LLM)."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from dataclasses import dataclass
from typing import Any

from creator_ops.analytics import AnalyticsOperatorEngine
from creator_ops.data_sources import DataSourceRouter
from creator_ops.memory import ContextManager, LongTermMemoryStore
from creator_ops.metrics import SafeQueryBuilder
from creator_ops.models import ChatClient
from creator_ops.observability import GraphTraceRecorder
from creator_ops.platform import PlatformRepository
from creator_ops.platform_kb import PlatformRAGPipeline
from creator_ops.rag.pipeline import RAGPipeline
from creator_ops.skills import SkillRegistry


@dataclass(frozen=True, slots=True)
class StudioRuntimeContext:
    """Server-trusted context injected via LangGraph `context_schema` for Studio Supervisor & Agents."""

    creator_id: str
    creator_name: str
    client_platform: str
    client_version: str
    user_role: str
    as_of_date: str
    repo: PlatformRepository
    pipeline: PlatformRAGPipeline
    llm: ChatClient
    skills: SkillRegistry
    tracer: GraphTraceRecorder
    context_manager: ContextManager
    db_lock: threading.RLock | None = None
    # Multi-Agent registry, long-term memory, and request identity
    agent_registry: Any | None = None
    long_term_memory: LongTermMemoryStore | None = None
    request_id: str = ""
    session_id: str | None = None
    user_id: str = ""
    # Data Agent runtime dependencies & server-trusted source identity
    data_router: DataSourceRouter | None = None
    query_builder: SafeQueryBuilder | None = None
    analytics_engine: AnalyticsOperatorEngine | None = None
    video_retriever: Any | None = None
    data_source: str = "platform_simulated"
    data_version: str = "platform_sim_v1"
    author_id: int | None = None
    is_historical_dataset: bool = False
    data_date_min: str | None = None
    data_date_max: str | None = None
    sample_scope_note: str = ""
    # Budgets, concurrency, and behavior flags
    max_search_rounds: int = 3
    max_tool_calls: int = 20
    max_turns: int = 12
    max_correction_attempts: int = 3
    max_analysis_steps: int = 8
    max_plan_rounds: int = 3
    max_delegation_depth: int = 2
    max_parallel_workers: int = 4
    worker_timeout_sec: float = 45.0
    max_token_budget: int = 120_000
    auto_rag_followup: bool = True
    enable_llm_query_planner: bool = False
    enable_llm_evidence_judge: bool = False
    enable_llm_data_planner: bool = False
    enable_llm_reflection: bool = False
    enable_long_term_memory: bool = True
    cancel_event: asyncio.Event | None = None
    thread_id: str | None = None
    kb_stale: bool = False
    data_stale: bool = False


@dataclass(frozen=True, slots=True)
class CommentRuntimeContext:
    """Server-trusted context injected via LangGraph `context_schema` for Comment Triage."""

    comment_id: str
    video_id: str | None
    persist: bool
    conn: sqlite3.Connection
    pipeline: RAGPipeline
    llm: ChatClient
    skills: SkillRegistry
    tracer: GraphTraceRecorder
    db_lock: threading.RLock | None = None
    max_search_rounds: int = 2
    max_turns: int = 8
    max_correction_attempts: int = 3
    cancel_event: asyncio.Event | None = None
