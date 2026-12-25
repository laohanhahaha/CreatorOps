"""FastAPI entrypoint for the Creator Operations Agentic RAG workbench."""

from __future__ import annotations

import asyncio
import importlib.metadata
import json
import os
import threading
from contextlib import asynccontextmanager
from typing import Any, Literal

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from creator_ops import __version__
from creator_ops.config import Settings, get_settings
from creator_ops.data_sources import KuaiRecRepository, open_kuairec_db
from creator_ops.db.schema import init_db
from creator_ops.domain import (
    compute_audience_retention,
    compute_content_strategy_insights,
    compute_conversion_funnel,
    compute_follower_trends,
    compute_traffic_sources,
    evaluate_eligibility,
)
from creator_ops.graphs import CreatorAgentService, CreatorAssistantService
from creator_ops.metrics import StructuredQuerySpec, get_metric_registry
from creator_ops.models import ChatClient, resolve_model_spec
from creator_ops.platform import (
    DEFAULT_CREATOR_COUNT,
    DEFAULT_RANDOM_SEED,
    DEFAULT_VIDEO_COUNT,
    DEFAULT_WINDOW_DAYS,
    PlatformRepository,
    TenantAccessError,
    seed_platform_data,
)
from creator_ops.platform_kb import (
    PlatformCategory,
    PlatformChunkFilter,
    PlatformClientFilter,
    PlatformDocInput,
    PlatformKBIndexer,
    PlatformMilvusStore,
    PlatformRAGPipeline,
    PlatformRetrievalResult,
    PlatformSourceType,
    PlatformVectorStore,
    UserRoleScope,
    seed_platform_kb,
)
from creator_ops.rag.ingestion import KnowledgeIndexer
from creator_ops.rag.models import Embedder, Qwen3Embedder, Qwen3Reranker, Reranker
from creator_ops.rag.pipeline import RAGPipeline, RetrievalConfig
from creator_ops.rag.storage import ChunkFilter, MilvusChunkStore, VectorStore
from creator_ops.rag.types import (
    DocumentInput,
    DocumentStatus,
    RetrievalResult,
    SourceType,
    VideoMeta,
)
from creator_ops.serving import (
    AsyncCommentQueue,
    BatchMode,
    CommentJobItem,
    DynamicBatchEmbedder,
    DynamicBatchReranker,
    QueueBackpressureError,
    VersionedSemanticCache,
)
from creator_ops.skills import discover_comment_skills, discover_platform_skills
from creator_ops.video_index import VideoMilvusStore, VideoSemanticRetriever, VideoVectorStore
from creator_ops.workflow import AnalyticsService, ReviewWorkflowService
from creator_ops.workflow.review_service import GapStatusKind, ReviewDecisionKind


class VideoUpsertRequest(BaseModel):
    video_id: str = Field(min_length=1, max_length=64)
    title: str = Field(min_length=1, max_length=300)
    series: str = ""
    published_at: str = ""
    software_name: str = ""
    software_version: str = ""
    summary: str = ""


class DocumentIngestRequest(BaseModel):
    doc_id: str = Field(min_length=1, max_length=128)
    video_id: str = Field(min_length=1, max_length=64)
    source_type: SourceType
    content: str = Field(min_length=1)
    title: str = ""
    status: DocumentStatus = "current"
    supersedes_doc_id: str | None = None
    authority_weight: float | None = None
    software_version: str = ""
    location_label: str | None = None
    content_format: Literal["auto", "srt", "vtt", "markdown", "text"] = "auto"
    force: bool = False


class RAGSearchRequest(BaseModel):
    query: str = Field(min_length=1)
    extra_queries: list[str] = Field(default_factory=list)
    video_id: str | None = None
    status: str | None = "current"
    source_types: list[SourceType] = Field(default_factory=list)
    software_version: str | None = None
    enable_dense: bool = True
    enable_sparse: bool = True
    enable_rerank: bool = True
    enable_governance: bool = True
    top_k: int = Field(default=5, ge=1, le=20)
    min_rerank_score: float = Field(default=0.05, ge=0.0, le=1.0)


class AgentTriageRequest(BaseModel):
    comment: str = Field(min_length=1)
    video_id: str | None = None
    comment_id: str | None = None
    persist: bool = True


class ReviewDecisionRequest(BaseModel):
    decision: ReviewDecisionKind
    final_text: str | None = None
    promote_to_kb: bool = False
    supersedes_doc_id: str | None = None
    qa_title: str | None = None


class ErrataPublishRequest(BaseModel):
    video_id: str = Field(min_length=1, max_length=64)
    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1)
    doc_id: str | None = None
    supersedes_doc_id: str | None = None
    software_version: str = ""


class GapStatusRequest(BaseModel):
    status: GapStatusKind


class TopicReportRequest(BaseModel):
    use_llm: bool = True


class BatchCommentInput(BaseModel):
    comment: str = Field(min_length=1)
    video_id: str | None = None
    comment_id: str | None = None


class BatchTriageRequest(BaseModel):
    items: list[BatchCommentInput] = Field(min_length=1, max_length=500)
    mode: BatchMode = "rag_fast"


class PlatformSeedRequest(BaseModel):
    reset: bool = False
    seed: int = DEFAULT_RANDOM_SEED
    creators: int = Field(default=DEFAULT_CREATOR_COUNT, ge=10, le=500)
    videos: int = Field(default=DEFAULT_VIDEO_COUNT, ge=100, le=20000)
    days: int = Field(default=DEFAULT_WINDOW_DAYS, ge=30, le=365)


class PlatformKBDocRequest(BaseModel):
    doc_id: str = Field(min_length=1, max_length=128)
    category: PlatformCategory
    source_type: PlatformSourceType
    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1)
    status: DocumentStatus = "current"
    supersedes_doc_id: str | None = None
    authority_weight: float | None = None
    client_platform: PlatformClientFilter = "all"
    min_client_version: str = ""
    max_client_version: str = ""
    user_role: UserRoleScope = "all"
    effective_from: str = "2025-01-01"
    effective_to: str = ""
    entry_path: str = ""
    deep_link: str = ""
    rule_ref: str = ""
    force: bool = False


class PlatformKBSeedRequest(BaseModel):
    reset: bool = False
    force: bool = False
    use_vectors: bool = True


class PlatformKBSearchRequest(BaseModel):
    query: str = Field(min_length=1)
    extra_queries: list[str] = Field(default_factory=list)
    category: PlatformCategory | None = None
    categories: list[PlatformCategory] = Field(default_factory=list)
    source_types: list[PlatformSourceType] = Field(default_factory=list)
    status: str | None = "current"
    client_platform: str | None = None
    client_version: str | None = None
    user_role: str | None = None
    effective_on: str | None = None
    include_superseded_for_history: bool = False
    creator_id: str | None = None
    enable_dense: bool = True
    enable_sparse: bool = True
    enable_rerank: bool = True
    enable_governance: bool = True
    use_cache: bool = True
    top_k: int = Field(default=5, ge=1, le=20)
    min_rerank_score: float = Field(default=0.05, ge=0.0, le=1.0)


class AssistantAskRequest(BaseModel):
    creator_id: str = Field(min_length=1, max_length=64)
    question: str = Field(min_length=1, max_length=2000)
    as_of_date: str | None = None
    session_id: str | None = Field(default=None, max_length=128)


class DataAgentQueryRequest(BaseModel):
    creator_id: str = Field(min_length=1, max_length=64)
    query: StructuredQuerySpec


def _detect_gpu() -> dict[str, Any]:
    try:
        import torch

        available = bool(torch.cuda.is_available())
        return {
            "torch_version": torch.__version__,
            "cuda_available": available,
            "device_name": torch.cuda.get_device_name(0) if available else None,
        }
    except Exception as exc:
        return {"torch_version": None, "cuda_available": False, "error": str(exc)}


def _detect_orchestrator_and_llm(settings: Settings) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        lg_ver = importlib.metadata.version("langgraph")
        orch: dict[str, Any] = {"framework": "langgraph", "version": lg_ver, "available": True}
    except Exception as exc:
        orch = {"framework": "langgraph", "available": False, "error": str(exc)}
    try:
        spec = resolve_model_spec(settings.llm_model, base_url=settings.llm_base_url)
        llm_info: dict[str, Any] = {
            "available": bool(settings.provider_key(spec.api_key_env)),
            "model": spec.key,
            "provider": spec.provider,
            "base_url": spec.base_url,
            "deepseek_key_configured": bool(settings.provider_key("DEEPSEEK_API_KEY")),
        }
    except Exception as exc:
        llm_info = {"available": False, "error": str(exc)}
    return orch, llm_info


def create_app(
    settings: Settings | None = None,
    *,
    vector_store: VectorStore | None = None,
    platform_vector_store: PlatformVectorStore | None = None,
    video_vector_store: VideoVectorStore | None = None,
    kuairec_repo: KuaiRecRepository | None = None,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    llm_client: ChatClient | None = None,
    llm_model_override: str | None = None,
    enable_dynamic_batching: bool = True,
    enable_semantic_cache: bool = True,
    max_queue_size: int = 32,
) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        conn = init_db(cfg.resolved_sqlite_path())
        db_lock = threading.RLock()
        owns_milvus = vector_store is None
        store: VectorStore = vector_store or MilvusChunkStore(
            uri=cfg.milvus_uri,
            collection_name=cfg.milvus_collection,
            dim=cfg.embedding_dim,
            token=cfg.milvus_token,
        )
        owns_platform_milvus = platform_vector_store is None
        p_store: PlatformVectorStore = platform_vector_store or PlatformMilvusStore(
            uri=cfg.milvus_uri,
            collection_name=cfg.platform_milvus_collection,
            dim=cfg.embedding_dim,
            token=cfg.milvus_token,
        )
        hf_endpoint = cfg.hf_endpoint or os.environ.get("HF_ENDPOINT") or "https://hf-mirror.com"
        raw_emb: Embedder = embedder or Qwen3Embedder(
            cfg.embedding_model,
            dim=cfg.embedding_dim,
            device=cfg.model_device,
            dtype=cfg.model_dtype,
            max_length=cfg.embedding_max_length,
            hf_endpoint=hf_endpoint,
        )
        raw_rr: Reranker = reranker or Qwen3Reranker(
            cfg.reranker_model,
            device=cfg.model_device,
            dtype=cfg.model_dtype,
            max_length=cfg.reranker_max_length,
            hf_endpoint=hf_endpoint,
        )

        batch_emb: DynamicBatchEmbedder | None = None
        batch_rr: DynamicBatchReranker | None = None
        if enable_dynamic_batching:
            batch_emb = DynamicBatchEmbedder(raw_emb, max_batch_size=32, max_wait_ms=10.0)
            batch_rr = DynamicBatchReranker(raw_rr, max_batch_pairs=32, max_wait_ms=12.0)
            active_emb: Embedder = batch_emb
            active_rr: Reranker = batch_rr
        else:
            active_emb = raw_emb
            active_rr = raw_rr

        sem_cache: VersionedSemanticCache[RetrievalResult] | None = (
            VersionedSemanticCache(similarity_threshold=0.92, max_entries=2000)
            if enable_semantic_cache
            else None
        )
        p_sem_cache: VersionedSemanticCache[PlatformRetrievalResult] | None = (
            VersionedSemanticCache(similarity_threshold=0.92, max_entries=2000)
            if enable_semantic_cache
            else None
        )

        app.state.settings = cfg
        app.state.db = conn
        app.state.db_lock = db_lock
        app.state.vector_store = store
        app.state.embedder = active_emb
        app.state.reranker = active_rr
        app.state.batch_embedder = batch_emb
        app.state.batch_reranker = batch_rr
        app.state.semantic_cache = sem_cache
        app.state.indexer = KnowledgeIndexer(conn, vector_store=store, embedder=active_emb)
        pipeline = RAGPipeline(
            conn,
            vector_store=store,
            embedder=active_emb,
            reranker=active_rr,
            semantic_cache=sem_cache,
            db_lock=db_lock,
        )
        app.state.pipeline = pipeline
        active_model = resolve_model_spec(llm_model_override or cfg.llm_model)
        provider_key = cfg.provider_key(active_model.api_key_env)
        agent_service = CreatorAgentService(
            conn,
            pipeline,
            model=llm_model_override or cfg.llm_model,
            base_url=None if llm_model_override else cfg.llm_base_url,
            api_key=provider_key,
            llm_client=llm_client,
            db_lock=db_lock,
        )
        app.state.agent_service = agent_service
        app.state.review_service = ReviewWorkflowService(conn, app.state.indexer)
        app.state.analytics_service = AnalyticsService(
            conn,
            model=llm_model_override or cfg.llm_model,
            base_url=None if llm_model_override else cfg.llm_base_url,
            api_key=provider_key,
            llm_client=llm_client,
        )
        app.state.platform_repo = PlatformRepository(conn)
        app.state.platform_vector_store = p_store
        app.state.platform_kb_cache = p_sem_cache
        app.state.platform_kb_indexer = PlatformKBIndexer(
            conn,
            vector_store=p_store,
            embedder=active_emb,
        )
        p_pipeline = PlatformRAGPipeline(
            conn,
            vector_store=p_store,
            embedder=active_emb,
            reranker=active_rr,
            semantic_cache=p_sem_cache,
            db_lock=db_lock,
        )
        app.state.platform_kb_pipeline = p_pipeline

        # Optional independent KuaiRec analytics DB + isolated video semantic index (M2/M6)
        kr_conn = None
        active_kr_repo: KuaiRecRepository | None = kuairec_repo
        if active_kr_repo is None:
            kr_path = cfg.resolved_kuairec_sqlite_path()
            if kr_path.exists():
                kr_conn = open_kuairec_db(kr_path)
                active_kr_repo = KuaiRecRepository(kr_conn)
        owns_video_milvus = video_vector_store is None and active_kr_repo is not None
        active_video_store: VideoVectorStore | None = video_vector_store
        if active_video_store is None and active_kr_repo is not None:
            active_video_store = VideoMilvusStore(
                uri=cfg.milvus_uri,
                collection_name=cfg.video_milvus_collection,
                dim=cfg.embedding_dim,
                token=cfg.milvus_token,
            )
        active_video_retriever = (
            VideoSemanticRetriever(
                active_kr_repo,
                vector_store=active_video_store,
                embedder=active_emb,
                reranker=active_rr,
            )
            if active_kr_repo is not None and active_kr_repo.is_ready()
            else None
        )
        app.state.kuairec_repo = active_kr_repo
        app.state.video_vector_store = active_video_store
        app.state.video_retriever = active_video_retriever

        app.state.assistant_service = CreatorAssistantService(
            app.state.platform_repo,
            p_pipeline,
            model=llm_model_override or cfg.llm_model,
            base_url=None if llm_model_override else cfg.llm_base_url,
            api_key=provider_key,
            llm_client=llm_client,
            max_search_rounds=cfg.max_search_rounds,
            max_tool_calls=cfg.max_tool_calls,
            max_turns=cfg.max_turns,
            max_correction_attempts=cfg.max_correction_attempts,
            max_analysis_steps=cfg.max_analysis_steps,
            max_parallel_workers=cfg.max_parallel_workers,
            max_delegation_depth=cfg.max_delegation_depth,
            worker_timeout_sec=cfg.worker_timeout_sec,
            auto_rag_followup=cfg.auto_rag_followup,
            enable_llm_query_planner=cfg.enable_llm_query_planner,
            enable_llm_evidence_judge=cfg.enable_llm_evidence_judge,
            enable_llm_data_planner=cfg.enable_llm_data_planner,
            enable_llm_reflection=cfg.enable_llm_reflection,
            enable_long_term_memory=cfg.enable_long_term_memory,
            context_token_budget=cfg.context_token_budget,
            db_lock=db_lock,
            kuairec_repo=active_kr_repo,
            video_retriever=active_video_retriever,
        )

        async def _process_queue_item(item: CommentJobItem, mode: BatchMode) -> dict[str, Any]:
            if mode == "agent":
                res = await agent_service.triage_comment(
                    item.comment,
                    video_id=item.video_id,
                    comment_id=item.comment_id,
                    persist=True,
                )
                return res.to_dict()
            rag_res = await asyncio.to_thread(
                pipeline.retrieve,
                item.comment,
                chunk_filter=ChunkFilter(video_id=item.video_id, status="current"),
            )
            return rag_res.to_dict()

        comment_queue = AsyncCommentQueue(
            _process_queue_item,
            max_queue_size=max_queue_size,
            item_concurrency=8,
        )
        comment_queue.start()
        app.state.comment_queue = comment_queue
        try:
            yield
        finally:
            await comment_queue.stop()
            if batch_emb is not None:
                batch_emb.close()
            if batch_rr is not None:
                batch_rr.close()
            if owns_milvus and isinstance(store, MilvusChunkStore):
                store.close()
            if owns_platform_milvus and isinstance(p_store, PlatformMilvusStore):
                p_store.close()
            if owns_video_milvus and isinstance(active_video_store, VideoMilvusStore):
                active_video_store.close()
            if kr_conn is not None:
                kr_conn.close()
            conn.close()

    app = FastAPI(
        title="Creator Ops Agentic RAG API",
        version=__version__,
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        store = app.state.vector_store
        if isinstance(store, MilvusChunkStore):
            milvus_ok, milvus_detail = store.ping(timeout=1.0)
        else:
            milvus_ok, milvus_detail = True, "custom vector store"
        orch, llm_info = _detect_orchestrator_and_llm(cfg)
        return {
            "status": "ok",
            "version": __version__,
            "sqlite": {"ok": True, "path": str(cfg.resolved_sqlite_path())},
            "milvus": {"ok": milvus_ok, "uri": cfg.milvus_uri, "detail": milvus_detail},
            "gpu": _detect_gpu(),
            "orchestrator": orch,
            "llm": llm_info,
            "models": {
                "embedding": cfg.embedding_model,
                "reranker": cfg.reranker_model,
                "embedding_dim": cfg.embedding_dim,
            },
        }

    @app.get("/api/videos")
    def list_videos() -> list[dict[str, Any]]:
        rows = app.state.db.execute(
            "SELECT video_id, title, series, published_at, software_name, software_version, summary "
            "FROM videos ORDER BY published_at DESC, video_id ASC"
        ).fetchall()
        return [dict(r) for r in rows]

    @app.post("/api/videos")
    def upsert_video(req: VideoUpsertRequest) -> dict[str, Any]:
        indexer: KnowledgeIndexer = app.state.indexer
        indexer.upsert_video(
            VideoMeta(
                video_id=req.video_id,
                title=req.title,
                series=req.series,
                published_at=req.published_at,
                software_name=req.software_name,
                software_version=req.software_version,
                summary=req.summary,
            )
        )
        return {"ok": True, "video_id": req.video_id}

    @app.get("/api/documents")
    def list_documents(video_id: str | None = None, status: str | None = None) -> list[dict[str, Any]]:
        sql = (
            "SELECT doc_id, video_id, source_type, title, status, supersedes_doc_id, "
            "authority_weight, software_version, updated_at, "
            "(SELECT COUNT(*) FROM parent_chunks p WHERE p.doc_id = knowledge_documents.doc_id) AS parent_count, "
            "(SELECT COUNT(*) FROM child_chunks c WHERE c.doc_id = knowledge_documents.doc_id) AS child_count "
            "FROM knowledge_documents WHERE 1=1 "
        )
        params: list[object] = []
        if video_id:
            sql += "AND video_id = ? "
            params.append(video_id)
        if status:
            sql += "AND status = ? "
            params.append(status)
        sql += "ORDER BY updated_at DESC, doc_id ASC"
        rows = app.state.db.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    @app.post("/api/documents")
    def ingest_document(req: DocumentIngestRequest) -> dict[str, Any]:
        indexer: KnowledgeIndexer = app.state.indexer
        res = indexer.index_document(
            DocumentInput(
                doc_id=req.doc_id,
                video_id=req.video_id,
                source_type=req.source_type,
                content=req.content,
                title=req.title,
                status=req.status,
                supersedes_doc_id=req.supersedes_doc_id,
                authority_weight=req.authority_weight,
                software_version=req.software_version,
                location_label=req.location_label,
                content_format=req.content_format,
            ),
            force=req.force,
        )
        return {
            "doc_id": res.doc_id,
            "video_id": res.video_id,
            "indexed": res.indexed,
            "skipped_unchanged": res.skipped_unchanged,
            "parent_count": res.parent_count,
            "child_count": res.child_count,
            "superseded_doc_id": res.superseded_doc_id,
        }

    @app.delete("/api/documents/{doc_id}")
    def delete_document(doc_id: str) -> dict[str, Any]:
        indexer: KnowledgeIndexer = app.state.indexer
        if not indexer.delete_document(doc_id):
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
        return {"ok": True, "doc_id": doc_id}

    @app.post("/api/rag/search")
    def rag_search(req: RAGSearchRequest) -> dict[str, Any]:
        pipeline: RAGPipeline = app.state.pipeline
        chunk_filter = ChunkFilter(
            video_id=req.video_id,
            status=req.status,
            source_types=tuple(req.source_types),
            software_version=req.software_version,
        )
        cfg = RetrievalConfig(
            enable_dense=req.enable_dense,
            enable_sparse=req.enable_sparse,
            enable_rerank=req.enable_rerank,
            enable_governance=req.enable_governance,
            final_top_k=req.top_k,
            min_rerank_score=req.min_rerank_score,
        )
        result = pipeline.retrieve(
            req.query,
            extra_queries=req.extra_queries,
            chunk_filter=chunk_filter,
            config=cfg,
        )
        return result.to_dict()

    @app.get("/api/skills")
    def list_skills() -> list[dict[str, Any]]:
        registry = discover_comment_skills()
        return [
            {
                "name": s.name,
                "description": s.description,
                "tags": list(s.tags),
                "resources": list(s.resources),
            }
            for s in registry.list_skills()
        ]

    @app.post("/api/agent/triage")
    async def agent_triage(req: AgentTriageRequest) -> dict[str, Any]:
        service: CreatorAgentService = app.state.agent_service
        result = await service.triage_comment(
            req.comment,
            video_id=req.video_id,
            comment_id=req.comment_id,
            persist=req.persist,
        )
        return result.to_dict()

    @app.get("/api/reviews")
    def list_reviews(status: str | None = None, video_id: str | None = None) -> list[dict[str, Any]]:
        sql = (
            "SELECT r.draft_id, r.comment_id, r.video_id, c.content AS comment_text, "
            "r.action, r.draft_text, r.citations_json, r.retrieval_trace_json, "
            "r.review_status, r.final_text, r.promoted_doc_id, r.created_at, r.updated_at "
            "FROM review_drafts r LEFT JOIN comments c ON c.comment_id = r.comment_id WHERE 1=1 "
        )
        params: list[object] = []
        if status:
            sql += "AND r.review_status = ? "
            params.append(status)
        if video_id:
            sql += "AND r.video_id = ? "
            params.append(video_id)
        sql += "ORDER BY r.created_at DESC LIMIT 100"
        rows = app.state.db.execute(sql, params).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["citations"] = json.loads(item.pop("citations_json") or "[]")
            item["retrieval_traces"] = json.loads(item.pop("retrieval_trace_json") or "[]")
            out.append(item)
        return out

    @app.get("/api/gaps")
    def list_gaps(status: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT gap_id, video_id, comment_id, question, category, status, created_at FROM knowledge_gaps "
        params: list[object] = []
        if status:
            sql += "WHERE status = ? "
            params.append(status)
        sql += "ORDER BY created_at DESC LIMIT 100"
        return [dict(r) for r in app.state.db.execute(sql, params).fetchall()]

    @app.post("/api/reviews/{draft_id}/decision")
    def decide_review(draft_id: str, req: ReviewDecisionRequest) -> dict[str, Any]:
        service: ReviewWorkflowService = app.state.review_service
        try:
            res = service.decide_review(
                draft_id,
                decision=req.decision,
                final_text=req.final_text,
                promote_to_kb=req.promote_to_kb,
                supersedes_doc_id=req.supersedes_doc_id,
                qa_title=req.qa_title,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return res.to_dict()

    @app.post("/api/errata")
    def publish_errata(req: ErrataPublishRequest) -> dict[str, Any]:
        service: ReviewWorkflowService = app.state.review_service
        res = service.publish_errata(
            video_id=req.video_id,
            title=req.title,
            content=req.content,
            doc_id=req.doc_id,
            supersedes_doc_id=req.supersedes_doc_id,
            software_version=req.software_version,
        )
        return res.to_dict()

    @app.post("/api/gaps/{gap_id}/status")
    def update_gap_status(gap_id: str, req: GapStatusRequest) -> dict[str, Any]:
        service: ReviewWorkflowService = app.state.review_service
        if not service.update_gap_status(gap_id, req.status):
            raise HTTPException(status_code=404, detail=f"Knowledge gap '{gap_id}' not found.")
        return {"ok": True, "gap_id": gap_id, "status": req.status}

    @app.post("/api/demo/seed")
    def seed_demo() -> dict[str, Any]:
        service: ReviewWorkflowService = app.state.review_service
        return service.seed_demo_corpus().to_dict()

    @app.get("/api/analytics/summary")
    def analytics_summary() -> dict[str, Any]:
        service: AnalyticsService = app.state.analytics_service
        return service.get_summary()

    @app.post("/api/analytics/topic-report")
    async def analytics_topic_report(req: TopicReportRequest) -> dict[str, Any]:
        service: AnalyticsService = app.state.analytics_service
        res = await service.generate_topic_report(use_llm=req.use_llm)
        return res.to_dict()

    @app.post("/api/jobs/batch-triage")
    async def submit_batch_job(req: BatchTriageRequest) -> dict[str, Any]:
        q: AsyncCommentQueue = app.state.comment_queue
        items = [
            CommentJobItem(video_id=it.video_id, comment=it.comment, comment_id=it.comment_id)
            for it in req.items
        ]
        try:
            job = q.submit(items, mode=req.mode)
        except QueueBackpressureError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        return {
            "job_id": job.job_id,
            "status": job.status,
            "total_items": job.total_items,
            "queue_depth": q.stats()["queue_depth"],
        }

    @app.get("/api/jobs/{job_id}")
    def get_batch_job(job_id: str) -> dict[str, Any]:
        q: AsyncCommentQueue = app.state.comment_queue
        job = q.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return job.to_dict()

    @app.get("/api/serving/metrics")
    def serving_metrics() -> dict[str, Any]:
        batch_emb: DynamicBatchEmbedder | None = app.state.batch_embedder
        batch_rr: DynamicBatchReranker | None = app.state.batch_reranker
        sem_cache: VersionedSemanticCache[RetrievalResult] | None = app.state.semantic_cache
        p_sem_cache: VersionedSemanticCache[PlatformRetrievalResult] | None = app.state.platform_kb_cache
        q: AsyncCommentQueue = app.state.comment_queue
        return {
            "embedder_batching": batch_emb.stats() if batch_emb is not None else {"enabled": False},
            "reranker_batching": batch_rr.stats() if batch_rr is not None else {"enabled": False},
            "semantic_cache": sem_cache.stats() if sem_cache is not None else {"enabled": False},
            "platform_kb_cache": p_sem_cache.stats() if p_sem_cache is not None else {"enabled": False},
            "comment_queue": q.stats(),
        }

    # --- CreatorOps simulated video platform endpoints (M7) ---

    @app.get("/api/platform/summary")
    def platform_summary(include_reconciliation: bool = False) -> dict[str, Any]:
        repo: PlatformRepository = app.state.platform_repo
        with app.state.db_lock:
            return repo.get_platform_summary(include_reconciliation=include_reconciliation)

    @app.post("/api/platform/seed")
    def platform_seed(req: PlatformSeedRequest) -> dict[str, Any]:
        with app.state.db_lock:
            res = seed_platform_data(
                app.state.db,
                reset=req.reset,
                random_seed=req.seed,
                window_days=req.days,
                creator_count=req.creators,
                video_count=req.videos,
            )
        return res.to_dict()

    @app.get("/api/data-agent/summary")
    def data_agent_summary() -> dict[str, Any]:
        svc: CreatorAssistantService = app.state.assistant_service
        kr_repo: KuaiRecRepository | None = app.state.kuairec_repo
        vstore: VideoVectorStore | None = app.state.video_vector_store
        kr_summary = kr_repo.get_summary() if kr_repo is not None else {"ready": False}
        return {
            "kuairec": kr_summary,
            "video_semantic_index": {
                "collection": cfg.video_milvus_collection,
                "indexed_videos": vstore.count() if vstore is not None else 0,
            },
            "analytics_cache": svc.analytics_cache.stats(),
            "metric_registry_version": get_metric_registry().version,
        }

    @app.get("/api/data-agent/creators")
    def data_agent_list_creators(limit: int = 100) -> list[dict[str, Any]]:
        svc: CreatorAssistantService = app.state.assistant_service
        with app.state.db_lock:
            return svc.data_router.list_unified_creators(limit=limit)

    @app.get("/api/data-agent/metrics")
    def data_agent_list_metrics(source: str | None = None) -> dict[str, Any]:
        reg = get_metric_registry()
        return {
            "version": reg.version,
            "metrics": reg.list_metrics(source=source),
            "dimensions": reg.list_dimensions(source=source),
        }

    @app.post("/api/data-agent/query")
    def data_agent_query(req: DataAgentQueryRequest) -> dict[str, Any]:
        svc: CreatorAssistantService = app.state.assistant_service
        try:
            with app.state.db_lock:
                c_ctx = svc.data_router.resolve_creator(req.creator_id)
                payload, ev, charts = svc.analytics_engine.query_metrics(
                    req.query.model_dump(mode="json"), c_ctx, evidence_seq=1
                )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, PermissionError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"payload": payload, "evidence": ev.to_dict(), "charts": charts}

    @app.get("/api/platform/creators")
    def platform_list_creators(
        category: str | None = None,
        tier: str | None = None,
        search: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        repo: PlatformRepository = app.state.platform_repo
        with app.state.db_lock:
            return repo.list_creators(
                category=category,
                tier=tier,
                search=search,
                limit=limit,
                offset=offset,
            )

    @app.get("/api/platform/creators/{creator_id}")
    def platform_get_creator(creator_id: str) -> dict[str, Any]:
        repo: PlatformRepository = app.state.platform_repo
        with app.state.db_lock:
            profile = repo.get_creator_profile(creator_id)
        if profile is None:
            raise HTTPException(status_code=404, detail=f"Creator '{creator_id}' not found.")
        return profile

    @app.get("/api/platform/creators/{creator_id}/videos")
    def platform_list_creator_videos(
        creator_id: str,
        limit: int = 30,
        offset: int = 0,
        topic_cluster: str | None = None,
    ) -> list[dict[str, Any]]:
        repo: PlatformRepository = app.state.platform_repo
        with app.state.db_lock:
            if repo.get_creator_profile(creator_id) is None:
                raise HTTPException(status_code=404, detail=f"Creator '{creator_id}' not found.")
            return repo.list_creator_videos(
                creator_id,
                limit=limit,
                offset=offset,
                topic_cluster=topic_cluster,
            )

    @app.get("/api/platform/creators/{creator_id}/metrics")
    def platform_creator_metrics(
        creator_id: str,
        days: int = 90,
        end_date: str | None = None,
    ) -> list[dict[str, Any]]:
        repo: PlatformRepository = app.state.platform_repo
        with app.state.db_lock:
            if repo.get_creator_profile(creator_id) is None:
                raise HTTPException(status_code=404, detail=f"Creator '{creator_id}' not found.")
            return repo.get_creator_daily_series(creator_id, days=days, end_date=end_date)

    @app.get("/api/platform/videos/{video_id}")
    def platform_get_video(
        video_id: str,
        creator_id: str | None = None,
        baseline_limit: int = 10,
    ) -> dict[str, Any]:
        repo: PlatformRepository = app.state.platform_repo
        try:
            with app.state.db_lock:
                detail = repo.get_video_detail(
                    video_id,
                    creator_id=creator_id,
                    baseline_limit=baseline_limit,
                )
        except TenantAccessError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if detail is None:
            raise HTTPException(status_code=404, detail=f"Platform video '{video_id}' not found.")
        return detail

    @app.get("/api/platform/rules")
    def platform_list_rules(status: str | None = "current") -> list[dict[str, Any]]:
        repo: PlatformRepository = app.state.platform_repo
        resolved_status = None if status == "all" else status
        with app.state.db_lock:
            return repo.list_eligibility_rules(status=resolved_status)

    @app.get("/api/platform/scenarios")
    def platform_list_scenarios(
        scenario_type: str | None = None,
        flagship_only: bool = False,
        creator_id: str | None = None,
    ) -> list[dict[str, Any]]:
        repo: PlatformRepository = app.state.platform_repo
        with app.state.db_lock:
            return repo.list_scenarios(
                scenario_type=scenario_type,
                flagship_only=flagship_only,
                creator_id=creator_id,
            )

    # --- CreatorOps platform help & policy KB endpoints (M8) ---

    @app.get("/api/platform/kb/documents")
    def platform_kb_list_docs(
        category: str | None = None,
        status: str | None = None,
        client_platform: str | None = None,
    ) -> list[dict[str, Any]]:
        sql = (
            "SELECT doc_id, category, source_type, title, status, supersedes_doc_id, "
            "authority_weight, client_platform, min_client_version, max_client_version, "
            "user_role, effective_from, effective_to, entry_path, deep_link, rule_ref, "
            "updated_at, "
            "(SELECT COUNT(*) FROM platform_kb_parents p WHERE p.doc_id = platform_kb_documents.doc_id) AS parent_count, "
            "(SELECT COUNT(*) FROM platform_kb_children c WHERE c.doc_id = platform_kb_documents.doc_id) AS child_count "
            "FROM platform_kb_documents WHERE 1=1 "
        )
        params: list[object] = []
        if category:
            sql += "AND category = ? "
            params.append(category)
        if status:
            sql += "AND status = ? "
            params.append(status)
        if client_platform:
            sql += "AND client_platform = ? "
            params.append(client_platform)
        sql += "ORDER BY category ASC, doc_id ASC"
        with app.state.db_lock:
            rows = app.state.db.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    @app.post("/api/platform/kb/documents")
    def platform_kb_upsert_doc(req: PlatformKBDocRequest) -> dict[str, Any]:
        indexer: PlatformKBIndexer = app.state.platform_kb_indexer
        res = indexer.index_document(
            PlatformDocInput(
                doc_id=req.doc_id,
                category=req.category,
                source_type=req.source_type,
                title=req.title,
                content=req.content,
                status=req.status,
                supersedes_doc_id=req.supersedes_doc_id,
                authority_weight=req.authority_weight,
                client_platform=req.client_platform,
                min_client_version=req.min_client_version,
                max_client_version=req.max_client_version,
                user_role=req.user_role,
                effective_from=req.effective_from,
                effective_to=req.effective_to,
                entry_path=req.entry_path,
                deep_link=req.deep_link,
                rule_ref=req.rule_ref,
            ),
            force=req.force,
        )
        return {
            "doc_id": res.doc_id,
            "category": res.category,
            "indexed": res.indexed,
            "skipped_unchanged": res.skipped_unchanged,
            "parent_count": res.parent_count,
            "child_count": res.child_count,
            "superseded_doc_id": res.superseded_doc_id,
        }

    @app.delete("/api/platform/kb/documents/{doc_id}")
    def platform_kb_delete_doc(doc_id: str) -> dict[str, Any]:
        indexer: PlatformKBIndexer = app.state.platform_kb_indexer
        if not indexer.delete_document(doc_id):
            raise HTTPException(status_code=404, detail=f"Platform KB document '{doc_id}' not found.")
        return {"ok": True, "doc_id": doc_id}

    @app.post("/api/platform/kb/seed")
    def platform_kb_seed(req: PlatformKBSeedRequest) -> dict[str, Any]:
        res = seed_platform_kb(
            app.state.db,
            vector_store=app.state.platform_vector_store if req.use_vectors else None,
            embedder=app.state.embedder if req.use_vectors else None,
            reset=req.reset,
            force=req.force,
        )
        return res.to_dict()

    @app.post("/api/platform/kb/search")
    def platform_kb_search(req: PlatformKBSearchRequest) -> dict[str, Any]:
        pipeline: PlatformRAGPipeline = app.state.platform_kb_pipeline
        filt = PlatformChunkFilter(
            category=req.category,
            categories=tuple(req.categories),
            source_types=tuple(req.source_types),
            status=req.status,
            client_platform=req.client_platform,
            client_version=req.client_version,
            user_role=req.user_role,
            effective_on=req.effective_on,
            include_superseded_for_history=req.include_superseded_for_history,
        )
        cfg = RetrievalConfig(
            enable_dense=req.enable_dense,
            enable_sparse=req.enable_sparse,
            enable_rerank=req.enable_rerank,
            enable_governance=req.enable_governance,
            final_top_k=req.top_k,
            min_rerank_score=req.min_rerank_score,
            use_cache=req.use_cache,
        )
        result = pipeline.retrieve(
            req.query,
            extra_queries=req.extra_queries,
            chunk_filter=filt,
            config=cfg,
            creator_id=req.creator_id,
        )
        return result.to_dict()

    # --- CreatorOps Studio Assistant & deterministic eligibility endpoints (M9) ---

    @app.get("/api/platform/creators/{creator_id}/eligibility")
    def platform_creator_eligibility(
        creator_id: str,
        rule_id: str = "creator_incentive_v2",
        as_of_date: str | None = None,
    ) -> dict[str, Any]:
        repo: PlatformRepository = app.state.platform_repo
        try:
            with app.state.db_lock:
                res = evaluate_eligibility(
                    repo,
                    creator_id,
                    rule_id=rule_id,
                    as_of_date=as_of_date,
                )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return res.to_dict()

    @app.get("/api/assistant/skills")
    def assistant_list_skills() -> list[dict[str, Any]]:
        registry = discover_platform_skills()
        return [
            {
                "name": s.name,
                "description": s.description,
                "tags": list(s.tags),
                "resources": list(s.resources),
            }
            for s in registry.list_skills()
        ]

    @app.get("/api/assistant/agents")
    def assistant_list_agents() -> dict[str, Any]:
        svc: CreatorAssistantService = app.state.assistant_service
        return {
            "orchestrator": "supervisor_agents_as_tools",
            "supervisor": {
                "agent_name": "supervisor",
                "display_name": "CreatorOps Supervisor",
                "modes": [
                    "direct_answer",
                    "direct_tool_use",
                    "single_agent_delegation",
                    "multi_agent_collaboration",
                ],
            },
            "specialists": [spec.to_metadata_dict() for spec in svc.agent_registry.list_specs()],
        }

    @app.get("/api/assistant/traces")
    def assistant_recent_traces(limit: int = 20, creator_id: str | None = None) -> list[dict[str, Any]]:
        svc: CreatorAssistantService = app.state.assistant_service
        return svc.recent_traces(limit=limit, creator_id=creator_id)

    @app.post("/api/assistant/ask")
    async def assistant_ask(req: AssistantAskRequest) -> dict[str, Any]:
        svc: CreatorAssistantService = app.state.assistant_service
        try:
            res = await svc.ask(
                req.question,
                creator_id=req.creator_id,
                as_of_date=req.as_of_date,
                session_id=req.session_id,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return res.to_dict()

    @app.post("/api/assistant/stream")
    async def assistant_stream(req: AssistantAskRequest, request: Request) -> StreamingResponse:
        svc: CreatorAssistantService = app.state.assistant_service
        cancel_event = asyncio.Event()

        def _format_sse(event: str, data: dict[str, Any]) -> str:
            return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

        async def _event_gen():
            try:
                async for item in svc.ask_stream(
                    req.question,
                    creator_id=req.creator_id,
                    as_of_date=req.as_of_date,
                    session_id=req.session_id,
                    cancel_event=cancel_event,
                ):
                    if await request.is_disconnected():
                        cancel_event.set()
                        break
                    yield _format_sse(str(item["event"]), dict(item["data"]))
            except asyncio.CancelledError:
                cancel_event.set()
            except KeyError as exc:
                yield _format_sse("error", {"status": 404, "message": str(exc)})
                yield _format_sse("done", {})
            except Exception as exc:  # pragma: no cover - runtime provider failure
                yield _format_sse("error", {"status": 500, "message": str(exc)})
                yield _format_sse("done", {})
            finally:
                cancel_event.set()

        return StreamingResponse(
            _event_gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # --- Deterministic video diagnosis & account analytics endpoints (M10) ---

    @app.get("/api/platform/videos/{video_id}/diagnosis")
    def platform_video_diagnosis(
        video_id: str,
        creator_id: str | None = None,
        baseline_limit: int = 10,
    ) -> dict[str, Any]:
        repo: PlatformRepository = app.state.platform_repo
        try:
            with app.state.db_lock:
                owner_id = creator_id
                if owner_id is None:
                    row = app.state.db.execute(
                        "SELECT creator_id FROM platform_videos WHERE video_id = ?", (video_id,)
                    ).fetchone()
                    if row is None:
                        raise HTTPException(
                            status_code=404, detail=f"Platform video '{video_id}' not found."
                        )
                    owner_id = str(row["creator_id"])
                funnel = compute_conversion_funnel(
                    repo, owner_id, video_id, baseline_limit=baseline_limit
                )
                traffic = compute_traffic_sources(repo, owner_id, video_id, window_type="first_24h")
                retention = compute_audience_retention(repo, owner_id, video_id)
        except TenantAccessError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {
            **funnel,
            "traffic_detail": traffic,
            "retention_detail": retention,
        }

    @app.get("/api/platform/creators/{creator_id}/follower-trends")
    def platform_follower_trends(creator_id: str, days: int = 30) -> dict[str, Any]:
        repo: PlatformRepository = app.state.platform_repo
        try:
            with app.state.db_lock:
                return compute_follower_trends(repo, creator_id, days=days)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/platform/creators/{creator_id}/content-insights")
    def platform_content_insights(creator_id: str, days: int = 90) -> dict[str, Any]:
        repo: PlatformRepository = app.state.platform_repo
        try:
            with app.state.db_lock:
                return compute_content_strategy_insights(repo, creator_id, days=days)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return app


app = create_app()


def run() -> None:
    cfg = get_settings()
    uvicorn.run(
        "creator_ops.api.main:app",
        host=cfg.api_host,
        port=cfg.api_port,
        reload=False,
    )


if __name__ == "__main__":
    run()
