"""Compiled LangGraph Comment Triage workflow and CreatorAgentService facade."""

from __future__ import annotations

import asyncio
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any

from langgraph.errors import NodeCancelledError
from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy

from creator_ops.models import (
    ChatClient,
    ChatMessage,
    ModelSpec,
    OpenAICompatibleChatClient,
    TokenUsage,
    TransientLLMError,
    resolve_model_spec,
)
from creator_ops.nodes.comment_nodes import (
    comment_agent_reason_node,
    comment_dispatch_tools_node,
    comment_finalize_node,
    comment_safe_fallback_node,
    comment_verify_draft_node,
)
from creator_ops.observability import GraphTraceRecorder
from creator_ops.rag.pipeline import RAGPipeline
from creator_ops.skills import COMMENT_SKILLS_DIR, discover_comment_skills
from creator_ops.state import (
    AgentAction,
    CommentGraphState,
    CommentRuntimeContext,
    CommentTriageResult,
    TokenUsageSummary,
)


def _build_comment_prompt(comment: str, *, video_id: str | None) -> str:
    scope = (
        f"video_id={video_id}"
        if video_id
        else "video_id=未指定（跨视频全局提问，需要时传 cross_video=true）"
    )
    return (
        f"请处理以下观众评论并最终调用 `submit_review_draft` 提交待审核结果：\n"
        f"- 评论所属视频：{scope}\n"
        f"- 观众评论：{comment}"
    )


def build_comment_triage_graph() -> Any:
    """Compile the LangGraph StateGraph for comment triage & review draft generation."""
    llm_retry = RetryPolicy(
        max_attempts=3,
        initial_interval=0.5,
        backoff_factor=2.0,
        max_interval=10.0,
        jitter=True,
        retry_on=(TransientLLMError,),
    )
    builder = StateGraph(CommentGraphState, context_schema=CommentRuntimeContext)
    builder.add_node("comment_agent_reason", comment_agent_reason_node, retry_policy=llm_retry)
    builder.add_node("comment_dispatch_tools", comment_dispatch_tools_node)
    builder.add_node("comment_verify_draft", comment_verify_draft_node)
    builder.add_node("comment_safe_fallback", comment_safe_fallback_node)
    builder.add_node("comment_finalize", comment_finalize_node)

    builder.add_edge(START, "comment_agent_reason")
    builder.add_edge("comment_safe_fallback", "comment_finalize")
    builder.add_edge("comment_finalize", END)
    return builder.compile(name="creator_ops_comment_triage_graph")


class CreatorAgentService:
    """Executes Agentic RAG comment triage over native LangGraph StateGraph."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        pipeline: RAGPipeline,
        *,
        model: ModelSpec | str = "deepseek/deepseek-chat",
        base_url: str | None = None,
        api_key: str | None = None,
        llm_client: ChatClient | None = None,
        skills_dir: Path = COMMENT_SKILLS_DIR,
        max_search_rounds: int = 2,
        max_turns: int = 8,
        max_correction_attempts: int = 4,
        db_lock: Any = None,
    ) -> None:
        self.conn = conn
        self.pipeline = pipeline
        self.model = resolve_model_spec(model, base_url=base_url)
        self.llm: ChatClient = llm_client or OpenAICompatibleChatClient(
            self.model, api_key=api_key
        )
        self.skills_dir = skills_dir
        self.skills = discover_comment_skills(skills_dir)
        self.max_search_rounds = max_search_rounds
        self.max_turns = max_turns
        self.max_correction_attempts = max_correction_attempts
        self.db_lock = db_lock
        self.graph = build_comment_triage_graph()

    async def triage_comment(
        self,
        comment: str,
        *,
        video_id: str | None = None,
        comment_id: str | None = None,
        persist: bool = True,
        cancel_event: asyncio.Event | None = None,
    ) -> CommentTriageResult:
        t0 = time.perf_counter()
        cid = comment_id or f"cmt_{uuid.uuid4().hex[:10]}"
        clean_comment = comment.strip()
        ctx = CommentRuntimeContext(
            comment_id=cid,
            video_id=video_id,
            persist=persist,
            conn=self.conn,
            pipeline=self.pipeline,
            llm=self.llm,
            skills=self.skills,
            tracer=GraphTraceRecorder(),
            db_lock=self.db_lock,
            max_search_rounds=self.max_search_rounds,
            max_turns=self.max_turns,
            max_correction_attempts=self.max_correction_attempts,
            cancel_event=cancel_event,
        )
        init_msg = ChatMessage(
            role="user", content=_build_comment_prompt(clean_comment, video_id=video_id)
        )
        initial_state: dict[str, Any] = {
            "comment_text": clean_comment,
            "messages": [init_msg.to_dict()],
            "search_rounds": 0,
            "retrieved_citations": {},
            "retrieval_traces": [],
            "skills_loaded": [],
            "resources_read": [],
            "hook_blocks": [],
            "tool_events": [],
            "logged_gaps": [],
            "pending_tool_calls": [],
            "pending_draft": None,
            "submitted_draft": None,
            "turns_used": 0,
            "correction_attempts": 0,
            "usage": TokenUsage().to_dict(),
            "used_fallback": False,
        }
        try:
            final_state = await self.graph.ainvoke(
                initial_state,
                config={"recursion_limit": max(30, self.max_turns * 4)},
                context=ctx,
            )
        except NodeCancelledError as exc:
            raise asyncio.CancelledError(str(exc)) from exc
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        usage_raw = final_state.get("usage") or {}
        usage_summary = TokenUsageSummary(
            input_tokens=int(usage_raw.get("input_tokens") or 0),
            output_tokens=int(usage_raw.get("output_tokens") or 0),
            cache_read_tokens=int(usage_raw.get("cache_read_tokens") or 0),
            cache_write_tokens=int(usage_raw.get("cache_write_tokens") or 0),
            total_tokens=int(usage_raw.get("total_tokens") or 0),
            cost_usd=round(float(usage_raw.get("cost_usd") or 0.0), 6),
        )
        draft = final_state.get("submitted_draft") or {}
        action: AgentAction = draft.get("action", "knowledge_gap")
        cids = tuple(str(c) for c in (draft.get("citation_ids") or []))
        retrieved = final_state.get("retrieved_citations") or {}
        verified_citations = tuple(
            {"ref_id": ref_id, **retrieved[ref_id]}
            for ref_id in cids
            if ref_id in retrieved
        )
        return CommentTriageResult(
            comment_id=cid,
            video_id=video_id,
            comment=clean_comment,
            action=action,
            draft_text=str(draft.get("draft_text") or ""),
            intent=str(draft.get("intent") or "general"),
            reasoning=str(draft.get("reasoning") or ""),
            draft_id=draft.get("draft_id"),
            citation_ids=cids,
            citations=verified_citations,
            logged_gaps=tuple(final_state.get("logged_gaps") or ()),
            skills_loaded=tuple(final_state.get("skills_loaded") or ()),
            resources_read=tuple(final_state.get("resources_read") or ()),
            search_rounds=int(final_state.get("search_rounds") or 0),
            hook_blocks=tuple(final_state.get("hook_blocks") or ()),
            retrieval_traces=tuple(final_state.get("retrieval_traces") or ()),
            tool_events=tuple(final_state.get("tool_events") or ()),
            usage=usage_summary,
            latency_ms=elapsed_ms,
            used_fallback=bool(final_state.get("used_fallback", False)),
        )
