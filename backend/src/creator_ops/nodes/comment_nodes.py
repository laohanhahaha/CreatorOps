"""LangGraph nodes for the Comment Review Triage workflow."""

from __future__ import annotations

import asyncio
import json
import uuid
from contextlib import nullcontext
from typing import Any, Literal

from langgraph.runtime import Runtime
from langgraph.types import Command

from creator_ops.domain import is_commercial_escalation_comment
from creator_ops.guards import check_comment_tool_guard, verify_comment_draft
from creator_ops.models import ChatMessage, LLMRequest
from creator_ops.rag.storage.milvus_store import ChunkFilter
from creator_ops.rag.types import SourceType
from creator_ops.state import CommentGraphState, CommentRuntimeContext
from creator_ops.tools import (
    VALID_COMMENT_SOURCE_TYPES,
    build_comment_tool_registry,
    execute_get_video_info,
    execute_record_knowledge_gap,
    execute_skill_load,
    execute_skill_read_resource,
)

COMMENT_TOOL_REGISTRY = build_comment_tool_registry()

COMMENT_SYSTEM_PROMPT = """你是面向知识类技术视频 UP 主的智能运营 Agent（CreatorOps）。
你的职责是根据 UP 主的视频字幕、置顶更正、配套资料和历史审核沉淀问答，准确分流粉丝评论并生成可溯源的待审核草稿。

工作流程：
1. 识别评论意图，并在需要详细业务规则时通过 `skill_load` 加载最匹配的一个 Skill（`comment-reply`、`technical-support`、`resource-guide`、`knowledge-gap`）。
2. 商业合作、退款、发票、商用授权类红线评论直接按规则转人工审核（`escalate_human`），严禁自行承诺。
3. 需要检索知识库时，先对含指代词的评论查 `get_video_info` 消歧，再规划精准主查询与子查询调用 `rag_search`（最多 2 轮）。
4. 严格核验检索证据是否真正回答了用户的具体硬件、系统、版本和前提；证据不足时调用 `record_knowledge_gap` 并提交 `knowledge_gap` 或单点追问 `ask_clarification`。
5. 最终必须调用 `submit_review_draft` 提交结构化结果，所有回答类草稿都必须绑定本轮真实返回的 `citation_ids`。"""


def _build_comment_system_prompt(ctx: CommentRuntimeContext) -> str:
    catalog = ctx.skills.render_l1_catalog()
    return f"{COMMENT_SYSTEM_PROMPT}\n\n{catalog}".strip()


async def comment_agent_reason_node(
    state: CommentGraphState,
    runtime: Runtime[CommentRuntimeContext],
) -> Command[Literal["comment_dispatch_tools", "comment_safe_fallback"]]:
    """Autonomous LLM node for comment triage with RetryPolicy."""
    ctx = runtime.context
    if ctx.cancel_event is not None and ctx.cancel_event.is_set():
        raise asyncio.CancelledError("Comment triage cancelled.")

    turns_used = int(state.get("turns_used", 0))
    if turns_used >= ctx.max_turns:
        return Command(goto="comment_safe_fallback")

    msgs = tuple(ChatMessage.from_dict(m) for m in (state.get("messages") or []))
    req = LLMRequest(
        model=ctx.llm.model,
        system_prompt=_build_comment_system_prompt(ctx),
        messages=msgs,
        tools=COMMENT_TOOL_REGISTRY.openai_schemas(),
    )
    ctx.tracer.record_attempt(
        "comment.agent_reason",
        turns_used,
        getattr(getattr(runtime, "execution_info", None), "node_attempt", 1),
    )
    resp = await ctx.tracer.complete(
        ctx.llm, req, node="comment.agent_reason", turn=turns_used, cancel_event=ctx.cancel_event
    )
    assistant_msg = ChatMessage(role="assistant", content=resp.content, tool_calls=resp.tool_calls)
    update: dict[str, Any] = {
        "messages": [assistant_msg.to_dict()],
        "turns_used": turns_used + 1,
        "usage": ctx.tracer.usage.to_dict(),
    }
    if resp.tool_calls:
        update["pending_tool_calls"] = [tc.to_dict() for tc in resp.tool_calls]
        return Command(update=update, goto="comment_dispatch_tools")
    return Command(update=update, goto="comment_safe_fallback")


async def comment_dispatch_tools_node(
    state: CommentGraphState,
    runtime: Runtime[CommentRuntimeContext],
) -> Command[Literal["comment_dispatch_tools", "comment_agent_reason", "comment_verify_draft"]]:
    """Execute comment triage tools with deterministic search round cap."""
    ctx = runtime.context
    pending = list(state.get("pending_tool_calls") or [])
    if not pending:
        return Command(goto="comment_agent_reason")

    tc = pending[0]
    remaining = pending[1:]
    tool_id = str(tc.get("id") or "c_0")
    tool_name = str(tc.get("name") or "")
    args = dict(tc.get("arguments") or {})

    hook_blocks = list(state.get("hook_blocks") or [])
    tool_events = list(state.get("tool_events") or [])
    search_rounds = int(state.get("search_rounds", 0))

    guard = check_comment_tool_guard(
        tool_name=tool_name,
        search_rounds=search_rounds,
        max_search_rounds=ctx.max_search_rounds,
    )
    if not guard.allowed:
        hook_blocks.append({"tool": tool_name, "rule": guard.rule, "reason": guard.reason})
        tool_events.append({"tool": tool_name, "is_error": True, "op": None})
        return Command(
            update={
                "pending_tool_calls": remaining,
                "hook_blocks": hook_blocks,
                "tool_events": tool_events,
                "messages": [
                    ChatMessage(
                        role="tool",
                        content=guard.reason,
                        tool_call_id=tool_id,
                        tool_name=tool_name,
                        is_error=True,
                    ).to_dict()
                ],
            },
            goto="comment_dispatch_tools" if remaining else "comment_agent_reason",
        )

    if tool_name == "submit_review_draft":
        return Command(
            update={
                "pending_tool_calls": remaining,
                "pending_draft": {**args, "_tool_call_id": tool_id},
            },
            goto="comment_verify_draft",
        )

    skills_loaded = list(state.get("skills_loaded") or [])
    resources_read = list(state.get("resources_read") or [])
    logged_gaps = list(state.get("logged_gaps") or [])
    retrieved_citations = dict(state.get("retrieved_citations") or {})
    retrieval_traces = list(state.get("retrieval_traces") or [])
    lock_cm = ctx.db_lock if ctx.db_lock is not None else nullcontext()

    if tool_name == "skill_load":
        res = execute_skill_load(ctx.skills, args)
        if not res.is_error:
            sname = str(res.details.get("skill_name") or args.get("name") or "")
            if sname and sname not in skills_loaded:
                skills_loaded.append(sname)
        out_text, is_err, op = res.text, res.is_error, res.details.get("op")
    elif tool_name == "skill_read_resource":
        res = execute_skill_read_resource(ctx.skills, args)
        if not res.is_error:
            tag = (
                f"{res.details.get('skill_name', '')}/{res.details.get('resource_path', '')}".strip(
                    "/"
                )
            )
            if tag and tag not in resources_read:
                resources_read.append(tag)
        out_text, is_err, op = res.text, res.is_error, res.details.get("op")
    elif tool_name == "get_video_info":
        with lock_cm:
            res = execute_get_video_info(ctx.conn, args)
        out_text, is_err, op = res.text, res.is_error, res.details.get("op")
    elif tool_name == "record_knowledge_gap":
        with lock_cm:
            res, gap_rec = execute_record_knowledge_gap(
                ctx.conn,
                comment_id=ctx.comment_id,
                default_video_id=ctx.video_id,
                persist=ctx.persist,
                args=args,
            )
        if gap_rec is not None:
            logged_gaps.append(gap_rec)
        out_text, is_err, op = res.text, res.is_error, res.details.get("op")
    elif tool_name == "rag_search":
        query = str(args.get("query") or "").strip()
        if not query:
            out_text, is_err, op = "Missing required argument 'query'.", True, None
        else:
            extra_queries = [
                str(q).strip() for q in (args.get("extra_queries") or []) if str(q).strip()
            ][:3]
            cross_video = bool(args.get("cross_video", False))
            explicit_vid = str(args.get("video_id") or "").strip() or None
            effective_vid = None if cross_video else (explicit_vid or ctx.video_id)
            raw_types = args.get("source_types") or []
            source_types: tuple[SourceType, ...] = tuple(
                st for st in raw_types if isinstance(st, str) and st in VALID_COMMENT_SOURCE_TYPES
            )  # type: ignore[assignment]
            chunk_filter = ChunkFilter(
                video_id=effective_vid, status="current", source_types=source_types
            )
            search_rounds += 1
            rag_res = await asyncio.to_thread(
                ctx.pipeline.retrieve,
                query,
                extra_queries=extra_queries,
                chunk_filter=chunk_filter,
            )
            bound: list[tuple[str, dict[str, Any]]] = []
            for idx, cit in enumerate(rag_res.citations, start=1):
                ref_id = f"R{search_rounds}-C{idx}"
                cit_dict = cit.to_dict()
                retrieved_citations[ref_id] = cit_dict
                bound.append((ref_id, cit_dict))
            retrieval_traces.append(
                {
                    "round": search_rounds,
                    "query": query,
                    "extra_queries": extra_queries,
                    "video_id": effective_vid,
                    "cross_video": cross_video,
                    "has_sufficient_evidence": rag_res.has_sufficient_evidence,
                    "top_score": round(rag_res.top_score, 4),
                    "trace": rag_res.trace.to_dict(),
                }
            )
            if not bound:
                out_text = (
                    f"Search Round {search_rounds} returned 0 usable passages "
                    f"(filter='{rag_res.trace.filter_expr or 'ALL'}', "
                    f"dropped_low_confidence={rag_res.trace.dropped_low_confidence}). "
                    "If query wording was ambiguous, you may rewrite and search once more, "
                    "or record a knowledge gap / ask clarification."
                )
            else:
                lines = [
                    f"Search Round {search_rounds} | filter={rag_res.trace.filter_expr or 'ALL'} | "
                    f"pipeline_sufficient={rag_res.has_sufficient_evidence} | top_score={rag_res.top_score:.4f}",
                    "Verify hardware/OS/version premise match carefully before citing!",
                    "",
                ]
                for ref_id, cdict in bound:
                    rr = cdict.get("rerank_score")
                    rr_str = f"{float(rr):.4f}" if rr is not None else "n/a"
                    lines.append(
                        f"[{ref_id}] video={cdict['video_id']} ({cdict['video_title']}) | doc={cdict['doc_id']} | "
                        f"source={cdict['source_type']} | location={cdict['location_label']} | rerank={rr_str}"
                    )
                    lines.append(f"Matched snippet: {cdict['quote']}")
                    lines.append(f"Parent context:\n{cdict['parent_content']}")
                    lines.append("---")
                out_text = "\n".join(lines)
            is_err, op = False, "rag_search"
    else:
        out_text, is_err, op = f"Unknown tool '{tool_name}'.", True, None

    tool_events.append({"tool": tool_name, "is_error": is_err, "op": op})
    return Command(
        update={
            "pending_tool_calls": remaining,
            "search_rounds": search_rounds,
            "skills_loaded": skills_loaded,
            "resources_read": resources_read,
            "logged_gaps": logged_gaps,
            "retrieved_citations": retrieved_citations,
            "retrieval_traces": retrieval_traces,
            "tool_events": tool_events,
            "messages": [
                ChatMessage(
                    role="tool",
                    content=out_text,
                    tool_call_id=tool_id,
                    tool_name=tool_name,
                    is_error=is_err,
                ).to_dict()
            ],
        },
        goto="comment_dispatch_tools" if remaining else "comment_agent_reason",
    )


def comment_verify_draft_node(
    state: CommentGraphState,
    runtime: Runtime[CommentRuntimeContext],
) -> Command[Literal["comment_finalize", "comment_agent_reason", "comment_safe_fallback"]]:
    """Enforce commercial red line, verified citations, and grounded MM:SS timestamps."""
    ctx = runtime.context
    draft = dict(state.get("pending_draft") or {})
    tool_id = str(draft.pop("_tool_call_id", "submit_0"))
    hook_blocks = list(state.get("hook_blocks") or [])
    tool_events = list(state.get("tool_events") or [])
    retrieved = dict(state.get("retrieved_citations") or {})

    decision = verify_comment_draft(
        comment_text=str(state.get("comment_text") or ""),
        draft_args=draft,
        retrieved_citations=retrieved,
    )
    if not decision.allowed:
        hook_blocks.append(
            {"tool": "submit_review_draft", "rule": decision.rule, "reason": decision.reason}
        )
        tool_events.append({"tool": "submit_review_draft", "is_error": True, "op": None})
        corrections = int(state.get("correction_attempts", 0)) + 1
        next_node: Literal["comment_agent_reason", "comment_safe_fallback"] = (
            "comment_safe_fallback"
            if corrections >= ctx.max_correction_attempts
            or int(state.get("turns_used", 0)) >= ctx.max_turns
            else "comment_agent_reason"
        )
        return Command(
            update={
                "pending_draft": None,
                "hook_blocks": hook_blocks,
                "tool_events": tool_events,
                "correction_attempts": corrections,
                "messages": [
                    ChatMessage(
                        role="tool",
                        content=decision.reason,
                        tool_call_id=tool_id,
                        tool_name="submit_review_draft",
                        is_error=True,
                    ).to_dict()
                ],
            },
            goto=next_node,
        )

    cids = list(
        dict.fromkeys(str(c).strip() for c in (draft.get("citation_ids") or []) if str(c).strip())
    )
    verified = {
        "action": str(draft["action"]).strip(),
        "draft_text": str(draft["draft_text"]).strip(),
        "citation_ids": cids,
        "intent": str(draft.get("intent") or "general").strip(),
        "reasoning": str(draft.get("reasoning") or "").strip(),
    }
    tool_events.append(
        {"tool": "submit_review_draft", "is_error": False, "op": "submit_review_draft"}
    )
    return Command(
        update={
            "pending_draft": None,
            "submitted_draft": verified,
            "used_fallback": False,
            "tool_events": tool_events,
            "messages": [
                ChatMessage(
                    role="tool",
                    content=f"Submitted draft (action={verified['action']}). Task complete.",
                    tool_call_id=tool_id,
                    tool_name="submit_review_draft",
                    is_error=False,
                ).to_dict()
            ],
        },
        goto="comment_finalize",
    )


def comment_safe_fallback_node(
    state: CommentGraphState,
    runtime: Runtime[CommentRuntimeContext],
) -> dict[str, Any]:
    """Fail-closed fallback when LLM stops without submitting a valid draft."""
    del runtime
    comment = str(state.get("comment_text") or "")
    if is_commercial_escalation_comment(comment):
        draft = {
            "action": "escalate_human",
            "intent": "commercial_escalation",
            "draft_text": "涉及订单、退款或商业授权事宜，请联系人工客服核实处理。",
            "citation_ids": [],
            "reasoning": "Model ended without invoking submit_review_draft; applied fail-closed fallback.",
        }
    else:
        draft = {
            "action": "knowledge_gap",
            "intent": "fallback_unverified",
            "draft_text": "当前资料不足以确认，请补充问题细节或联系作者核实。",
            "citation_ids": [],
            "reasoning": "Model ended without invoking submit_review_draft; applied fail-closed fallback.",
        }
    return {"submitted_draft": draft, "used_fallback": True}


def comment_finalize_node(
    state: CommentGraphState,
    runtime: Runtime[CommentRuntimeContext],
) -> dict[str, Any]:
    """Persist pending review draft to SQLite when `persist=True` and not a fallback."""
    ctx = runtime.context
    draft = dict(state.get("submitted_draft") or {})
    if not draft:
        return {}

    draft_id: str | None = None
    if ctx.persist and not state.get("used_fallback", False):
        draft_id = f"draft_{uuid.uuid4().hex[:10]}"
        effective_vid = ctx.video_id or "global"
        retrieved = dict(state.get("retrieved_citations") or {})
        cited_payload = [
            {"ref_id": cid, **retrieved[cid]}
            for cid in (draft.get("citation_ids") or [])
            if cid in retrieved
        ]
        lock_cm = ctx.db_lock if ctx.db_lock is not None else nullcontext()
        with lock_cm, ctx.conn:
            if (
                ctx.conn.execute(
                    "SELECT 1 FROM videos WHERE video_id = ?", (effective_vid,)
                ).fetchone()
                is None
            ):
                ctx.conn.execute(
                    "INSERT INTO videos (video_id, title) VALUES (?, ?)",
                    (effective_vid, effective_vid),
                )
            ctx.conn.execute(
                "INSERT OR IGNORE INTO comments (comment_id, video_id, content) VALUES (?, ?, ?)",
                (ctx.comment_id, effective_vid, str(state.get("comment_text") or "")),
            )
            ctx.conn.execute(
                """
                INSERT INTO review_drafts (
                    draft_id, comment_id, video_id, action, draft_text,
                    citations_json, retrieval_trace_json, review_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'pending')
                """,
                (
                    draft_id,
                    ctx.comment_id,
                    effective_vid,
                    str(draft["action"]),
                    str(draft["draft_text"]),
                    json.dumps(cited_payload, ensure_ascii=False),
                    json.dumps(list(state.get("retrieval_traces") or []), ensure_ascii=False),
                ),
            )

    draft["draft_id"] = draft_id
    return {"submitted_draft": draft}
