"""LangGraph nodes for the Upgraded CreatorOps Supervisor + Dynamic Multi-Agent Orchestrator Graph."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from contextlib import nullcontext
from typing import Any, Literal

from langgraph.runtime import Runtime
from langgraph.types import Command, Overwrite, Send

from creator_ops.agents.orchestrator import get_active_agent_registry
from creator_ops.guards import check_tool_preconditions
from creator_ops.memory.context import ContextBudgetError
from creator_ops.memory.long_term import extract_explicit_user_memories
from creator_ops.models import ChatMessage, LLMRequest, TokenUsage, ToolCall, TransientLLMError
from creator_ops.observability import emit_stream_event
from creator_ops.state import StudioGraphState, StudioRuntimeContext, extract_integers
from creator_ops.tools import build_studio_tool_registry

STUDIO_TOOL_REGISTRY = build_studio_tool_registry()
SUPERVISOR_MAX_ATTEMPTS = 3

STUDIO_SYSTEM_PROMPT = """你是内置于视频平台创作中心的通用主智能体（CreatorOps Supervisor），采用「Supervisor + Agents as Tools + LangGraph 动态编排」架构，面向视频创作者提供知识问答、运营数据分析、内容诊断、用户反馈分析与创作运营策略建议。

自适应执行原则（按任务需求自主选择，不强制走固定多智能体流程）：
1. **Direct Answer（直接回答）**：问候、能力介绍（如“你能帮我做什么”）、已有对话上下文可直接回答的轻量问题，直接调用 `submit_assistant_answer(intent="general_chat", ...)` 或简明作答，不调用多余工具与专业智能体。
2. **Direct Tool Use（普通工具直调）**：目标明确的单步/多步普通任务直接调用普通工具完成，例如：`query_metrics` / `compare_periods` 查指标、`search_platform_knowledge` 查单点规则、`get_creator_profile` 查账号资料、`find_similar_videos` 找相似作品、`get_video_metrics` 查单条视频详情、`evaluate_eligibility` 仅在用户明确询问开通资格/缺口时按需核算、`analyze_user_comments` 仅在用户问及评论区反馈时按需查询；支持同一轮并行调用多个普通工具，无需仅为多工具而强制委派智能体。
3. **Single Agent Delegation（单专业智能体委派）**：当任务需要专业方法、独立上下文和多轮自主探索时，按需委派专业智能体：
   - `delegate_to_knowledge_agent`：适用于历史与现行版本政策对比、多跳复合规则问答、跨文档证据整合，或普通检索证据不足需升级深度调研；
   - `delegate_to_data_agent`：适用于深入排查播放/涨粉下滑原因、多维贡献度拆解与假设验证、剔除表现最差/异常视频重算及综合运营诊断。
4. **Multi-Agent Collaboration（多智能体动态协作）**：当请求包含多个跨领域目标、前后置依赖或综合增长策略时，可按需先调 `create_task_plan` 规划 DAG 依赖，并在同一轮并行委派 `delegate_to_data_agent`、`delegate_to_knowledge_agent` 及普通工具；若专业智能体返回 `followup_requests`（Handoff）或部分失败/证据不足，由你统一决定追加查询、委派协作或动态重新规划。

核心业务与事实规范：
1. 根据问题自主决定工具组合，按需通过 `skill_load` 加载最匹配的业务 Skill（`platform-guide`、`policy-consult`、`goal-assessment`、`video-diagnosis`、`account-analysis`、`content-strategy`）；支持单次请求同时组合规则检索、运营数据分析与按需业务工具。
2. 所有数据、指标变化、门槛、差距、操作入口和规则版本都必须来自本轮工具或专业智能体返回结果，严禁心算或编造。
3. 按用户要的交付物选择分析工具。只查总量、单项对比或单个分解时直接用 query_metrics、compare_periods 或 analyze_contribution。用户要求多步诊断、综合报告，或要同时对比周期、解释变化并给出验证建议时，优先委派 `delegate_to_data_agent` 或用一次 run_autonomous_analysis 取得周期、趋势、分布和下钻证据。先读返回证据，再按缺口补查，不并行重复跑相同算子。资格、知识问答、简单追问无需启动深度诊断。纯数据分析不强制检索知识库，模拟账号也可使用 24h 漏斗等专用工具。
4. 严格遵守数据口径与来源边界：区分真实历史数据集（KuaiRec，需明确实际日期范围，不可说成今天实时数据）、模拟平台数据与用户假设测算（What-If）；严禁将播放曝光比称为点击率（CTR），严禁跨日累加去重用户数，严禁将统计相关性或单因推测说成确定的平台推荐因果结论；缺少真实评论数据时明确说明限制，严禁虚构评论关联；运营策略建议须给出依据、优先级、执行方式、验证指标与不确定性，严禁虚构预计增长百分比。
5. 涉及客户端操作指引须匹配当前客户端平台与版本并保留 `entry_path` 与 `citation_ids`；仅在用户明确询问自己账号开通资格/缺口或政策变更对自己的影响时调用 `evaluate_eligibility`，仅询问政策条款/条件时只查知识库；检索证据不足时区分“未查到”与“明确禁止”，不得用其他规则数字补全。
6. 高效执行：账号上下文与可用日期范围已随提问提供，无需每次先调 `get_creator_profile` 或 `get_data_coverage`；收到 `delegate_to_data_agent` / `delegate_to_knowledge_agent` 返回的充分证据后直接整合提交，避免重复调用相同分析算子。读取完所有工具和专业智能体结果后，单独调用 `submit_assistant_answer` 提交结构化结果（仅绑定本轮真实返回的 `citation_ids` 与 `evidence_ids`，无数据查询则 `evidence_ids=[]`）。"""


def _build_full_system_prompt(ctx: StudioRuntimeContext) -> str:
    catalog = ctx.skills.render_l1_catalog()
    return f"{STUDIO_SYSTEM_PROMPT}\n\n{catalog}".strip()


def _build_turn_user_prompt(
    ctx: StudioRuntimeContext,
    question: str,
    analysis_context: dict[str, Any] | None = None,
    long_term_memories: list[dict[str, Any]] | None = None,
) -> str:
    date_span = (
        f"{ctx.data_date_min} ~ {ctx.data_date_max}"
        if (ctx.data_date_min and ctx.data_date_max)
        else ctx.as_of_date
    )
    source_tag = (
        f"{ctx.data_source}（历史公开数据集，参考日期={ctx.as_of_date}，可用区间={date_span}）"
        if ctx.is_historical_dataset
        else f"{ctx.data_source}（模拟平台账号数据，参考日期={ctx.as_of_date}）"
    )
    ctx_block = ""
    if analysis_context and analysis_context.get("creator_id") == ctx.creator_id:
        compact_ac = {
            k: analysis_context[k]
            for k in (
                "metrics",
                "dimensions",
                "time_range",
                "filters",
                "excluded_video_ids",
                "subject_video_ids",
                "ranked_video_ids",
                "last_findings_summary",
                "scope",
            )
            if analysis_context.get(k)
        }
        if compact_ac:
            ctx_block = (
                f"\n- 上轮延续分析上下文（追问时可继承或按新条件覆盖）："
                f"{json.dumps(compact_ac, ensure_ascii=False)}"
            )
    mem_block = ""
    if long_term_memories:
        compact_mem = [
            {
                "type": m.get("memory_type"),
                "key": m.get("key"),
                "value": m.get("value"),
                "source": m.get("source"),
            }
            for m in long_term_memories[:5]
        ]
        mem_block = (
            f"\n- 跨会话已核实长期记忆（仅参考，若与本轮指令冲突以本轮为准）："
            f"{json.dumps(compact_mem, ensure_ascii=False)}"
        )
    return (
        f"当前登录创作者上下文（服务端已鉴权，请勿越权查询其他账号）：\n"
        f"- creator_id: {ctx.creator_id}（{ctx.creator_name}）\n"
        f"- data_source: {source_tag}\n"
        f"- client_platform: {ctx.client_platform} | client_version: {ctx.client_version}\n"
        f"- user_role: {ctx.user_role}\n"
        f"- as_of_date: {ctx.as_of_date}{ctx_block}{mem_block}\n\n"
        f"创作者提问：{question}\n\n"
        f"请按实际需要自主选择直接回答、调用普通工具或委派专业智能体，并最终单独调用 `submit_assistant_answer` 提交结构化回复。"
    )


def _read_kb_version(ctx: StudioRuntimeContext) -> int:
    lock_cm = ctx.db_lock if ctx.db_lock is not None else nullcontext()
    try:
        with lock_cm:
            row = ctx.repo.conn.execute(
                "SELECT COALESCE(SUM(kb_version), 0) AS total_ver FROM platform_kb_versions"
            ).fetchone()
        return int(row["total_ver"]) if row else 0
    except Exception:
        return 0


def prepare_context_node(
    state: StudioGraphState,
    runtime: Runtime[StudioRuntimeContext],
) -> dict[str, Any]:
    """Initialize per-turn unified state, load tenant-scoped memories, snapshot versions, append turn."""
    t0 = time.perf_counter()
    start_ms = time.time_ns() // 1_000_000
    ctx = runtime.context
    question = str(state.get("question") or "").strip()
    kb_ver = _read_kb_version(ctx)
    prev_kb_ver = int(state.get("kb_version_snapshot") or 0)
    prev_data_ver = str(state.get("data_version_snapshot") or "")
    prev_data_src = str(state.get("data_source_snapshot") or "")
    kb_stale = ctx.kb_stale or (prev_kb_ver != 0 and prev_kb_ver != kb_ver)
    data_stale = (
        ctx.data_stale
        or (bool(prev_data_ver) and prev_data_ver != ctx.data_version)
        or (bool(prev_data_src) and prev_data_src != ctx.data_source)
    )
    stale = kb_stale or data_stale

    history = [] if stale else list(state.get("delivered_history") or [])
    prev_analysis_ctx = {} if data_stale else dict(state.get("analysis_context") or {})
    if prev_analysis_ctx.get("creator_id") and prev_analysis_ctx.get("creator_id") != ctx.creator_id:
        prev_analysis_ctx = {}

    lt_memories: list[dict[str, Any]] = []
    snapshots: list[dict[str, Any]] = []
    if ctx.enable_long_term_memory and ctx.long_term_memory is not None:
        try:
            recs = ctx.long_term_memory.load_active_memories(ctx.creator_id, limit=8)
            for r in recs:
                d = r.to_dict()
                if r.memory_type == "analysis_snapshot":
                    snapshots.append(d)
                else:
                    lt_memories.append(d)
        except Exception:
            lt_memories, snapshots = [], []

    user_msg = ChatMessage(
        role="user",
        content=_build_turn_user_prompt(ctx, question, prev_analysis_ctx, lt_memories),
    )
    ctx.tracer.execution_mode = "direct_answer"
    prior_verified_nums: list[int] = []
    if history and not stale:
        pnums: set[int] = set()
        for msg in history:
            if msg.get("role") == "assistant" and msg.get("content"):
                pnums.update(extract_integers(str(msg["content"])))
        prior_verified_nums = sorted(pnums)

    update: dict[str, Any] = {
        "request_id": ctx.request_id or ctx.tracer.request_id,
        "session_id": ctx.session_id or "",
        "user_id": ctx.user_id or ctx.creator_id,
        "creator_id": ctx.creator_id,
        "user_goal": question,
        "question": question,
        "conversation_summary": str(state.get("conversation_summary") or ""),
        "long_term_memories": lt_memories,
        "analysis_snapshots": snapshots,
        "delivered_history": history,
        "analysis_context": prev_analysis_ctx,
        "messages": Overwrite([*history, user_msg.to_dict()]),
        "kb_version_snapshot": kb_ver,
        "data_version_snapshot": ctx.data_version,
        "data_source_snapshot": ctx.data_source,
        "budget": {
            "turns_used": 0,
            "max_turns": ctx.max_turns,
            "tool_calls_used": 0,
            "max_tool_calls": ctx.max_tool_calls,
            "search_rounds_used": 0,
            "max_search_rounds": ctx.max_search_rounds,
            "correction_attempts": 0,
            "max_correction_attempts": ctx.max_correction_attempts,
            "max_token_budget": ctx.max_token_budget,
            "llm_calls": 0,
            "compactions": 0,
        },
        "usage": TokenUsage().to_dict(),
        "execution_mode": "direct_answer",
        "execution_plan": None,
        "task_results": {},
        "evidence_store": {},
        "tool_history": [],
        "handoff_queue": [],
        "replan_count": 0,
        "delegation_depth": 0,
        "agents_invoked": ["supervisor"],
        "executed_tool_call_ids": [],
        "active_batch_meta": None,
        "worker_results": Overwrite([]),
        "pending_tool_calls": [],
        "current_tool_call": None,
        "pending_submission": None,
        "verification_result": None,
        "final_answer": None,
        "used_fallback": False,
        "search_rounds": 0,
        "first_scope": None,
        "active_subquestions": [],
        "query_plan": None,
        "focused_parts": [],
        "prior_searches": {},
        "executed_queries": [],
        "retrieved_citations": {},
        "supported_refs": [],
        "rewrite_refs": [],
        "subquestion_coverage": [],
        "missing_info": [],
        "retrieval_traces": [],
        "rag_stop_reason": None,
        "skills_loaded": [],
        "resources_read": [],
        "profile_fetched": False,
        "eligibility_assessments": [],
        "diagnosis_reports": [],
        "analytics_results": {},
        "analytics_counters": {
            "video_diagnosis_called": 0,
            "follower_trends_called": 0,
            "content_insights_called": 0,
            "data_query_called": 0,
        },
        "data_evidences": [],
        "analysis_plans": [],
        "hypotheses": [],
        "data_gaps": [],
        "charts": [],
        "verified_numbers": prior_verified_nums,
        "tool_events": [],
        "guard_events": [],
    }
    ctx.tracer.record(
        kind="node_exec",
        name="studio.prepare_context",
        start_ms=start_ms,
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        attributes={"agent_name": "supervisor"},
    )
    return update


async def agent_reason_node(
    state: StudioGraphState,
    runtime: Runtime[StudioRuntimeContext],
) -> Command[Literal["dispatch_tools", "run_verification_subgraph", "safe_fallback"]]:
    """Leave backoff to LangGraph and finalize the last failed attempt normally."""
    try:
        return await _reason_once(state, runtime)
    except TransientLLMError:
        if getattr(runtime.execution_info, "node_attempt", 1) < SUPERVISOR_MAX_ATTEMPTS:
            raise
        if runtime.context.cancel_event is not None and runtime.context.cancel_event.is_set():
            raise asyncio.CancelledError("Supervisor reasoning cancelled.") from None
        block = {
            "tool": "agent_reason",
            "rule": "model_retries_exhausted",
            "reason": "模型服务暂时不可用，未能完成本次请求。请稍后重试。",
        }
        emit_stream_event(runtime.stream_writer, "hook_block", block)
        return Command(
            update={"guard_events": [*(state.get("guard_events") or []), block]},
            goto="safe_fallback",
        )


async def _reason_once(
    state: StudioGraphState,
    runtime: Runtime[StudioRuntimeContext],
) -> Command[Literal["dispatch_tools", "run_verification_subgraph", "safe_fallback"]]:
    """Supervisor autonomous reasoning node supporting Direct Answer, Direct Tools, and Agent Delegation."""
    t0 = time.perf_counter()
    start_ms = time.time_ns() // 1_000_000
    ctx = runtime.context
    if ctx.cancel_event is not None and ctx.cancel_event.is_set():
        raise asyncio.CancelledError("Supervisor reasoning cancelled.")

    budget = dict(state.get("budget") or {})
    turns_used = int(budget.get("turns_used", 0))
    max_turns = int(budget.get("max_turns", ctx.max_turns))
    max_tok_budget = int(budget.get("max_token_budget", ctx.max_token_budget))
    if turns_used >= max_turns or ctx.tracer.usage.total_tokens >= max_tok_budget:
        return Command(goto="safe_fallback")

    ctx.tracer.record_attempt(
        "studio.agent_reason",
        turns_used,
        getattr(getattr(runtime, "execution_info", None), "node_attempt", 1),
    )
    system_prompt = _build_full_system_prompt(ctx)
    has_rich_evidence = bool(state.get("task_results")) or int(budget.get("tool_calls_used", 0)) >= 4
    soft_wrap_up = has_rich_evidence and (
        ctx.tracer.usage.total_tokens >= int(max_tok_budget * 0.55)
        or (bool(state.get("task_results")) and max_turns >= 6 and turns_used >= 5)
        or (max_turns >= 4 and turns_used >= max_turns - 2)
        or int(budget.get("tool_calls_used", 0))
        >= max(4, int(budget.get("max_tool_calls", ctx.max_tool_calls)) - 2)
    )
    if soft_wrap_up:
        submit_spec = STUDIO_TOOL_REGISTRY.get("submit_assistant_answer")
        scoped_tools = (submit_spec.to_openai_schema(),) if submit_spec else ()
        system_prompt += (
            "\n\n【预算收尾指令】你已收集到核心数据与知识证据，本轮禁止再发起额外查询或委派，"
            "请立即整合所有已获取证据与数据限制，直接调用 `submit_assistant_answer` 提交最终答复。"
        )
    else:
        scoped_tools = STUDIO_TOOL_REGISTRY.for_agent(
            "supervisor", data_source=ctx.data_source
        ).openai_schemas()
    raw_messages = list(state.get("messages") or [])

    try:
        projection = await ctx.context_manager.prepare_for_llm(
            raw_messages,
            system_prompt=system_prompt,
            tools=scoped_tools,
            llm=ctx.llm,
            tracer=ctx.tracer,
            turn=turns_used,
            cancel_event=ctx.cancel_event,
        )
    except ContextBudgetError:
        block = {
            "tool": "agent_reason",
            "rule": "context_budget_exceeded",
            "reason": "当前问题和必要工具信息超出上下文预算。",
        }
        emit_stream_event(runtime.stream_writer, "hook_block", block)
        return Command(
            update={"guard_events": [*(state.get("guard_events") or []), block]},
            goto="safe_fallback",
        )
    if projection.compacted:
        budget["compactions"] = int(budget.get("compactions", 0)) + 1

    req = LLMRequest(
        model=ctx.llm.model,
        system_prompt=system_prompt,
        messages=projection.projected_messages,
        tools=scoped_tools,
    )
    resp = await ctx.tracer.complete(
        ctx.llm,
        req,
        node="studio.agent_reason",
        agent_name="supervisor",
        turn=turns_used,
        cancel_event=ctx.cancel_event,
    )
    budget["turns_used"] = turns_used + 1
    budget["llm_calls"] = ctx.tracer.model_calls
    assistant_msg = ChatMessage(
        role="assistant",
        content=resp.content,
        tool_calls=resp.tool_calls,
    )
    if projection.compacted and projection.compacted_history is not None:
        messages_update: Any = Overwrite([*projection.compacted_history, assistant_msg.to_dict()])
    else:
        messages_update = [assistant_msg.to_dict()]

    ctx.tracer.record(
        kind="node_exec",
        name="studio.agent_reason",
        start_ms=start_ms,
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        turn=turns_used,
        attributes={"agent_name": "supervisor", "tool_call_count": len(resp.tool_calls)},
    )

    update: dict[str, Any] = {
        "messages": messages_update,
        "budget": budget,
        "usage": ctx.tracer.usage.to_dict(),
    }

    if resp.tool_calls:
        batch_size = len(resp.tool_calls)
        update["pending_tool_calls"] = [
            {**tc.to_dict(), "_batch_size": batch_size} for tc in resp.tool_calls
        ]
        return Command(update=update, goto="dispatch_tools")

    # Mode 1 Direct Answer fast-path: plain-text response with zero tool calls and zero prior guard blocks
    # still passes through deterministic verification_subgraph so unverified factual drafts are never leaked!
    plain_text = resp.content.strip()
    if (
        plain_text
        and int(budget.get("tool_calls_used", 0)) == 0
        and not (state.get("guard_events") or [])
        and not (state.get("tool_events") or [])
    ):
        update["pending_submission"] = {
            "intent": "general_chat",
            "answer_markdown": plain_text,
            "citation_ids": [],
            "evidence_ids": [],
            "rule_ids": [],
            "entry_paths": [],
            "follow_up_suggestions": [],
            "_tool_call_id": "",
            "_direct_plain_text": True,
        }
        return Command(update=update, goto="run_verification_subgraph")

    return Command(update=update, goto="safe_fallback")


def dispatch_tools_node(
    state: StudioGraphState,
    runtime: Runtime[StudioRuntimeContext],
) -> Command[Any]:
    """
    Validate guards & budgets, route submission to verification, or fan out ALL ready tool calls
    and Specialist Agent delegations in parallel via native LangGraph `Send("execute_worker", ...)`.
    """
    ctx = runtime.context
    if ctx.cancel_event is not None and ctx.cancel_event.is_set():
        raise asyncio.CancelledError("Tool dispatch cancelled.")

    pending = list(state.get("pending_tool_calls") or [])
    if not pending:
        return Command(goto="agent_reason")

    budget = dict(state.get("budget") or {})
    turn_idx = max(0, int(budget.get("turns_used", 1)) - 1)
    executed_ids = set(state.get("executed_tool_call_ids") or [])

    # Single clean submission call -> route directly to Verification Subgraph
    if len(pending) == 1 and str(pending[0].get("name") or "") == "submit_assistant_answer":
        tc = pending[0]
        tool_id = str(tc.get("id") or "submit_0")
        args = dict(tc.get("arguments") or {})
        batch_size = int(tc.get("_batch_size", 1))
        decision = check_tool_preconditions(
            tool_name="submit_assistant_answer",
            arguments=args,
            batch_size=batch_size,
            trusted_creator_id=ctx.creator_id,
            trusted_user_role=ctx.user_role,
            search_rounds=int(state.get("search_rounds", 0)),
            max_search_rounds=int(budget.get("max_search_rounds", ctx.max_search_rounds)),
            tool_calls_used=int(budget.get("tool_calls_used", 0)),
            max_tool_calls=int(budget.get("max_tool_calls", ctx.max_tool_calls)),
        )
        emit_stream_event(
            runtime.stream_writer,
            "tool_start",
            {"tool": "submit_assistant_answer", "args_preview": "", "tool_call_id": tool_id},
        )
        if not decision.allowed:
            block = {
                "tool": "submit_assistant_answer",
                "rule": decision.rule,
                "reason": decision.reason,
            }
            emit_stream_event(runtime.stream_writer, "hook_block", block)
            emit_stream_event(
                runtime.stream_writer,
                "tool_end",
                {"tool": "submit_assistant_answer", "is_error": True, "op": None, "tool_call_id": tool_id},
            )
            return Command(
                update={
                    "pending_tool_calls": [],
                    "guard_events": [*(state.get("guard_events") or []), block],
                    "tool_events": [
                        *(state.get("tool_events") or []),
                        {"tool": "submit_assistant_answer", "is_error": True, "op": None},
                    ],
                    "messages": [
                        ChatMessage(
                            role="tool",
                            content=decision.reason,
                            tool_call_id=tool_id,
                            tool_name="submit_assistant_answer",
                            is_error=True,
                        ).to_dict()
                    ],
                },
                goto="agent_reason",
            )
        return Command(
            update={
                "pending_tool_calls": [],
                "pending_submission": {**args, "_tool_call_id": tool_id},
            },
            goto="run_verification_subgraph",
        )

    # Cap parallel wave width by `ctx.max_parallel_workers`; overflow runs in the next wave
    wave_cap = max(1, int(ctx.max_parallel_workers))
    wave = pending[:wave_cap]
    remaining = pending[wave_cap:]
    batch_id = f"b_{uuid.uuid4().hex[:8]}"
    existing_ev_len = len(state.get("data_evidences") or [])
    existing_chart_ids = [
        str(c.get("chart_id") or "") for c in (state.get("charts") or []) if c.get("chart_id")
    ]
    current_plan = state.get("execution_plan") or {}
    current_depth = int(state.get("delegation_depth") or 0)
    tool_calls_used = int(budget.get("tool_calls_used", 0))
    max_tool_calls = int(budget.get("max_tool_calls", ctx.max_tool_calls))
    search_rounds = int(state.get("search_rounds", 0))
    max_search_rounds = int(budget.get("max_search_rounds", ctx.max_search_rounds))

    shared_snapshot: dict[str, Any] = {
        "question": str(state.get("question") or ""),
        "search_rounds": search_rounds,
        "max_search_rounds": max_search_rounds,
        "first_scope": state.get("first_scope"),
        "focused_parts": list(state.get("focused_parts") or []),
        "prior_searches": dict(state.get("prior_searches") or {}),
        "executed_queries": list(state.get("executed_queries") or []),
        "retrieved_citations": dict(state.get("retrieved_citations") or {}),
        "supported_refs": list(state.get("supported_refs") or []),
        "rewrite_refs": list(state.get("rewrite_refs") or []),
        "retrieval_traces": list(state.get("retrieval_traces") or []),
        "verified_numbers": list(state.get("verified_numbers") or []),
        "eligibility_present": bool(state.get("eligibility_assessments")),
        "analytics_present": bool(state.get("diagnosis_reports") or state.get("charts")),
        "rewrite_attempted": any(
            t.get("strategy") == "rewrite" for t in (state.get("retrieval_traces") or [])
        ),
        "diagnosis_reports": list(state.get("diagnosis_reports") or []),
        "existing_chart_ids": existing_chart_ids,
        "data_evidences": list(state.get("data_evidences") or []),
        "charts": list(state.get("charts") or []),
        "analysis_context": dict(state.get("analysis_context") or {}),
        "execution_plan": state.get("execution_plan"),
        "plan_id": current_plan.get("plan_id"),
        "delegation_depth": current_depth,
    }

    sends: list[Send] = []
    projected_tool_calls = tool_calls_used
    projected_search_rounds = search_rounds
    analytics_offset = 0

    for idx, tc in enumerate(wave):
        tool_id = str(tc.get("id") or f"call_{idx}")
        tool_name = str(tc.get("name") or "")
        args = dict(tc.get("arguments") or {})
        batch_size = int(tc.get("_batch_size", len(pending)))
        args_preview = (
            "" if tool_name == "submit_assistant_answer" else json.dumps(args, ensure_ascii=False)[:180]
        )
        emit_stream_event(
            runtime.stream_writer,
            "tool_start",
            {
                "tool": tool_name,
                "args_preview": args_preview,
                "tool_call_id": tool_id,
                "parallel": len(wave) > 1,
            },
        )

        # Idempotency check after checkpoint resume
        if tool_id in executed_ids:
            pre_blocked: dict[str, Any] | None = {
                "tool": tool_name,
                "rule": "duplicate_tool_call_id",
                "reason": f"Tool call '{tool_id}' was already executed; skipped for idempotency.",
            }
        else:
            decision = check_tool_preconditions(
                tool_name=tool_name,
                arguments=args,
                batch_size=batch_size,
                trusted_creator_id=ctx.creator_id,
                trusted_user_role=ctx.user_role,
                search_rounds=projected_search_rounds,
                max_search_rounds=max_search_rounds,
                tool_calls_used=projected_tool_calls,
                max_tool_calls=max_tool_calls,
            )
            pre_blocked = (
                None
                if decision.allowed
                else {"tool": tool_name, "rule": decision.rule, "reason": decision.reason}
            )
            spec = STUDIO_TOOL_REGISTRY.get(tool_name)
            if (
                pre_blocked is None
                and spec is not None
                and spec.route.startswith("agent:")
                and current_depth >= ctx.max_delegation_depth
            ):
                pre_blocked = {
                    "tool": tool_name,
                    "rule": "max_delegation_depth",
                    "reason": (
                        f"Maximum specialist agent delegation depth ({ctx.max_delegation_depth}) reached. "
                        "Synthesize collected evidence instead of delegating deeper."
                    ),
                }
            if pre_blocked is None:
                projected_tool_calls += 1
                if tool_name == "search_platform_knowledge":
                    projected_search_rounds += 1

        ev_seq_offset = existing_ev_len + 1 + analytics_offset
        if tool_name in {"delegate_to_data_agent", "run_autonomous_analysis"}:
            analytics_offset += 8
        elif (
            STUDIO_TOOL_REGISTRY.get(tool_name) is not None
            and STUDIO_TOOL_REGISTRY.get(tool_name).route == "analytics"  # type: ignore[union-attr]
        ):
            analytics_offset += 1

        worker_snapshot = {**shared_snapshot, "evidence_seq_start": ev_seq_offset}
        sends.append(
            Send(
                "execute_worker",
                {
                    "call_index": idx,
                    "tool_call_id": tool_id,
                    "tool_name": tool_name,
                    "arguments": args,
                    "batch_id": batch_id,
                    "batch_size": len(wave),
                    "turn_idx": turn_idx,
                    "evidence_seq_offset": ev_seq_offset,
                    "_verification_recheck": bool(tc.get("_verification_recheck", False)),
                    "pre_blocked": pre_blocked,
                    "snapshot": worker_snapshot,
                },
            )
        )

    return Command(
        update={
            "pending_tool_calls": remaining,
            "worker_results": Overwrite([]),
            "active_batch_meta": {
                "batch_id": batch_id,
                "turn_idx": turn_idx,
                "size": len(wave),
                "started_perf": time.perf_counter(),
            },
        },
        goto=sends,
    )


def _verification_input(
    state: StudioGraphState, sub: dict[str, Any], ctx: StudioRuntimeContext
) -> dict[str, Any]:
    budget = state.get("budget") or {}
    return {
        "question": str(state.get("question") or ""),
        "submission": sub,
        "retrieved_citations": dict(state.get("retrieved_citations") or {}),
        "supported_refs": list(state.get("supported_refs") or []),
        "rewrite_refs": list(state.get("rewrite_refs") or []),
        "retrieval_traces": list(state.get("retrieval_traces") or []),
        "search_rounds": int(state.get("search_rounds", 0)),
        "max_search_rounds": int(budget.get("max_search_rounds", ctx.max_search_rounds)),
        "eligibility_assessments": list(state.get("eligibility_assessments") or []),
        "diagnosis_reports": list(state.get("diagnosis_reports") or []),
        "data_evidences": list(state.get("data_evidences") or []),
        "hypotheses": list(state.get("hypotheses") or []),
        "charts": list(state.get("charts") or []),
        "analytics_counters": dict(state.get("analytics_counters") or {}),
        "verified_numbers": list(state.get("verified_numbers") or []),
        "task_results": dict(state.get("task_results") or {}),
        "evidence_store": dict(state.get("evidence_store") or {}),
        "execution_mode": str(state.get("execution_mode") or "direct_answer"),
    }


async def run_verification_subgraph_node(
    state: StudioGraphState,
    runtime: Runtime[StudioRuntimeContext],
) -> Command[Literal["finalize_answer", "agent_reason", "dispatch_tools", "safe_fallback"]]:
    """Invoke Answer Fact-Checking & Reflection Subgraph; route to finalize, revision, or fallback."""
    t0 = time.perf_counter()
    start_ms = time.time_ns() // 1_000_000
    ctx = runtime.context
    sub = dict(state.get("pending_submission") or {})
    tool_id = str(sub.pop("_tool_call_id", "submit_0"))
    is_direct_plain = bool(sub.pop("_direct_plain_text", False))
    budget = dict(state.get("budget") or {})
    turn_idx = max(0, int(budget.get("turns_used", 1)) - 1)
    guard_events = list(state.get("guard_events") or [])
    tool_events = list(state.get("tool_events") or [])

    ver_input = _verification_input(state, sub, ctx)
    from creator_ops.graphs.verification_subgraph import get_verification_subgraph

    ver_out = await get_verification_subgraph().ainvoke(ver_input, context=ctx)
    verdict = dict(ver_out.get("verdict") or {})
    dur_ms = (time.perf_counter() - t0) * 1000.0

    if verdict.get("passed"):
        sanitized = dict(verdict.get("sanitized_submission") or sub)
        abstention = verdict.get("abstention")
        update: dict[str, Any] = {
            "pending_submission": None,
            "verification_result": verdict,
            "final_answer": sanitized,
            "used_fallback": False,
        }
        if not is_direct_plain:
            ev_entry: dict[str, Any] = {
                "tool": "submit_assistant_answer",
                "is_error": False,
                "op": "submit_assistant_answer",
            }
            if abstention:
                ev_entry["abstention"] = abstention
            tool_events.append(ev_entry)
            ctx.tracer.record(
                kind="tool_exec",
                name="submit_assistant_answer",
                status="ok",
                start_ms=start_ms,
                duration_ms=dur_ms,
                turn=turn_idx,
            )
            emit_stream_event(
                runtime.stream_writer,
                "tool_end",
                {"tool": "submit_assistant_answer", "is_error": False, "op": "submit_assistant_answer"},
            )
            ok_msg = ChatMessage(
                role="tool",
                content=f"Submitted verified answer (outcome={verdict.get('outcome')}). Task complete.",
                tool_call_id=tool_id,
                tool_name="submit_assistant_answer",
                is_error=False,
            )
            update["tool_events"] = tool_events
            update["messages"] = [ok_msg.to_dict()]
        return Command(update=update, goto="finalize_answer")

    # Plain-text unverified response fails closed immediately (never leaks rejected draft)
    if is_direct_plain:
        return Command(
            update={"pending_submission": None, "verification_result": verdict},
            goto="safe_fallback",
        )

    violations = list(verdict.get("violations") or [])
    first_v = (
        violations[0] if violations else {"rule": "verification_failed", "reason": "核验未通过"}
    )
    block = {
        "tool": "submit_assistant_answer",
        "rule": str(first_v["rule"]),
        "reason": str(first_v["reason"]),
    }
    guard_events.append(block)
    tool_events.append({"tool": "submit_assistant_answer", "is_error": True, "op": None})
    ctx.tracer.record(
        kind="tool_exec",
        name="submit_assistant_answer",
        status="blocked",
        start_ms=start_ms,
        duration_ms=dur_ms,
        turn=turn_idx,
    )
    emit_stream_event(runtime.stream_writer, "hook_block", block)
    emit_stream_event(
        runtime.stream_writer,
        "tool_end",
        {"tool": "submit_assistant_answer", "is_error": True, "op": None},
    )

    corrections = int(budget.get("correction_attempts", 0)) + 1
    budget["correction_attempts"] = corrections
    max_corr = int(budget.get("max_correction_attempts", ctx.max_correction_attempts))
    turns_used = int(budget.get("turns_used", 0))
    max_turns = int(budget.get("max_turns", ctx.max_turns))

    err_msg = ChatMessage(
        role="tool",
        content=str(verdict.get("feedback") or first_v["reason"]),
        tool_call_id=tool_id,
        tool_name="submit_assistant_answer",
        is_error=True,
    )
    next_node: Literal["agent_reason", "dispatch_tools", "safe_fallback"] = (
        "safe_fallback" if (corrections >= max_corr or turns_used >= max_turns) else "agent_reason"
    )
    updates: dict[str, Any] = {"messages": [err_msg.to_dict()]}
    if (
        next_node == "agent_reason"
        and verdict.get("outcome") == "targeted_retrieve"
        and ctx.auto_rag_followup
        and not budget.get("verification_rechecks")
        and int(budget.get("tool_calls_used", 0)) < ctx.max_tool_calls
        and int(state.get("search_rounds", 0)) < ctx.max_search_rounds
    ):
        missing = next(iter(state.get("missing_info") or []), {})
        query = str(missing.get("field") or state.get("question") or "")
        scope = dict(state.get("first_scope") or {})
        args = {
            k: scope[k]
            for k in (
                "client_platform",
                "client_version",
                "effective_on",
                "include_superseded_for_history",
            )
            if k in scope
        }
        lookup = ToolCall(
            f"verify_search_{corrections}", "search_platform_knowledge", {**args, "query": query}
        )
        updates["messages"].append(ChatMessage(role="assistant", tool_calls=(lookup,)).to_dict())
        updates["pending_tool_calls"] = [{**lookup.to_dict(), "_verification_recheck": True}]
        budget["verification_rechecks"] = 1
        next_node = "dispatch_tools"

    return Command(
        update={
            "pending_submission": None,
            "verification_result": verdict,
            "guard_events": guard_events,
            "tool_events": tool_events,
            "budget": budget,
            **updates,
        },
        goto=next_node,
    )


async def safe_fallback_node(
    state: StudioGraphState,
    runtime: Runtime[StudioRuntimeContext],
) -> dict[str, Any]:
    """Fail-closed fallback returning verified partial specialist results when budget exhausts."""
    ctx = runtime.context
    assessments = list(state.get("eligibility_assessments") or [])
    counters = dict(state.get("analytics_counters") or {})
    budget = state.get("budget") or {}
    corrections = int(budget.get("correction_attempts", 0))
    exhausted = corrections >= int(budget.get("max_correction_attempts", ctx.max_correction_attempts))
    blocks = state.get("guard_events") or []
    messages = state.get("messages") or []
    stopped_after_rejection = (
        bool(blocks)
        and blocks[-1].get("rule") == "unverified_eligibility_number"
        and len(messages) >= 2
        and messages[-2].get("tool_name") == "submit_assistant_answer"
        and messages[-2].get("is_error")
        and messages[-1].get("role") == "assistant"
        and not messages[-1].get("tool_calls")
    )
    if blocks and blocks[-1].get("rule") == "model_retries_exhausted":
        return {
            "used_fallback": True,
            "final_answer": {
                "intent": "clarification",
                "answer_markdown": blocks[-1]["reason"],
                "citation_ids": [],
                "rule_ids": [],
                "entry_paths": [],
                "follow_up_suggestions": [],
            },
        }
    if assessments and corrections > 0 and (exhausted or stopped_after_rejection):
        from creator_ops.graphs.verification_subgraph import get_verification_subgraph
        from creator_ops.nodes.eligibility_nodes import current_account_submission

        candidate = current_account_submission(str(state.get("question") or ""), assessments, ctx)
        if candidate is not None:
            recovery = await get_verification_subgraph().ainvoke(
                _verification_input(state, candidate, ctx), context=ctx
            )
            checked = dict(recovery.get("verdict") or {})
            if checked.get("passed") and checked.get("outcome") == "approved":
                return {
                    "verification_result": {**checked, "source": "rule_engine"},
                    "final_answer": checked["sanitized_submission"],
                    "used_fallback": True,
                    "tool_events": [
                        *(state.get("tool_events") or []),
                        {
                            "tool": "evaluate_eligibility",
                            "is_error": False,
                            "op": "verified_account_summary",
                        },
                    ],
                }

    if assessments:
        intent = "goal_assessment"
    elif state.get("diagnosis_reports") or int(counters.get("video_diagnosis_called", 0)) > 0:
        intent = "video_diagnosis"
    elif int(counters.get("follower_trends_called", 0)) > 0:
        intent = "account_analysis"
    elif int(counters.get("content_insights_called", 0)) > 0:
        intent = "content_strategy"
    elif state.get("data_evidences"):
        intent = "data_analysis"
    else:
        intent = "clarification"

    # If execution budget exhausted after Specialist Agents produced verified partial results,
    # preserve those reliable findings & explicitly list what remains uncompleted.
    task_results = dict(state.get("task_results") or {})
    turns_exhausted = int(budget.get("turns_used", 0)) >= int(budget.get("max_turns", ctx.max_turns))
    tok_exhausted = ctx.tracer.usage.total_tokens >= int(
        budget.get("max_token_budget", ctx.max_token_budget)
    )
    if (turns_exhausted or tok_exhausted) and task_results and corrections == 0:
        lines = ["当前请求达到执行预算上限，以下为已完成并可溯源的部分结果："]
        ev_ids: list[str] = []
        cit_ids: list[str] = []
        uncompleted: list[str] = []
        for tr in task_results.values():
            st = str(tr.get("status") or "")
            ag = str(tr.get("agent_name") or "")
            if st in {"completed", "partial"} and tr.get("summary"):
                lines.append(f"\n### {ag} 已完成部分\n{tr['summary']}")
                for eid in tr.get("evidence_ids") or []:
                    if str(eid).startswith("P"):
                        cit_ids.append(str(eid))
                    else:
                        ev_ids.append(str(eid))
            else:
                uncompleted.append(f"{ag}（状态：{st}，{tr.get('error') or '未完成'}）")
        if uncompleted:
            lines.append("\n### 未完成部分\n- " + "\n- ".join(uncompleted))
        else:
            lines.append("\n### 未完成部分\n- 尚未完成最终综合整理与核验，请缩小问题范围或继续追问。")
        return {
            "used_fallback": True,
            "final_answer": {
                "intent": intent,
                "answer_markdown": "\n".join(lines),
                "citation_ids": list(dict.fromkeys(cit_ids)),
                "evidence_ids": list(dict.fromkeys(ev_ids)),
                "rule_ids": [str(a["rule_id"]) for a in assessments if a.get("rule_id")],
                "entry_paths": [],
                "follow_up_suggestions": [],
            },
        }

    answer_md = "当前没有通过核验的完整答复，无法确认。请补充具体操作或规则名称。"
    if any(
        block.get("rule") == "context_budget_exceeded" for block in state.get("guard_events") or []
    ):
        answer_md = "当前问题和必要工具信息超出上下文预算。请缩短问题或分开提问。"

    return {
        "used_fallback": True,
        "final_answer": {
            "intent": intent,
            "answer_markdown": answer_md,
            "citation_ids": [],
            "rule_ids": [str(a["rule_id"]) for a in assessments if a.get("rule_id")],
            "entry_paths": [],
            "follow_up_suggestions": [],
        },
    }


def finalize_answer_node(
    state: StudioGraphState,
    runtime: Runtime[StudioRuntimeContext],
) -> dict[str, Any]:
    """Stream verified answer markdown tokens, update delivered history & verified long-term memory."""
    ctx = runtime.context
    final = dict(state.get("final_answer") or {})
    answer_md = str(final.get("answer_markdown") or "")
    if answer_md:
        chunk_size = 48
        for idx in range(0, len(answer_md), chunk_size):
            emit_stream_event(
                runtime.stream_writer,
                "token",
                {"delta": answer_md[idx : idx + chunk_size]},
            )
    history = list(state.get("delivered_history") or [])
    question = str(state.get("question") or "")
    history.extend(
        [
            ChatMessage(role="user", content=question).to_dict(),
            ChatMessage(role="assistant", content=answer_md).to_dict(),
        ]
    )
    history = ctx.context_manager.trim_delivered_history(history)
    persisted_ac = dict(state.get("analysis_context") or {})

    # Write ONLY explicit user preferences & verified tool analysis snapshots (never unverified inferences!)
    if (
        ctx.enable_long_term_memory
        and ctx.long_term_memory is not None
        and not bool(state.get("used_fallback", False))
    ):
        try:
            for mtype, key, val in extract_explicit_user_memories(question):
                ctx.long_term_memory.upsert_memory(
                    creator_id=ctx.creator_id,
                    user_id=ctx.user_id or ctx.creator_id,
                    memory_type=mtype,
                    key=key,
                    value=val,
                    source="user_explicit",
                )
            ev_ids = [
                str(e.get("evidence_id") or "")
                for e in (state.get("data_evidences") or [])
                if e.get("evidence_id")
            ]
            if ev_ids and persisted_ac:
                ctx.long_term_memory.save_analysis_snapshot(
                    creator_id=ctx.creator_id,
                    data_source=ctx.data_source,
                    data_version=ctx.data_version,
                    question=question,
                    summary=answer_md[:420],
                    analysis_context=persisted_ac,
                    evidence_ids=ev_ids,
                )
        except Exception:
            pass

    return {
        "delivered_history": history,
        "analysis_context": persisted_ac,
        "messages": Overwrite(history),
    }


__all__ = [
    "STUDIO_SYSTEM_PROMPT",
    "STUDIO_TOOL_REGISTRY",
    "agent_reason_node",
    "dispatch_tools_node",
    "finalize_answer_node",
    "get_active_agent_registry",
    "prepare_context_node",
    "run_verification_subgraph_node",
    "safe_fallback_node",
]
