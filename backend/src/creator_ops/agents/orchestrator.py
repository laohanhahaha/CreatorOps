"""LangGraph Send-based parallel execution engine, worker dispatcher, and fan-in state aggregator."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from contextlib import nullcontext
from functools import lru_cache
from typing import Any, Literal, TypedDict

from langgraph.runtime import Runtime
from langgraph.types import Command, Overwrite

from creator_ops.agents.protocol import (
    AgentBudget,
    AgentResult,
    AgentTask,
    ExecutionMode,
    PlanTaskItem,
    TaskPlan,
    UnifiedEvidence,
    merge_evidence_store,
    update_plan_with_replan,
    validate_evidence_store,
    validate_task_plan,
)
from creator_ops.agents.registry import AgentRegistry, build_default_agent_registry
from creator_ops.models import ChatMessage
from creator_ops.observability import emit_stream_event
from creator_ops.state import StudioGraphState, StudioRuntimeContext
from creator_ops.tools import (
    build_studio_tool_registry,
    execute_analyze_user_comments,
    execute_get_creator_profile,
    execute_skill_load,
    execute_skill_read_resource,
)

_DEFAULT_TOOL_REGISTRY = build_studio_tool_registry()


@lru_cache(maxsize=1)
def _default_agent_registry() -> AgentRegistry:
    return build_default_agent_registry()


def get_active_agent_registry(ctx: StudioRuntimeContext) -> AgentRegistry:
    if isinstance(ctx.agent_registry, AgentRegistry):
        return ctx.agent_registry
    return _default_agent_registry()


def compute_execution_mode(
    *,
    tool_calls_used: int,
    specialist_agents_invoked: list[str],
    task_results: dict[str, dict[str, Any]],
    execution_plan: dict[str, Any] | None,
    handoff_queue: list[dict[str, Any]],
    replan_count: int,
) -> ExecutionMode:
    """
    Dynamically determine current execution mode from observed actions (never locked upfront):
      - direct_answer: 0 external tools & 0 specialist agents
      - direct_tool_use: 1..N ordinary tools, 0 specialist agents, no multi-agent plan
      - single_agent_delegation: 1 specialist agent task without multi-agent plan/collaboration
      - multi_agent_collaboration: >=2 specialist agents, >=2 delegated tasks, multi-agent TaskPlan, or handoff/replan
    """
    distinct_specialists = [a for a in dict.fromkeys(specialist_agents_invoked) if a != "supervisor"]
    plan_tasks = list((execution_plan or {}).get("tasks") or [])
    plan_agents = {
        str(t.get("assigned_agent") or "")
        for t in plan_tasks
        if str(t.get("assigned_agent") or "") not in {"", "supervisor"}
    }
    if (
        len(distinct_specialists) >= 2
        or len(task_results) >= 2
        or len(plan_agents) >= 2
        or (len(plan_tasks) >= 2 and bool(distinct_specialists))
        or replan_count > 0
        or (bool(handoff_queue) and bool(distinct_specialists))
    ):
        return "multi_agent_collaboration"
    if len(distinct_specialists) == 1 or len(task_results) == 1:
        return "single_agent_delegation"
    if tool_calls_used > 0:
        return "direct_tool_use"
    return "direct_answer"


def _build_plan_tool_result(
    args: dict[str, Any],
    *,
    existing_plan_raw: dict[str, Any] | None,
    agent_registry: AgentRegistry,
) -> tuple[bool, str, dict[str, Any] | None, bool]:
    """Validate and construct/revise an on-demand DAG TaskPlan."""
    goal = str(args.get("goal") or "").strip()
    rationale = str(args.get("rationale") or "").strip()
    is_replan = bool(args.get("is_replan", False)) or (existing_plan_raw is not None)
    skip_ids = [str(x).strip() for x in (args.get("skip_task_ids") or []) if str(x).strip()]
    raw_tasks = list(args.get("tasks") or [])

    new_items = [
        PlanTaskItem(
            task_id=str(t.get("task_id") or f"t{idx}").strip(),
            objective=str(t.get("objective") or "").strip(),
            assigned_agent=str(t.get("assigned_agent") or "").strip(),
            dependencies=[str(d).strip() for d in (t.get("dependencies") or []) if str(d).strip()],
            tool_hint=str(t.get("tool_hint") or "").strip(),
            parameters=dict(t.get("parameters") or {}),
        )
        for idx, t in enumerate(raw_tasks, start=1)
        if isinstance(t, dict)
    ]

    existing = TaskPlan.from_dict(existing_plan_raw) if existing_plan_raw else None
    plan = update_plan_with_replan(
        existing if is_replan else None,
        goal=goal or (existing.goal if existing else "复合任务协作"),
        new_tasks=new_items,
        skip_task_ids=skip_ids,
        rationale=rationale,
    )
    validation = validate_task_plan(
        plan,
        known_agents=set(agent_registry.names()),
        known_tools=set(_DEFAULT_TOOL_REGISTRY.names()),
    )
    if not validation.valid:
        err_msg = "TaskPlan validation failed: " + "; ".join(validation.errors)
        return False, err_msg, None, False

    plan_dict = plan.to_dict()
    plan_dict["waves"] = [list(w) for w in validation.waves]
    summary_payload = {
        "status": "validated",
        "plan_id": plan.plan_id,
        "revision": plan.revision,
        "is_replan": is_replan and existing is not None,
        "waves": plan_dict["waves"],
        "tasks": [
            {
                "task_id": t.task_id,
                "assigned_agent": t.assigned_agent,
                "status": t.status,
                "dependencies": t.dependencies,
            }
            for t in plan.tasks
        ],
    }
    return True, json.dumps(summary_payload, ensure_ascii=False, separators=(",", ":")), plan_dict, (is_replan and existing is not None)


class WorkerPayload(TypedDict, total=False):
    """Input payload sent to a parallel Send worker node."""

    call_index: int
    tool_call_id: str
    tool_name: str
    arguments: dict[str, Any]
    batch_id: str
    batch_size: int
    turn_idx: int
    evidence_seq_offset: int
    _verification_recheck: bool
    pre_blocked: dict[str, Any] | None
    snapshot: dict[str, Any]


async def execute_worker_node(
    state: WorkerPayload,
    runtime: Runtime[StudioRuntimeContext],
) -> dict[str, Any]:
    """
    Native LangGraph Send worker executing ONE tool call or Specialist Agent delegation concurrently.
    Guarantees:
      - Per-task timeout & cancellation protection
      - Exception isolation (one failing branch never crashes sibling Send workers)
      - Structured output returned into the `worker_results` Reducer channel with `call_index`
    """
    payload = state
    ctx = runtime.context
    if ctx.cancel_event is not None and ctx.cancel_event.is_set():
        raise asyncio.CancelledError("Worker execution cancelled.")

    t0 = time.perf_counter()
    start_ms = time.time_ns() // 1_000_000
    call_index = int(payload.get("call_index", 0))
    tool_id = str(payload.get("tool_call_id") or f"call_{call_index}")
    tool_name = str(payload.get("tool_name") or "")
    args = dict(payload.get("arguments") or {})
    turn_idx = int(payload.get("turn_idx", 0))
    batch_id = str(payload.get("batch_id") or "")
    batch_size = int(payload.get("batch_size", 1))
    snapshot = dict(payload.get("snapshot") or {})

    # Pre-blocked by security/budget guard or duplicate idempotent skip
    pre_blocked = payload.get("pre_blocked")
    if isinstance(pre_blocked, dict):
        block: dict[str, Any] = dict(pre_blocked)
        ctx.tracer.record(
            kind="tool_exec",
            name=tool_name,
            status="blocked",
            start_ms=start_ms,
            duration_ms=0.0,
            turn=turn_idx,
            attributes={"tool_name": tool_name, "parallel_batch_id": batch_id},
        )
        emit_stream_event(runtime.stream_writer, "hook_block", block)
        emit_stream_event(
            runtime.stream_writer,
            "tool_end",
            {"tool": tool_name, "is_error": True, "op": None, "tool_call_id": tool_id},
        )
        return {
            "worker_results": [
                {
                    "call_index": call_index,
                    "tool_call_id": tool_id,
                    "tool_name": tool_name,
                    "kind": "blocked",
                    "is_error": True,
                    "content": str(block.get("reason") or "Blocked by guard."),
                    "guard_block": block,
                    "duration_ms": 0.0,
                    "counts_against_budget": False,
                }
            ]
        }

    spec = _DEFAULT_TOOL_REGISTRY.get(tool_name)
    agent_registry = get_active_agent_registry(ctx)
    if spec is None:
        err_text = f"Unknown tool '{tool_name}'."
        emit_stream_event(
            runtime.stream_writer,
            "tool_end",
            {"tool": tool_name, "is_error": True, "op": None, "tool_call_id": tool_id},
        )
        return {
            "worker_results": [
                {
                    "call_index": call_index,
                    "tool_call_id": tool_id,
                    "tool_name": tool_name,
                    "kind": "error",
                    "is_error": True,
                    "content": err_text,
                    "duration_ms": 0.0,
                    "counts_against_budget": False,
                }
            ]
        }

    timeout_sec = max(2.0, float(spec.timeout_sec or ctx.worker_timeout_sec))

    try:
        # 1) Specialist Agent delegation (Agents as Tools!)
        if spec.route.startswith("agent:"):
            target_agent = spec.route.split(":", 1)[1]
            agent_spec = agent_registry.get(target_agent)
            if agent_spec is None or agent_spec.runner is None:
                raise ValueError(f"Specialist agent '{target_agent}' is not registered.")

            task_id = str(args.get("task_id") or f"{target_agent[:2]}_{uuid.uuid4().hex[:8]}")
            objective = str(args.get("objective") or snapshot.get("question") or "").strip()
            task = AgentTask(
                task_id=task_id,
                parent_task_id=str(snapshot.get("plan_id") or "") or None,
                objective=objective,
                assigned_agent=target_agent,
                context={k: v for k, v in args.items() if k not in {"objective", "task_id"}},
                constraints=dict(args.get("constraints") or {}),
                budget=AgentBudget(
                    max_turns=agent_spec.execution_budget.max_turns,
                    max_tool_calls=agent_spec.execution_budget.max_tool_calls,
                    max_tokens=agent_spec.execution_budget.max_tokens,
                    timeout_sec=min(agent_spec.timeout_sec, ctx.worker_timeout_sec),
                    max_delegation_depth=ctx.max_delegation_depth,
                ),
                delegation_depth=int(snapshot.get("delegation_depth", 0)) + 1,
            )
            emit_stream_event(
                runtime.stream_writer,
                "agent_start",
                {
                    "task_id": task.task_id,
                    "agent_name": target_agent,
                    "display_name": agent_spec.display_name,
                    "objective": objective[:160],
                    "parallel": batch_size > 1,
                },
            )
            agent_res: AgentResult = await agent_spec.runner(task, ctx, snapshot)
            dur_ms = (time.perf_counter() - t0) * 1000.0
            is_err = agent_res.status in {"failed", "timeout", "cancelled"}
            emit_stream_event(
                runtime.stream_writer,
                "agent_end",
                {
                    "task_id": task.task_id,
                    "agent_name": target_agent,
                    "display_name": agent_spec.display_name,
                    "status": agent_res.status,
                    "latency_ms": round(dur_ms, 2),
                    "steps_executed": agent_res.steps_executed,
                    "evidence_ids": list(agent_res.evidence_ids),
                    "tools_used": list(agent_res.tools_used),
                    "summary": agent_res.summary[:220],
                    "limitations": list(agent_res.limitations),
                },
            )
            for ho in agent_res.followup_requests:
                emit_stream_event(runtime.stream_writer, "handoff", ho.to_dict())
            emit_stream_event(
                runtime.stream_writer,
                "tool_end",
                {
                    "tool": tool_name,
                    "is_error": is_err,
                    "op": target_agent,
                    "tool_call_id": tool_id,
                    "agent_name": target_agent,
                },
            )
            return {
                "worker_results": [
                    {
                        "call_index": call_index,
                        "tool_call_id": tool_id,
                        "tool_name": tool_name,
                        "kind": "agent_delegation",
                        "agent_name": target_agent,
                        "task_id": task.task_id,
                        "is_error": is_err,
                        "op": target_agent,
                        "content": json.dumps(
                            agent_res.compact_for_supervisor(), ensure_ascii=False, separators=(",", ":")
                        ),
                        "agent_result": agent_res.to_dict(),
                        "duration_ms": round(dur_ms, 2),
                        "counts_against_budget": True,
                    }
                ]
            }

        # 2) On-demand DAG Task Planning tool
        if spec.route == "plan":
            ok, text, plan_dict, is_replan = _build_plan_tool_result(
                args,
                existing_plan_raw=snapshot.get("execution_plan"),
                agent_registry=agent_registry,
            )
            dur_ms = (time.perf_counter() - t0) * 1000.0
            ctx.tracer.record(
                kind="tool_exec",
                name=tool_name,
                status="ok" if ok else "error",
                start_ms=start_ms,
                duration_ms=dur_ms,
                turn=turn_idx,
                attributes={"tool_name": tool_name, "plan_id": plan_dict["plan_id"] if plan_dict else None},
            )
            if ok and plan_dict is not None:
                ctx.tracer.plan_id = plan_dict["plan_id"]
                if is_replan:
                    ctx.tracer.replan_count += 1
                    emit_stream_event(
                        runtime.stream_writer,
                        "replan",
                        {
                            "plan_id": plan_dict["plan_id"],
                            "revision": plan_dict["revision"],
                            "rationale": plan_dict.get("rationale", ""),
                            "tasks": plan_dict.get("tasks", []),
                        },
                    )
                emit_stream_event(runtime.stream_writer, "plan_update", plan_dict)
            emit_stream_event(
                runtime.stream_writer,
                "tool_end",
                {"tool": tool_name, "is_error": not ok, "op": "create_task_plan", "tool_call_id": tool_id},
            )
            return {
                "worker_results": [
                    {
                        "call_index": call_index,
                        "tool_call_id": tool_id,
                        "tool_name": tool_name,
                        "kind": "plan",
                        "is_error": not ok,
                        "op": "create_task_plan",
                        "content": text,
                        "execution_plan": plan_dict,
                        "is_replan": is_replan,
                        "duration_ms": round(dur_ms, 2),
                        "counts_against_budget": True,
                    }
                ]
            }

        # 3) Ordinary RAG knowledge search tool (uses existing compiled rag_subgraph)
        if spec.route == "rag":
            query = str(args.get("query") or "").strip()
            if not query:
                emit_stream_event(
                    runtime.stream_writer,
                    "tool_end",
                    {"tool": tool_name, "is_error": True, "op": None, "tool_call_id": tool_id},
                )
                return {
                    "worker_results": [
                        {
                            "call_index": call_index,
                            "tool_call_id": tool_id,
                            "tool_name": tool_name,
                            "kind": "error",
                            "is_error": True,
                            "content": "Missing required argument 'query'.",
                            "duration_ms": 0.0,
                            "counts_against_budget": False,
                        }
                    ]
                }
            from creator_ops.graphs.rag_subgraph import get_rag_subgraph

            is_recheck = bool(payload.get("_verification_recheck"))
            base_rounds = int(snapshot.get("search_rounds", 0))
            max_rounds = (
                min(ctx.max_search_rounds, base_rounds + 1)
                if is_recheck
                else int(snapshot.get("max_search_rounds", ctx.max_search_rounds))
            )
            sub_input: dict[str, Any] = {
                "question": str(snapshot.get("question") or query),
                "requested_query": query,
                "requested_extras": list(args.get("extra_queries") or []),
                "requested_filter": {
                    "category": args.get("category"),
                    "client_platform": args.get("client_platform"),
                    "client_version": args.get("client_version"),
                    "user_role": args.get("user_role"),
                    "effective_on": args.get("effective_on"),
                    "include_superseded_for_history": bool(
                        args.get("include_superseded_for_history", False)
                    ),
                },
                "search_rounds": base_rounds,
                "max_search_rounds": max_rounds,
                "first_scope": snapshot.get("first_scope"),
                "focused_parts": list(snapshot.get("focused_parts") or []),
                "prior_searches": dict(snapshot.get("prior_searches") or {}),
                "executed_queries": list(snapshot.get("executed_queries") or []),
                "retrieved_citations": dict(snapshot.get("retrieved_citations") or {}),
                "supported_refs": list(snapshot.get("supported_refs") or []),
                "rewrite_refs": list(snapshot.get("rewrite_refs") or []),
                "retrieval_traces": list(snapshot.get("retrieval_traces") or []),
                "verified_numbers": list(snapshot.get("verified_numbers") or []),
                "eligibility_present": bool(snapshot.get("eligibility_present")),
                "analytics_present": bool(snapshot.get("analytics_present")),
                "subgraph_steps": 0,
                "rewrite_attempted": bool(snapshot.get("rewrite_attempted")),
            }
            sub_out = await asyncio.wait_for(
                get_rag_subgraph().ainvoke(sub_input, context=ctx),
                timeout=timeout_sec,
            )
            dur_ms = (time.perf_counter() - t0) * 1000.0
            details = dict(sub_out.get("tool_details") or {"op": "search_platform_knowledge"})
            ctx.tracer.record(
                kind="tool_exec",
                name=tool_name,
                status="ok",
                start_ms=start_ms,
                duration_ms=dur_ms,
                turn=turn_idx,
                attributes={"tool_name": tool_name, "parallel_batch_id": batch_id},
            )
            emit_stream_event(
                runtime.stream_writer,
                "tool_end",
                {"tool": tool_name, "is_error": False, "op": details.get("op"), "tool_call_id": tool_id},
            )
            return {
                "worker_results": [
                    {
                        "call_index": call_index,
                        "tool_call_id": tool_id,
                        "tool_name": tool_name,
                        "kind": "rag",
                        "is_error": False,
                        "op": details.get("op"),
                        "content": str(sub_out.get("tool_output_text") or ""),
                        "sub_out": dict(sub_out),
                        "duration_ms": round(dur_ms, 2),
                        "counts_against_budget": True,
                    }
                ]
            }

        # 4) On-demand Eligibility deterministic rule tool
        if spec.route == "eligibility":
            from creator_ops.graphs.eligibility_subgraph import get_eligibility_subgraph

            sub_input = {
                "question": str(snapshot.get("question") or ""),
                "rule_id": str(args.get("rule_id") or "creator_incentive_v2").strip(),
                "requested_creator_id": str(args.get("creator_id") or "").strip() or None,
            }
            sub_out = await asyncio.wait_for(
                get_eligibility_subgraph().ainvoke(sub_input, context=ctx),
                timeout=timeout_sec,
            )
            dur_ms = (time.perf_counter() - t0) * 1000.0
            is_err = bool(sub_out.get("error_message"))
            details = dict(sub_out.get("tool_details") or {"op": "evaluate_eligibility"})
            ctx.tracer.record(
                kind="tool_exec",
                name=tool_name,
                status="error" if is_err else "ok",
                start_ms=start_ms,
                duration_ms=dur_ms,
                turn=turn_idx,
                attributes={"tool_name": tool_name, "parallel_batch_id": batch_id},
            )
            emit_stream_event(
                runtime.stream_writer,
                "tool_end",
                {"tool": tool_name, "is_error": is_err, "op": details.get("op"), "tool_call_id": tool_id},
            )
            return {
                "worker_results": [
                    {
                        "call_index": call_index,
                        "tool_call_id": tool_id,
                        "tool_name": tool_name,
                        "kind": "eligibility",
                        "is_error": is_err,
                        "op": details.get("op"),
                        "content": str(sub_out.get("tool_output_text") or ""),
                        "sub_out": dict(sub_out),
                        "duration_ms": round(dur_ms, 2),
                        "counts_against_budget": True,
                    }
                ]
            }

        # 5) Analytics ordinary operators & legacy compat tools
        if spec.route == "analytics":
            from creator_ops.graphs.analytics_subgraph import get_analytics_subgraph

            sub_input = {
                "mode": "autonomous" if tool_name == "run_autonomous_analysis" else "operator",
                "question": str(snapshot.get("question") or ""),
                "tool_name": tool_name,
                "arguments": args,
                "existing_diagnosis_reports": list(snapshot.get("diagnosis_reports") or []),
                "existing_chart_ids": list(snapshot.get("existing_chart_ids") or []),
                "evidence_seq_start": int(payload.get("evidence_seq_offset", 1)),
                "analysis_context": dict(snapshot.get("analysis_context") or {}),
            }
            sub_out = await asyncio.wait_for(
                get_analytics_subgraph().ainvoke(sub_input, context=ctx),
                timeout=max(timeout_sec, 45.0 if tool_name == "run_autonomous_analysis" else timeout_sec),
            )
            dur_ms = (time.perf_counter() - t0) * 1000.0
            is_err = bool(sub_out.get("error_message"))
            details = dict(sub_out.get("tool_details") or {"op": tool_name})
            ctx.tracer.record(
                kind="tool_exec",
                name=tool_name,
                status="error" if is_err else "ok",
                start_ms=start_ms,
                duration_ms=dur_ms,
                turn=turn_idx,
                attributes={"tool_name": tool_name, "parallel_batch_id": batch_id},
            )
            emit_stream_event(
                runtime.stream_writer,
                "tool_end",
                {"tool": tool_name, "is_error": is_err, "op": details.get("op"), "tool_call_id": tool_id},
            )
            return {
                "worker_results": [
                    {
                        "call_index": call_index,
                        "tool_call_id": tool_id,
                        "tool_name": tool_name,
                        "kind": "analytics",
                        "is_error": is_err,
                        "op": details.get("op"),
                        "content": str(sub_out.get("tool_output_text") or ""),
                        "sub_out": dict(sub_out),
                        "duration_ms": round(dur_ms, 2),
                        "counts_against_budget": True,
                    }
                ]
            }

        # 6) On-demand Comment Analysis tool
        if spec.route == "comments":
            lock_cm = ctx.db_lock if ctx.db_lock is not None else nullcontext()
            with lock_cm:
                res = execute_analyze_user_comments(
                    ctx.repo,
                    trusted_creator_id=ctx.creator_id,
                    data_source=ctx.data_source,
                    args=args,
                )
            dur_ms = (time.perf_counter() - t0) * 1000.0
            ctx.tracer.record(
                kind="tool_exec",
                name=tool_name,
                status="error" if res.is_error else "ok",
                start_ms=start_ms,
                duration_ms=dur_ms,
                turn=turn_idx,
                attributes={"tool_name": tool_name, "parallel_batch_id": batch_id},
            )
            emit_stream_event(
                runtime.stream_writer,
                "tool_end",
                {"tool": tool_name, "is_error": res.is_error, "op": res.details.get("op"), "tool_call_id": tool_id},
            )
            return {
                "worker_results": [
                    {
                        "call_index": call_index,
                        "tool_call_id": tool_id,
                        "tool_name": tool_name,
                        "kind": "comments",
                        "is_error": res.is_error,
                        "op": res.details.get("op"),
                        "content": res.text,
                        "details": dict(res.details),
                        "duration_ms": round(dur_ms, 2),
                        "counts_against_budget": True,
                    }
                ]
            }

        # 7) Lightweight inline tools: skill_load, skill_read_resource, get_creator_profile
        nums: set[int] = set()
        if tool_name == "skill_load":
            res = execute_skill_load(ctx.skills, args)
        elif tool_name == "skill_read_resource":
            res = execute_skill_read_resource(ctx.skills, args)
        else:
            lock_cm = ctx.db_lock if ctx.db_lock is not None else nullcontext()
            with lock_cm:
                res, nums = execute_get_creator_profile(
                    ctx.repo,
                    trusted_creator_id=ctx.creator_id,
                    as_of_date=ctx.as_of_date,
                    args=args,
                    data_router=ctx.data_router,
                )
        dur_ms = (time.perf_counter() - t0) * 1000.0
        ctx.tracer.record(
            kind="tool_exec",
            name=tool_name,
            status="error" if res.is_error else "ok",
            start_ms=start_ms,
            duration_ms=dur_ms,
            turn=turn_idx,
            attributes={"tool_name": tool_name, "parallel_batch_id": batch_id},
        )
        emit_stream_event(
            runtime.stream_writer,
            "tool_end",
            {"tool": tool_name, "is_error": res.is_error, "op": res.details.get("op"), "tool_call_id": tool_id},
        )
        return {
            "worker_results": [
                {
                    "call_index": call_index,
                    "tool_call_id": tool_id,
                    "tool_name": tool_name,
                    "kind": "inline",
                    "is_error": res.is_error,
                    "op": res.details.get("op"),
                    "content": res.text,
                    "details": dict(res.details),
                    "verified_numbers": sorted(nums),
                    "duration_ms": round(dur_ms, 2),
                    "counts_against_budget": True,
                }
            ]
        }

    except TimeoutError:
        dur_ms = (time.perf_counter() - t0) * 1000.0
        err_text = f"Tool '{tool_name}' timed out after {timeout_sec:.1f}s."
        ctx.tracer.record(
            kind="tool_exec",
            name=tool_name,
            status="timeout",
            start_ms=start_ms,
            duration_ms=dur_ms,
            turn=turn_idx,
            error="timeout",
            attributes={"tool_name": tool_name, "parallel_batch_id": batch_id},
        )
        emit_stream_event(
            runtime.stream_writer,
            "tool_end",
            {"tool": tool_name, "is_error": True, "op": "timeout", "tool_call_id": tool_id},
        )
        return {
            "worker_results": [
                {
                    "call_index": call_index,
                    "tool_call_id": tool_id,
                    "tool_name": tool_name,
                    "kind": "timeout",
                    "is_error": True,
                    "op": "timeout",
                    "content": err_text,
                    "duration_ms": round(dur_ms, 2),
                    "counts_against_budget": True,
                }
            ]
        }
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        dur_ms = (time.perf_counter() - t0) * 1000.0
        err_text = f"Tool '{tool_name}' failed: {type(exc).__name__}: {exc}"
        ctx.tracer.record(
            kind="tool_exec",
            name=tool_name,
            status="error",
            start_ms=start_ms,
            duration_ms=dur_ms,
            turn=turn_idx,
            error=str(exc),
            attributes={"tool_name": tool_name, "parallel_batch_id": batch_id},
        )
        emit_stream_event(
            runtime.stream_writer,
            "tool_end",
            {"tool": tool_name, "is_error": True, "op": "error", "tool_call_id": tool_id},
        )
        return {
            "worker_results": [
                {
                    "call_index": call_index,
                    "tool_call_id": tool_id,
                    "tool_name": tool_name,
                    "kind": "error",
                    "is_error": True,
                    "op": "error",
                    "content": err_text,
                    "duration_ms": round(dur_ms, 2),
                    "counts_against_budget": True,
                }
            ]
        }


def _reconcile_data_evidences(
    existing: list[dict[str, Any]],
    incoming: list[dict[str, Any]],
    charts: list[dict[str, Any]],
    hypotheses: list[dict[str, Any]],
    content_text: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], str, dict[str, str]]:
    """Avoid E# ID collisions when parallel branches both generate DataEvidences."""
    existing_ids = {str(e.get("evidence_id") or "") for e in existing}
    next_seq = len(existing) + 1
    remap: dict[str, str] = {}
    out_evs: list[dict[str, Any]] = []

    for ev in incoming:
        old_id = str(ev.get("evidence_id") or "")
        new_id = old_id
        if not new_id or new_id in existing_ids or new_id in remap.values():
            while f"E{next_seq}" in existing_ids or f"E{next_seq}" in remap.values():
                next_seq += 1
            new_id = f"E{next_seq}"
            next_seq += 1
        if old_id and old_id != new_id:
            remap[old_id] = new_id
        out_evs.append({**ev, "evidence_id": new_id})
        existing_ids.add(new_id)

    if not remap:
        return out_evs, charts, hypotheses, content_text, remap

    # Apply deterministic ID remap to charts, hypotheses, and compact text returned to Supervisor
    remapped_charts = [
        {**ch, "evidence_id": remap.get(str(ch.get("evidence_id") or ""), ch.get("evidence_id"))}
        for ch in charts
    ]
    remapped_hyps = [
        {**h, "evidence_ids": [remap.get(str(e), str(e)) for e in (h.get("evidence_ids") or [])]}
        for h in hypotheses
    ]
    updated_text = content_text
    for old_id, new_id in sorted(remap.items(), key=lambda kv: -len(kv[0])):
        updated_text = updated_text.replace(f'"{old_id}"', f'"{new_id}"').replace(
            f"[{old_id}]", f"[{new_id}]"
        )
    return out_evs, remapped_charts, remapped_hyps, updated_text, remap


def aggregate_workers_node(
    state: StudioGraphState,
    runtime: Runtime[StudioRuntimeContext],
) -> Command[Literal["agent_reason", "dispatch_tools"]]:
    """
    Fan-in aggregator merging parallel LangGraph Send worker outputs cleanly in exact call_index order.
    Guarantees zero write conflicts, matched tool_call_ids, unified evidence registration,
    and dynamic execution_mode transitions.
    """
    ctx = runtime.context
    raw_results = list(state.get("worker_results") or [])
    ordered = sorted(raw_results, key=lambda r: int(r.get("call_index", 0)))

    batch_meta = dict(state.get("active_batch_meta") or {})
    batch_id = str(batch_meta.get("batch_id") or "")
    batch_t0 = float(batch_meta.get("started_perf") or time.perf_counter())
    turn_idx = int(batch_meta.get("turn_idx") or 0)
    wall_ms = max(0.0, (time.perf_counter() - batch_t0) * 1000.0)
    sum_worker_ms = sum(float(r.get("duration_ms") or 0.0) for r in ordered)

    budget = dict(state.get("budget") or {})
    skills_loaded = list(state.get("skills_loaded") or [])
    resources_read = list(state.get("resources_read") or [])
    profile_fetched = bool(state.get("profile_fetched", False))
    verified_numbers = set(state.get("verified_numbers") or [])
    tool_events = list(state.get("tool_events") or [])
    guard_events = list(state.get("guard_events") or [])
    tool_history = list(state.get("tool_history") or [])
    executed_ids = list(state.get("executed_tool_call_ids") or [])

    # RAG state
    active_subquestions = list(state.get("active_subquestions") or [])
    query_plan = state.get("query_plan")
    executed_queries = list(state.get("executed_queries") or [])
    prior_searches = dict(state.get("prior_searches") or {})
    search_rounds = int(state.get("search_rounds", 0))
    first_scope = state.get("first_scope")
    focused_parts = list(state.get("focused_parts") or [])
    retrieved_citations = dict(state.get("retrieved_citations") or {})
    supported_refs = set(state.get("supported_refs") or [])
    rewrite_refs = set(state.get("rewrite_refs") or [])
    subquestion_coverage = list(state.get("subquestion_coverage") or [])
    missing_info = list(state.get("missing_info") or [])
    retrieval_traces = list(state.get("retrieval_traces") or [])
    rag_stop_reason = state.get("rag_stop_reason")

    # Domain & Analytics state
    eligibility_assessments = list(state.get("eligibility_assessments") or [])
    diagnosis_reports = list(state.get("diagnosis_reports") or [])
    data_evidences = list(state.get("data_evidences") or [])
    analysis_plans = list(state.get("analysis_plans") or [])
    hypotheses = list(state.get("hypotheses") or [])
    data_gaps = list(state.get("data_gaps") or [])
    analysis_context = dict(state.get("analysis_context") or {})
    charts = list(state.get("charts") or [])
    analytics_counters = dict(state.get("analytics_counters") or {})
    analytics_results = dict(state.get("analytics_results") or {})

    # Multi-Agent state
    execution_plan = state.get("execution_plan")
    task_results = dict(state.get("task_results") or {})
    evidence_store = dict(state.get("evidence_store") or {})
    handoff_queue = list(state.get("handoff_queue") or [])
    replan_count = int(state.get("replan_count") or 0)
    agents_invoked = list(state.get("agents_invoked") or ["supervisor"])
    new_unified_evidences: list[dict[str, Any]] = []
    tool_messages: list[dict[str, Any]] = []

    for wr in ordered:
        tid = str(wr.get("tool_call_id") or "")
        tname = str(wr.get("tool_name") or "")
        kind = str(wr.get("kind") or "")
        is_err = bool(wr.get("is_error", False))
        content = str(wr.get("content") or "")
        op = wr.get("op")

        if tid and tid not in executed_ids:
            executed_ids.append(tid)
        if wr.get("counts_against_budget"):
            budget["tool_calls_used"] = int(budget.get("tool_calls_used", 0)) + 1

        if kind == "blocked" and wr.get("guard_block"):
            guard_events.append(dict(wr["guard_block"]))
            tool_events.append({"tool": tname, "is_error": True, "op": None})
        else:
            tool_events.append({"tool": tname, "is_error": is_err, "op": op})

        tool_history.append(
            {
                "turn": turn_idx,
                "batch_id": batch_id,
                "tool_call_id": tid,
                "tool_name": tname,
                "kind": kind,
                "agent_name": wr.get("agent_name") or "supervisor",
                "is_error": is_err,
                "duration_ms": wr.get("duration_ms", 0.0),
            }
        )

        # Merge per-kind structured outputs
        if kind == "inline":
            details = dict(wr.get("details") or {})
            if not is_err:
                if tname == "skill_load":
                    sname = str(details.get("skill_name") or "")
                    if sname and sname not in skills_loaded:
                        skills_loaded.append(sname)
                elif tname == "skill_read_resource":
                    tag = f"{details.get('skill_name', '')}/{details.get('resource_path', '')}".strip("/")
                    if tag and tag not in resources_read:
                        resources_read.append(tag)
                elif tname == "get_creator_profile":
                    profile_fetched = True
                    verified_numbers.update(wr.get("verified_numbers") or [])

        elif kind == "plan" and not is_err and wr.get("execution_plan"):
            execution_plan = dict(wr["execution_plan"])
            if wr.get("is_replan"):
                replan_count += 1

        elif kind == "comments" and not is_err:
            cid = f"C{len([k for k in evidence_store if k.startswith('C')]) + 1}"
            new_unified_evidences.append(
                UnifiedEvidence(
                    evidence_id=cid,
                    source_type="comment_analysis",
                    source_agent="supervisor",
                    source_tool="analyze_user_comments",
                    source_reference=f"comments:{ctx.creator_id}",
                    content=content[:600],
                    applicability={"creator_id": ctx.creator_id, "data_source": ctx.data_source},
                ).to_dict()
            )

        elif kind == "rag" and wr.get("sub_out"):
            sub_out = dict(wr["sub_out"])
            active_subquestions = list(sub_out.get("active_subquestions") or active_subquestions)
            query_plan = sub_out.get("current_plan") or query_plan
            executed_queries = list(sub_out.get("executed_queries") or executed_queries)
            prior_searches.update(dict(sub_out.get("prior_searches") or {}))
            search_rounds = max(search_rounds, int(sub_out.get("search_rounds", search_rounds)))
            first_scope = sub_out.get("first_scope") or first_scope
            for fp in sub_out.get("focused_parts") or []:
                if fp not in focused_parts:
                    focused_parts.append(fp)
            for ref_id, cit in (sub_out.get("retrieved_citations") or {}).items():
                retrieved_citations[ref_id] = cit
                new_unified_evidences.append(
                    UnifiedEvidence(
                        evidence_id=str(ref_id),
                        source_type="kb_citation",
                        source_agent="supervisor",
                        source_tool="search_platform_knowledge",
                        source_reference=f"{cit.get('doc_id')}#{cit.get('parent_id')}",
                        content=str(cit.get("parent_content") or cit.get("quote") or "")[:600],
                        time_range={
                            "effective_from": cit.get("effective_from", ""),
                            "effective_to": cit.get("effective_to", ""),
                        },
                        applicability={
                            "creator_id": ctx.creator_id,
                            "client_platform": cit.get("client_platform", "all"),
                            "user_role": cit.get("user_role", "all"),
                        },
                    ).to_dict()
                )
            supported_refs.update(sub_out.get("supported_refs") or [])
            rewrite_refs.update(sub_out.get("rewrite_refs") or [])
            subquestion_coverage = list(sub_out.get("subquestion_coverage") or subquestion_coverage)
            missing_info = list(sub_out.get("missing_info") or missing_info)
            retrieval_traces = list(sub_out.get("retrieval_traces") or retrieval_traces)
            rag_stop_reason = sub_out.get("stop_reason") or rag_stop_reason
            verified_numbers.update(sub_out.get("verified_numbers") or [])
            budget["search_rounds_used"] = search_rounds

        elif kind == "eligibility" and wr.get("sub_out") and not is_err:
            sub_out = dict(wr["sub_out"])
            if sub_out.get("assessment"):
                ass = dict(sub_out["assessment"])
                eligibility_assessments.append(ass)
                verified_numbers.update(sub_out.get("verified_numbers") or [])
                rid = f"R{len(eligibility_assessments)}"
                new_unified_evidences.append(
                    UnifiedEvidence(
                        evidence_id=rid,
                        source_type="rule_evaluation",
                        source_agent="supervisor",
                        source_tool="evaluate_eligibility",
                        source_reference=f"rule:{ass.get('rule_id')}",
                        content=str(ass.get("account_summary") or ass.get("markdown_table") or "")[:600],
                        time_range={
                            "start_date": ass.get("window_start_30d"),
                            "end_date": ass.get("window_end_30d"),
                        },
                        applicability={"creator_id": ctx.creator_id, "rule_id": ass.get("rule_id")},
                    ).to_dict()
                )

        elif kind == "analytics" and wr.get("sub_out"):
            sub_out = dict(wr["sub_out"])
            if not is_err:
                if sub_out.get("new_diagnosis_report"):
                    diagnosis_reports.append(dict(sub_out["new_diagnosis_report"]))
                new_evs, new_chs, new_hyps, content, _remap = _reconcile_data_evidences(
                    data_evidences,
                    list(sub_out.get("new_data_evidences") or []),
                    list(sub_out.get("new_charts") or []),
                    list(sub_out.get("hypotheses") or []),
                    content,
                )
                data_evidences.extend(new_evs)
                for ev in new_evs:
                    new_unified_evidences.append(
                        UnifiedEvidence(
                            evidence_id=str(ev.get("evidence_id") or ""),
                            source_type="video_retrieval"
                            if ev.get("operator") == "find_similar_videos"
                            else "data_query",
                            source_agent="supervisor",
                            source_tool=str(ev.get("operator") or tname),
                            source_reference=f"{ev.get('data_source')}:{ev.get('query_id')}",
                            content=json.dumps(ev.get("summary") or {}, ensure_ascii=False)[:600],
                            time_range=dict(ev.get("time_range") or {}),
                            applicability={
                                "creator_id": ctx.creator_id,
                                "data_source": ev.get("data_source"),
                                "sample_size": ev.get("sample_size"),
                            },
                        ).to_dict()
                    )
                analysis_plans.extend(list(sub_out.get("plan_history") or []))
                for h in new_hyps:
                    hid = str(h.get("id") or "")
                    hypotheses = [x for x in hypotheses if str(x.get("id") or "") != hid]
                    hypotheses.append(h)
                data_gaps = list(
                    dict.fromkeys([*data_gaps, *list(sub_out.get("data_gaps") or [])])
                )
                if sub_out.get("updated_analysis_context"):
                    analysis_context = dict(sub_out["updated_analysis_context"])
                for ch in new_chs:
                    cid = str(ch.get("chart_id") or "")
                    if cid and any(str(x.get("chart_id") or "") == cid for x in charts):
                        continue
                    charts.append(ch)
                inc_key = sub_out.get("counter_increment")
                if inc_key:
                    analytics_counters[str(inc_key)] = int(analytics_counters.get(str(inc_key), 0)) + 1
                analytics_results[tname] = {
                    "details": dict(sub_out.get("tool_details") or {}),
                    "drilldown_hints": list(sub_out.get("drilldown_hints") or []),
                }
                verified_numbers.update(sub_out.get("verified_numbers") or [])

        elif kind == "agent_delegation" and wr.get("agent_result"):
            ar = dict(wr["agent_result"])
            ag_name = str(ar.get("agent_name") or wr.get("agent_name") or "")
            ag_tid = str(ar.get("task_id") or wr.get("task_id") or "")
            if ag_name and ag_name not in agents_invoked:
                agents_invoked.append(ag_name)
            task_results[ag_tid] = ar
            art = dict(ar.get("artifacts") or {})

            # Merge Knowledge Agent artifacts
            if ag_name == "knowledge_agent":
                for ref_id, cit in (art.get("retrieved_citations") or {}).items():
                    retrieved_citations[ref_id] = cit
                supported_refs.update(art.get("supported_refs") or [])
                rewrite_refs.update(art.get("rewrite_refs") or [])
                if art.get("subquestion_coverage"):
                    subquestion_coverage = list(art["subquestion_coverage"])
                if art.get("missing_info"):
                    missing_info = list(art["missing_info"])
                retrieval_traces.extend(list(art.get("retrieval_traces") or []))
                executed_queries.extend(list(art.get("executed_queries") or []))
                prior_searches.update(dict(art.get("prior_searches") or {}))
                for fp in art.get("focused_parts") or []:
                    if fp not in focused_parts:
                        focused_parts.append(fp)
                search_rounds = max(search_rounds, int(art.get("search_rounds") or 0))
                budget["search_rounds_used"] = search_rounds
                rag_stop_reason = art.get("stop_reason") or rag_stop_reason
                verified_numbers.update(art.get("verified_numbers") or [])

            # Merge Data Agent artifacts
            if ag_name == "data_agent":
                new_evs, new_chs, new_hyps, content, _remap = _reconcile_data_evidences(
                    data_evidences,
                    list(art.get("data_evidences") or []),
                    list(art.get("charts") or []),
                    list(art.get("hypotheses") or []),
                    content,
                )
                data_evidences.extend(new_evs)
                analysis_plans.extend(list(art.get("analysis_plans") or []))
                for h in new_hyps:
                    hid = str(h.get("id") or "")
                    hypotheses = [x for x in hypotheses if str(x.get("id") or "") != hid]
                    hypotheses.append(h)
                data_gaps = list(dict.fromkeys([*data_gaps, *list(art.get("data_gaps") or [])]))
                if art.get("updated_analysis_context"):
                    analysis_context = dict(art["updated_analysis_context"])
                for ch in new_chs:
                    cid = str(ch.get("chart_id") or "")
                    if cid and any(str(x.get("chart_id") or "") == cid for x in charts):
                        continue
                    charts.append(ch)
                if new_evs:
                    analytics_counters["data_query_called"] = (
                        int(analytics_counters.get("data_query_called", 0)) + 1
                    )
                verified_numbers.update(art.get("verified_numbers") or [])

            # Merge unified evidences and handoff requests from ANY registered specialist agent
            for uev in art.get("unified_evidences") or []:
                new_unified_evidences.append(dict(uev))
            for ho in ar.get("followup_requests") or []:
                handoff_queue.append(dict(ho))
                ctx.tracer.handoff_count += 1

            # Sync TaskPlan node status if a matching task exists
            if execution_plan and execution_plan.get("tasks"):
                updated_tasks = []
                for pt in execution_plan["tasks"]:
                    pt_copy = dict(pt)
                    if pt_copy.get("task_id") == ag_tid or (
                        pt_copy.get("assigned_agent") == ag_name
                        and pt_copy.get("status") in {"pending", "running"}
                    ):
                        pt_copy["status"] = ar.get("status", "completed")
                        pt_copy["result_summary"] = str(ar.get("summary") or "")[:200]
                        pt_copy["evidence_ids"] = list(ar.get("evidence_ids") or [])
                    updated_tasks.append(pt_copy)
                execution_plan = {**execution_plan, "tasks": updated_tasks}
                emit_stream_event(runtime.stream_writer, "plan_update", execution_plan)

        tool_messages.append(
            ChatMessage(
                role="tool",
                content=content,
                tool_call_id=tid,
                tool_name=tname,
                is_error=is_err,
            ).to_dict()
        )

    evidence_store = merge_evidence_store(evidence_store, new_unified_evidences)
    # Validate shared evidence store consistency (non-blocking audit recorded on guard_events if mismatch)
    ev_issues = validate_evidence_store(evidence_store, active_creator_id=ctx.creator_id)
    for iss in ev_issues:
        guard_events.append(
            {
                "tool": "evidence_store",
                "rule": "evidence_integrity",
                "reason": f"{iss['evidence_id']}: {iss['issue']}",
            }
        )

    budget["llm_calls"] = ctx.tracer.model_calls

    if len(ordered) > 1:
        ctx.tracer.record_parallel_batch(
            batch_id=batch_id or f"batch_{turn_idx}",
            turn=turn_idx,
            items=[
                {
                    "tool": str(r.get("tool_name") or ""),
                    "agent": str(r.get("agent_name") or "supervisor"),
                    "duration_ms": float(r.get("duration_ms") or 0.0),
                    "is_error": bool(r.get("is_error", False)),
                }
                for r in ordered
            ],
            wall_ms=wall_ms,
            sum_worker_ms=sum_worker_ms,
        )

    prev_mode = str(state.get("execution_mode") or "direct_answer")
    new_mode = compute_execution_mode(
        tool_calls_used=int(budget.get("tool_calls_used", 0)),
        specialist_agents_invoked=agents_invoked,
        task_results=task_results,
        execution_plan=execution_plan,
        handoff_queue=handoff_queue,
        replan_count=replan_count,
    )
    ctx.tracer.execution_mode = new_mode
    if new_mode != prev_mode:
        emit_stream_event(
            runtime.stream_writer,
            "execution_mode",
            {"mode": new_mode, "previous_mode": prev_mode, "agents_invoked": agents_invoked},
        )

    remaining_pending = list(state.get("pending_tool_calls") or [])
    next_node: Literal["agent_reason", "dispatch_tools"] = (
        "dispatch_tools" if remaining_pending else "agent_reason"
    )

    return Command(
        update={
            "pending_tool_calls": remaining_pending,
            "current_tool_call": None,
            "active_batch_meta": None,
            "worker_results": Overwrite([]),
            "executed_tool_call_ids": executed_ids,
            "budget": budget,
            "usage": ctx.tracer.usage.to_dict(),
            "skills_loaded": skills_loaded,
            "resources_read": resources_read,
            "profile_fetched": profile_fetched,
            "verified_numbers": sorted(verified_numbers),
            "tool_events": tool_events,
            "guard_events": guard_events,
            "tool_history": tool_history,
            "active_subquestions": active_subquestions,
            "query_plan": query_plan,
            "executed_queries": executed_queries,
            "prior_searches": prior_searches,
            "search_rounds": search_rounds,
            "first_scope": first_scope,
            "focused_parts": focused_parts,
            "retrieved_citations": retrieved_citations,
            "supported_refs": sorted(supported_refs),
            "rewrite_refs": sorted(rewrite_refs),
            "subquestion_coverage": subquestion_coverage,
            "missing_info": missing_info,
            "retrieval_traces": retrieval_traces,
            "rag_stop_reason": rag_stop_reason,
            "eligibility_assessments": eligibility_assessments,
            "diagnosis_reports": diagnosis_reports,
            "data_evidences": data_evidences,
            "analysis_plans": analysis_plans,
            "hypotheses": hypotheses,
            "data_gaps": data_gaps,
            "analysis_context": analysis_context,
            "charts": charts,
            "analytics_counters": analytics_counters,
            "analytics_results": analytics_results,
            "execution_mode": new_mode,
            "execution_plan": execution_plan,
            "task_results": task_results,
            "evidence_store": evidence_store,
            "handoff_queue": handoff_queue,
            "replan_count": replan_count,
            "agents_invoked": agents_invoked,
            "messages": tool_messages,
        },
        goto=next_node,
    )
