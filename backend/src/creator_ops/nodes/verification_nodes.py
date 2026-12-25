"""LangGraph nodes for the compiled Answer Fact-Checking, Cross-Agent Conflict & Reflection Subgraph."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from langgraph.runtime import Runtime

from creator_ops.agents.protocol import validate_evidence_store
from creator_ops.guards import (
    VerificationVerdict,
    VerificationViolation,
    check_citations_and_rewrite,
    check_evidence_and_tool_preconditions,
    check_grounding_numbers_and_claims,
)
from creator_ops.models import ChatMessage, LLMRequest
from creator_ops.observability import emit_stream_event
from creator_ops.retrieval import EvidenceGap
from creator_ops.state import (
    StudioRuntimeContext,
    VerificationSubgraphState,
    deserialize_citation,
)

_LIMITATION_ACK_RE = re.compile(
    r"无法(?:确认|获取|验证|总结|完成)|缺少|暂无|未查到|不存在|超时|失败|受限|局限|不足|未能"
)
_FAKE_PROJECTION_RE = re.compile(
    r"(?:预计|预期|必然|能够|将会|可以)(?:带来|提升|增长|增加|提高)\s*\d+(?:\.\d+)?\s*%"
)


def _citations_map(state: VerificationSubgraphState) -> dict[str, Any]:
    return {
        k: deserialize_citation(v)
        for k, v in (state.get("retrieved_citations") or {}).items()
    }


def check_citations_and_refs_node(
    state: VerificationSubgraphState,
    runtime: Runtime[StudioRuntimeContext],
) -> dict[str, Any]:
    """Node 1: Verify citation_ids exist, inline refs match, and rewrite framing holds."""
    t0 = time.perf_counter()
    start_ms = time.time_ns() // 1_000_000
    issues = check_citations_and_rewrite(
        question=str(state.get("question") or ""),
        submission=dict(state.get("submission") or {}),
        citations_map=_citations_map(state),
        supported_refs=set(state.get("supported_refs") or []),
        rewrite_refs=set(state.get("rewrite_refs") or []),
    )
    runtime.context.tracer.record(
        kind="node_exec",
        name="verify.check_citations",
        start_ms=start_ms,
        duration_ms=(time.perf_counter() - t0) * 1000.0,
    )
    return {"violations": issues}


def check_evidence_and_preconditions_node(
    state: VerificationSubgraphState,
    runtime: Runtime[StudioRuntimeContext],
) -> dict[str, Any]:
    """Node 2: Verify evidence sufficiency, partial gaps, abstention, and domain tool preconditions."""
    t0 = time.perf_counter()
    start_ms = time.time_ns() // 1_000_000
    existing = list(state.get("violations") or [])
    if existing:
        return {"violations": existing, "abstention_gap": None, "clarify_required": False}

    issues, abstention_gap, clarify_required = check_evidence_and_tool_preconditions(
        question=str(state.get("question") or ""),
        submission=dict(state.get("submission") or {}),
        citations_map=_citations_map(state),
        supported_refs=set(state.get("supported_refs") or []),
        rewrite_refs=set(state.get("rewrite_refs") or []),
        retrieval_traces=list(state.get("retrieval_traces") or []),
        search_rounds=int(state.get("search_rounds", 0)),
        max_search_rounds=int(state.get("max_search_rounds", runtime.context.max_search_rounds)),
        eligibility_assessments=list(state.get("eligibility_assessments") or []),
        diagnosis_reports=list(state.get("diagnosis_reports") or []),
        charts=list(state.get("charts") or []),
        analytics_counters=dict(state.get("analytics_counters") or {}),
        active_data_source=runtime.context.data_source,
    )
    runtime.context.tracer.record(
        kind="node_exec",
        name="verify.check_evidence_and_preconditions",
        start_ms=start_ms,
        duration_ms=(time.perf_counter() - t0) * 1000.0,
    )
    return {
        "violations": [*existing, *issues],
        "abstention_gap": abstention_gap,
        "clarify_required": clarify_required,
    }


def check_grounding_and_claims_node(
    state: VerificationSubgraphState,
    runtime: Runtime[StudioRuntimeContext],
) -> dict[str, Any]:
    """Node 3: Verify business numbers, strict time boundaries, hypothetical premises, and overclaims."""
    t0 = time.perf_counter()
    start_ms = time.time_ns() // 1_000_000
    existing = list(state.get("violations") or [])
    if existing or state.get("abstention_gap") or state.get("clarify_required"):
        return {"violations": existing}

    issues = check_grounding_numbers_and_claims(
        question=str(state.get("question") or ""),
        submission=dict(state.get("submission") or {}),
        citations_map=_citations_map(state),
        eligibility_assessments=list(state.get("eligibility_assessments") or []),
        verified_numbers=set(state.get("verified_numbers") or []),
        data_evidences=list(state.get("data_evidences") or []),
        hypotheses=list(state.get("hypotheses") or []),
        active_data_source=runtime.context.data_source,
        evidence_store=dict(state.get("evidence_store") or {}),
    )
    runtime.context.tracer.record(
        kind="node_exec",
        name="verify.check_grounding_and_claims",
        start_ms=start_ms,
        duration_ms=(time.perf_counter() - t0) * 1000.0,
    )
    return {"violations": [*existing, *issues]}


async def check_cross_agent_and_reflection_node(
    state: VerificationSubgraphState,
    runtime: Runtime[StudioRuntimeContext],
) -> dict[str, Any]:
    """
    Node 3.5: Cross-agent consistency, multi-requirement coverage, ungrounded growth projections,
    and selective on-demand LLM Reflection (only for complex specialist/multi-agent tasks).
    """
    t0 = time.perf_counter()
    start_ms = time.time_ns() // 1_000_000
    ctx = runtime.context
    existing = list(state.get("violations") or [])
    notes: list[str] = []
    if existing or state.get("abstention_gap") or state.get("clarify_required"):
        return {"violations": existing, "reflection_notes": notes}

    submission = dict(state.get("submission") or {})
    answer_md = str(submission.get("answer_markdown") or "").strip()
    intent = str(submission.get("intent") or "").strip()
    task_results = dict(state.get("task_results") or {})
    evidence_store = dict(state.get("evidence_store") or {})
    exec_mode = str(state.get("execution_mode") or "direct_answer")
    issues: list[dict[str, str]] = []

    # 1. Shared evidence store tenant validity check
    ev_issues = validate_evidence_store(evidence_store, active_creator_id=ctx.creator_id)
    if ev_issues:
        issues.append(
            {
                "rule": "evidence_tenant_mismatch",
                "reason": "检测到共享证据库存在租户或内容不一致项，禁止输出跨账号证据。",
            }
        )

    # 2. Strategy responses must not fabricate expected growth percentages without What-If evidence
    has_whatif = any(
        ev.get("operator") == "calculate_what_if"
        for ev in (state.get("data_evidences") or [])
    )
    if (
        intent == "content_strategy"
        and not has_whatif
        and _FAKE_PROJECTION_RE.search(answer_md)
        and "假设" not in answer_md
    ):
        issues.append(
            {
                "rule": "fabricated_growth_projection",
                "reason": "运营建议严禁虚构预计增长百分比或确定收益，请改为给出可执行实验步骤、验证指标与不确定性说明。",
            }
        )

    # 3. Multi-agent partial failure / limitation disclosure check
    failed_or_partial = [
        tr
        for tr in task_results.values()
        if tr.get("status") in {"failed", "timeout"}
    ]
    if failed_or_partial and not _LIMITATION_ACK_RE.search(answer_md):
        failed_agents = ", ".join(sorted({str(tr.get("agent_name") or "") for tr in failed_or_partial}))
        issues.append(
            {
                "rule": "undisclosed_subtask_failure",
                "reason": (
                    f"子任务（{failed_agents}）执行失败或超时，最终回复必须明确告知用户未完成部分与限制，不得隐瞒或臆测结论。"
                ),
            }
        )

    # 4. Selective on-demand LLM Reflection ONLY for complex delegated/multi-agent runs when enabled
    if (
        not issues
        and ctx.enable_llm_reflection
        and exec_mode in {"single_agent_delegation", "multi_agent_collaboration"}
        and (task_results or state.get("data_evidences"))
    ):
        ev_brief = [
            {
                "id": eid,
                "type": raw.get("source_type"),
                "agent": raw.get("source_agent"),
                "time_range": raw.get("time_range"),
                "content": str(raw.get("content") or "")[:240],
            }
            for eid, raw in list(evidence_store.items())[:8]
        ]
        agent_brief = [
            {
                "agent": tr.get("agent_name"),
                "status": tr.get("status"),
                "summary": str(tr.get("summary") or "")[:240],
                "limitations": tr.get("limitations") or [],
            }
            for tr in list(task_results.values())[:4]
        ]
        prompt = (
            "你是 CreatorOps 答案核验器（Reflection）。请审查待发布回答是否存在严重问题：\n"
            "1) 与下方结构化证据明显数值冲突；\n"
            "2) 跨智能体结论存在未说明的冲突；\n"
            "3) 将统计相关或历史样本过度断言为平台推荐因果；\n"
            "4) 遗漏了用户明确提出的核心子需求且未说明限制。\n"
            '仅输出严格 JSON: {"passed": true/false, "issue": "仅在有明确严重问题时填写简短修正意见，否则空字符串", "note": "简短备注"}。\n\n'
            f"用户问题：{state.get('question')}\n"
            f"子智能体结果：{json.dumps(agent_brief, ensure_ascii=False)}\n"
            f"共享证据：{json.dumps(ev_brief, ensure_ascii=False)}\n"
            f"待发布回答：\n{answer_md[:6000]}"
            + ("\n（注：后文因长度限制略去，请勿仅因截断字数判失败。）" if len(answer_md) > 6000 else "")
        )
        req = LLMRequest(
            model=ctx.llm.model,
            system_prompt="你是严谨的事实一致性审查助手，只输出紧凑 JSON。",
            messages=(ChatMessage(role="user", content=prompt),),
            tools=(),
            max_output_tokens=220,
            temperature=0.0,
        )
        try:
            resp = await ctx.tracer.complete(
                ctx.llm,
                req,
                node="verify.llm_reflection",
                agent_name="supervisor",
                cancel_event=ctx.cancel_event,
            )
            raw = resp.content.strip()
            s_i, e_i = raw.find("{"), raw.rfind("}")
            if s_i >= 0 and e_i > s_i:
                parsed = json.loads(raw[s_i : e_i + 1])
                note = str(parsed.get("note") or "").strip()
                if note:
                    notes.append(note)
                if parsed.get("passed") is False and str(parsed.get("issue") or "").strip():
                    issues.append(
                        {
                            "rule": "llm_reflection_issue",
                            "reason": str(parsed["issue"]).strip(),
                        }
                    )
        except Exception:
            # Fail-open for optional LLM reflection; deterministic guards remain strict.
            notes.append("reflection_skipped_on_error")

    ctx.tracer.record(
        kind="node_exec",
        name="verify.cross_agent_and_reflection",
        start_ms=start_ms,
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        attributes={"execution_mode": exec_mode},
    )
    return {"violations": [*existing, *issues], "reflection_notes": notes}


def decide_verification_verdict_node(
    state: VerificationSubgraphState,
    runtime: Runtime[StudioRuntimeContext],
) -> dict[str, Any]:
    """Node 4: Synthesize structured verdict controlling Main Graph finalize/revise/abstain flow."""
    submission = dict(state.get("submission") or {})
    intent = str(submission.get("intent") or "clarification").strip()
    violations_raw = list(state.get("violations") or [])
    abstention_gap = state.get("abstention_gap")
    clarify_required = bool(state.get("clarify_required", False))

    if violations_raw:
        first = violations_raw[0]
        v_objs = tuple(
            VerificationViolation(rule=v["rule"], reason=v["reason"]) for v in violations_raw
        )
        outcome = (
            "targeted_retrieve"
            if first["rule"] in {"verify_missing_field", "insufficient_evidence"}
            and runtime.context.auto_rag_followup
            and int(state.get("search_rounds", 0)) < int(state.get("max_search_rounds", 3))
            else "revise"
        )
        verdict = VerificationVerdict(
            passed=False,
            outcome=outcome,
            violations=v_objs,
            feedback=first["reason"],
        )
    elif abstention_gap is not None:
        gap = EvidenceGap(reason=abstention_gap["reason"], field=abstention_gap["field"])
        sanitized = {
            "intent": intent,
            "answer_markdown": gap.message(),
            "citation_ids": [],
            "rule_ids": [],
            "entry_paths": [],
            "follow_up_suggestions": [],
        }
        verdict = VerificationVerdict(
            passed=True,
            outcome="scoped_abstain",
            sanitized_submission=sanitized,
            abstention=abstention_gap,
        )
    elif clarify_required:
        sanitized = {
            "intent": "clarification",
            "answer_markdown": "请确认你指的是哪个功能或角色，可以补充所在页面或操作对象吗？",
            "citation_ids": [],
            "rule_ids": [],
            "entry_paths": [],
            "follow_up_suggestions": [],
        }
        verdict = VerificationVerdict(
            passed=True,
            outcome="clarify",
            sanitized_submission=sanitized,
        )
    else:
        cids = list(
            dict.fromkeys(
                str(c).strip() for c in (submission.get("citation_ids") or []) if str(c).strip()
            )
        )
        eids = list(
            dict.fromkeys(
                str(e).strip() for e in (submission.get("evidence_ids") or []) if str(e).strip()
            )
        )
        rule_ids = list(
            dict.fromkeys(
                str(r).strip() for r in (submission.get("rule_ids") or []) if str(r).strip()
            )
        )
        entry_paths = list(
            dict.fromkeys(
                str(e).strip() for e in (submission.get("entry_paths") or []) if str(e).strip()
            )
        )
        follow_ups = [
            str(s).strip()
            for s in (submission.get("follow_up_suggestions") or [])
            if str(s).strip()
        ][:3]
        verdict = VerificationVerdict(
            passed=True,
            outcome="approved",
            sanitized_submission={
                "intent": intent,
                "answer_markdown": str(submission.get("answer_markdown") or "").strip(),
                "citation_ids": cids,
                "evidence_ids": eids,
                "rule_ids": rule_ids,
                "entry_paths": entry_paths,
                "follow_up_suggestions": follow_ups,
            },
        )

    v_dict = verdict.to_dict()
    ref_notes = list(state.get("reflection_notes") or [])
    if ref_notes:
        v_dict["reflection_notes"] = ref_notes
    runtime.context.tracer.verification_status = verdict.outcome
    runtime.context.tracer.record(
        kind="verification",
        name="verification_subgraph",
        status="ok" if verdict.passed else "blocked",
        attributes={"verdict": verdict.outcome, "verification_status": verdict.outcome},
    )
    emit_stream_event(
        runtime.stream_writer,
        "verification",
        {
            "passed": verdict.passed,
            "outcome": verdict.outcome,
            "violations": v_dict["violations"],
            "abstention": verdict.abstention,
        },
    )
    return {"verdict": v_dict}
