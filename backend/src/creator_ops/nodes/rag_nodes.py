"""LangGraph nodes for the compiled Agentic RAG Knowledge Retrieval Subgraph."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import replace
from typing import Any, Literal

from langgraph.runtime import Runtime

from creator_ops.models import ChatMessage, LLMRequest
from creator_ops.observability import emit_stream_event
from creator_ops.platform_kb.types import PlatformChunkFilter, PlatformCitation
from creator_ops.retrieval import (
    REWRITE_ADVICE,
    check_redundant_search,
    compute_subquestion_coverage,
    detect_partial_gaps,
    detect_single_evidence_gap,
    extract_terms,
    format_gap_advice,
    is_recheck_ready,
    is_rewrite_only,
    lock_search_scope,
    make_plan,
    plan_search_step,
    split_subquestions,
    suggest_collaborator_rewrite,
    time_condition,
    verify_rewrite_support,
)
from creator_ops.retrieval.planning import focus_plan, needs_focus
from creator_ops.state import (
    RagSubgraphState,
    StudioRuntimeContext,
    deserialize_citation,
    deserialize_filter,
    extract_integers,
    serialize_citation,
    serialize_filter,
)

_VALID_CATEGORIES: frozenset[str] = frozenset(
    {
        "studio_guide",
        "upload_manage",
        "follower_comment",
        "account_auth",
        "monetization",
        "community_rules",
    }
)


def _deserialize_citations(raw: dict[str, dict[str, Any]] | None) -> dict[str, PlatformCitation]:
    return {k: deserialize_citation(v) for k, v in (raw or {}).items()}


def _plan_to_dict(
    query: str,
    extras: tuple[str, ...],
    scope: PlatformChunkFilter,
    method: str,
    key: str,
    target_part: str | None = None,
) -> dict[str, Any]:
    return {
        "query": query,
        "extras": list(extras),
        "scope": serialize_filter(scope),
        "method": method,
        "key": key,
        "target_part": target_part,
    }


def lock_scope_and_plan_node(
    state: RagSubgraphState,
    runtime: Runtime[StudioRuntimeContext],
) -> dict[str, Any]:
    """Node 1: Lock trusted scope, preserve original question, split subquestions, check budget & reuse."""
    t0 = time.perf_counter()
    start_ms = time.time_ns() // 1_000_000
    ctx = runtime.context
    question = str(state.get("question") or "").strip()
    req_query = str(state.get("requested_query") or "").strip() or question
    req_extras = [str(q).strip() for q in (state.get("requested_extras") or []) if str(q).strip()][
        :2
    ]
    req_filt_raw = state.get("requested_filter") or {}
    raw_cat = str(req_filt_raw.get("category") or "").strip() or None
    category = raw_cat if raw_cat in _VALID_CATEGORIES else None

    kb_trusted_date = (
        ctx.repo.get_anchor_date()
        if ctx.is_historical_dataset
        else ctx.as_of_date
    )
    requested_filter = PlatformChunkFilter(
        category=category,
        status="current",
        client_platform=str(req_filt_raw.get("client_platform") or "").strip()
        or ctx.client_platform,
        client_version=str(req_filt_raw.get("client_version") or "").strip() or ctx.client_version,
        user_role=str(req_filt_raw.get("user_role") or "").strip() or ctx.user_role,
        effective_on=str(req_filt_raw.get("effective_on") or "").strip() or kb_trusted_date,
        include_superseded_for_history=bool(
            req_filt_raw.get("include_superseded_for_history", False)
        ),
    )
    locked = lock_search_scope(
        question,
        requested_filter,
        trusted_platform=ctx.client_platform,
        trusted_version=ctx.client_version,
        trusted_role=ctx.user_role,
        trusted_date=kb_trusted_date,
    )

    search_rounds = int(state.get("search_rounds", 0))
    max_rounds = int(state.get("max_search_rounds", ctx.max_search_rounds))
    parts = split_subquestions(question)
    citations_map = _deserialize_citations(state.get("retrieved_citations"))
    supported_refs = set(state.get("supported_refs") or [])
    rewrite_refs = set(state.get("rewrite_refs") or [])
    focused_parts = set(state.get("focused_parts") or [])
    prior_searches = dict(state.get("prior_searches") or {})
    first_scope = deserialize_filter(state.get("first_scope"))
    traces = list(state.get("retrieval_traces") or [])
    cov = compute_subquestion_coverage(
        question,
        citations_map,
        supported_refs=supported_refs,
        rewrite_refs=rewrite_refs,
    )

    if search_rounds >= max_rounds:
        ctx.tracer.record(
            kind="node_exec",
            name="rag.lock_scope_and_plan",
            start_ms=start_ms,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )
        return {
            "active_subquestions": parts,
            "subquestion_coverage": cov,
            "action": "synthesize",
            "stop_reason": "budget_exhausted",
        }

    plan = plan_search_step(
        original_question=question,
        requested_query=req_query,
        requested_extras=req_extras,
        locked_scope=locked,
        search_rounds=search_rounds,
        max_search_rounds=max_rounds,
        first_scope=first_scope,
        supported_refs=supported_refs,
        has_any_citations=bool(citations_map),
        coverage_matrix=cov,
        focused_parts=focused_parts,
        rewrite_attempted=bool(state.get("rewrite_attempted", False)),
    )

    # An identical follow-up with an open field gap gets one focused lookup instead of cached miss.
    prev_gap = detect_single_evidence_gap(
        question=question,
        retrieved_citations=citations_map,
        supported_refs=supported_refs,
        has_retrieval_traces=bool(traces),
        has_domain_outputs=bool(state.get("eligibility_present") or state.get("analytics_present")),
    )
    if (
        prev_gap is not None
        and not is_recheck_ready(len(traces), max_rounds)
        and plan.key in prior_searches
    ):
        plan = focus_plan(parts[0] if parts else question, prev_gap.field, [], plan.scope)

    last_new = traces[-1].get("new_parents") if traces else None
    redundant = check_redundant_search(
        plan,
        prior_searches=prior_searches,
        search_rounds=search_rounds,
        last_new_parents=int(last_new) if isinstance(last_new, int) else None,
        coverage_matrix=cov,
        supported_refs=supported_refs,
    )
    if redundant is not None:
        op, prev_ids = redundant
        emit_stream_event(
            runtime.stream_writer,
            "rag_stage",
            {"stage": "plan", "action": op, "round": search_rounds, "reused_refs": prev_ids},
        )
        ctx.tracer.record(
            kind="node_exec",
            name="rag.lock_scope_and_plan",
            start_ms=start_ms,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )
        return {
            "active_subquestions": parts,
            "subquestion_coverage": cov,
            "action": "synthesize",
            "stop_reason": op,
            "reuse_op": op,
            "reuse_refs": prev_ids,
        }

    emit_stream_event(
        runtime.stream_writer,
        "rag_stage",
        {
            "stage": "plan",
            "method": plan.method,
            "query": plan.query,
            "extras": list(plan.extras),
            "round": search_rounds + 1,
        },
    )
    ctx.tracer.record(
        kind="node_exec",
        name="rag.lock_scope_and_plan",
        start_ms=start_ms,
        duration_ms=(time.perf_counter() - t0) * 1000.0,
    )
    return {
        "active_subquestions": parts,
        "subquestion_coverage": cov,
        "current_plan": _plan_to_dict(
            plan.query, plan.extras, plan.scope, plan.method, plan.key, plan.target_part
        ),
        "action": "retrieve",
        "reuse_op": None,
        "reuse_refs": [],
    }


async def hybrid_retrieve_node(
    state: RagSubgraphState,
    runtime: Runtime[StudioRuntimeContext],
) -> dict[str, Any]:
    """Node 2: Execute PlatformRAGPipeline (Milvus+BM25+RRF+Qwen3 adaptive rerank+cache)."""
    t0 = time.perf_counter()
    start_ms = time.time_ns() // 1_000_000
    ctx = runtime.context
    if ctx.cancel_event is not None and ctx.cancel_event.is_set():
        raise asyncio.CancelledError("RAG retrieval cancelled.")

    plan_dict = state.get("current_plan") or {}
    query = str(plan_dict.get("query") or state.get("question") or "").strip()
    extras = [str(x) for x in (plan_dict.get("extras") or []) if str(x).strip()]
    method = str(plan_dict.get("method") or "fusion")
    plan_key = str(plan_dict.get("key") or "")
    scope = deserialize_filter(plan_dict.get("scope")) or PlatformChunkFilter(
        status="current",
        client_platform=ctx.client_platform,
        client_version=ctx.client_version,
        user_role=ctx.user_role,
        effective_on=ctx.as_of_date,
    )

    citations_raw = dict(state.get("retrieved_citations") or {})
    old_parents = {(str(c["doc_id"]), str(c["parent_id"])) for c in citations_raw.values()}
    search_rounds = int(state.get("search_rounds", 0)) + 1

    # Delegate focused follow-up to LangGraph nodes (allow_retry=False) for unified budget control!
    result = await asyncio.to_thread(
        ctx.pipeline.retrieve,
        query,
        extra_queries=extras,
        chunk_filter=scope,
        creator_id=ctx.creator_id,
        allow_retry=False,
    )

    verified_nums = set(state.get("verified_numbers") or [])
    round_refs: list[str] = []
    bound: list[tuple[str, PlatformCitation]] = []
    for idx, cit in enumerate(result.citations, start=1):
        ref_id = f"P{search_rounds}-C{idx}"
        citations_raw[ref_id] = serialize_citation(cit)
        round_refs.append(ref_id)
        bound.append((ref_id, cit))

    new_parents = len({(c.doc_id, c.parent_id) for _, c in bound} - old_parents)

    supported_refs = set(state.get("supported_refs") or [])
    rewrite_refs = set(state.get("rewrite_refs") or [])
    question = str(state.get("question") or "").strip()
    # Evaluate each hit independently. A single strong hit cannot vouch for its
    # neighbours. A multi-part search can still supply evidence for one part.
    parts = split_subquestions(question)
    threshold = ctx.pipeline.default_config.sufficient_score_threshold
    confident = {
        cid
        for cid, cit in bound
        if (cit.rerank_score is not None and cit.rerank_score >= threshold)
        or (
            cit.rerank_score is None
            and not result.trace.rerank_enabled
            and result.has_sufficient_evidence
        )
    }
    if method == "rewrite":
        if result.has_sufficient_evidence:
            verified = {
                cid
                for cid, cit in bound
                if cid in confident and verify_rewrite_support(question, cit)
            }
            rewrite_refs.update(verified)
            supported_refs.update(verified)
    elif result.has_sufficient_evidence or len(parts) > 1:
        coverage = compute_subquestion_coverage(question, dict(bound), supported_refs=confident)
        for item in coverage:
            supported_refs.update(item["supported_refs"])

    round_supported = supported_refs.intersection(round_refs)
    for cid, cit in bound:
        if cid in round_supported:
            verified_nums.update(extract_integers(cit.quote))
            verified_nums.update(extract_integers(cit.parent_content))
    round_coverage = compute_subquestion_coverage(
        question, dict(bound), supported_refs=round_supported, rewrite_refs=rewrite_refs
    )
    round_sufficient = bool(round_coverage) and all(
        not needs_focus(p, round_supported) for p in round_coverage
    )
    focused_parts = list(state.get("focused_parts") or [])
    target = plan_dict.get("target_part")
    if method == "focus" and target and target not in focused_parts:
        focused_parts.append(target)
    elif method == "rewrite":
        for p in split_subquestions(question):
            if p not in focused_parts:
                focused_parts.append(p)

    prior_searches = dict(state.get("prior_searches") or {})
    if plan_key:
        prior_searches[plan_key] = round_refs

    first_scope = state.get("first_scope")
    if search_rounds == 1:
        first_scope = serialize_filter(scope)

    executed_queries = list(state.get("executed_queries") or [])
    executed_queries.append(
        {
            "round": search_rounds,
            "method": method,
            "query": query,
            "extras": extras,
            "returned": len(bound),
            "new_parents": new_parents,
        }
    )

    traces = list(state.get("retrieval_traces") or [])
    trace_entry: dict[str, Any] = {
        "round": search_rounds,
        "strategy": method,
        "target_part": target,
        "supported_refs": sorted(round_supported),
        "new_parents": new_parents,
        "query": query,
        "extra_queries": extras,
        "filter_expr": result.trace.filter_expr,
        "pipeline_sufficient": result.has_sufficient_evidence,
        "has_sufficient_evidence": round_sufficient,
        "top_score": round(result.top_score, 4),
        "trace": result.trace.to_dict(),
        "evidence": result.evidence,
        "cache": result.cache_metadata,
    }
    if method == "rewrite":
        trace_entry["rewrite_refs"] = sorted(rewrite_refs)
    traces.append(trace_entry)

    dur_ms = (time.perf_counter() - t0) * 1000.0
    ctx.tracer.record(
        kind="rag_round",
        name="rag.hybrid_retrieve",
        status="ok",
        start_ms=start_ms,
        duration_ms=dur_ms,
        attributes={"round": search_rounds, "strategy": method},
    )
    emit_stream_event(
        runtime.stream_writer,
        "rag_stage",
        {
            "stage": "retrieve",
            "round": search_rounds,
            "strategy": method,
            "query": query,
            "returned": len(bound),
            "new_parents": new_parents,
            "sufficient": round_sufficient,
            "top_score": round(result.top_score, 4),
        },
    )

    return {
        "search_rounds": search_rounds,
        "first_scope": first_scope,
        "focused_parts": focused_parts,
        "prior_searches": prior_searches,
        "executed_queries": executed_queries,
        "retrieved_citations": citations_raw,
        "supported_refs": sorted(supported_refs),
        "rewrite_refs": sorted(rewrite_refs),
        "retrieval_traces": traces,
        "verified_numbers": sorted(verified_nums),
        "last_round_refs": round_refs,
        "last_round_new_parents": new_parents,
        "last_round_sufficient": round_sufficient,
        "last_round_top_score": round(result.top_score, 4),
        "last_filter_expr": result.trace.filter_expr,
        "last_evidence_meta": dict(result.evidence),
        "subgraph_steps": int(state.get("subgraph_steps", 0)) + 1,
        "rewrite_attempted": bool(state.get("rewrite_attempted", False)) or (method == "rewrite"),
    }


async def _optional_llm_evidence_judge(
    question: str,
    citations: dict[str, PlatformCitation],
    ctx: StudioRuntimeContext,
) -> tuple[bool, str | None]:
    """Selective semantic sufficiency judge called ONLY when explicitly enabled and ambiguous."""
    snippets = "\n".join(
        f"[{cid}] {c.doc_title}: {c.parent_content[:360]}" for cid, c in list(citations.items())[:4]
    )
    req = LLMRequest(
        model=ctx.llm.model,
        system_prompt='你是检索证据评判助手。仅输出 JSON: {"sufficient": true/false, "missing_query": "可选补检短查询或空字符串"}。',
        messages=(
            ChatMessage(
                role="user",
                content=f"原问题：{question}\n\n已检索证据：\n{snippets}\n\n判断证据是否足以回答原问题。",
            ),
        ),
        tools=(),
        max_output_tokens=160,
        temperature=0.0,
    )
    try:
        resp = await ctx.tracer.complete(
            ctx.llm, req, node="rag.evidence_judge", cancel_event=ctx.cancel_event
        )
        raw = resp.content.strip()
        start = raw.find("{")
        end = raw.rfind("}")
        if start >= 0 and end > start:
            parsed = json.loads(raw[start : end + 1])
            return bool(parsed.get("sufficient", False)), str(
                parsed.get("missing_query") or ""
            ).strip() or None
    except Exception:
        return False, None
    return False, None


async def assess_evidence_node(
    state: RagSubgraphState,
    runtime: Runtime[StudioRuntimeContext],
) -> dict[str, Any]:
    """Node 3: Deterministic evidence sufficiency evaluator deciding continue / rewrite / stop."""
    t0 = time.perf_counter()
    start_ms = time.time_ns() // 1_000_000
    ctx = runtime.context
    question = str(state.get("question") or "").strip()
    parts = split_subquestions(question)
    citations_map = _deserialize_citations(state.get("retrieved_citations"))
    supported_refs = set(state.get("supported_refs") or [])
    rewrite_refs = set(state.get("rewrite_refs") or [])
    focused_parts = set(state.get("focused_parts") or [])
    search_rounds = int(state.get("search_rounds", 0))
    max_rounds = int(state.get("max_search_rounds", ctx.max_search_rounds))
    traces = list(state.get("retrieval_traces") or [])
    last_new = int(state.get("last_round_new_parents", 0))
    first_scope = deserialize_filter(state.get("first_scope"))

    cov = compute_subquestion_coverage(
        question,
        citations_map,
        supported_refs=supported_refs,
        rewrite_refs=rewrite_refs,
    )
    single_gap = detect_single_evidence_gap(
        question=question,
        retrieved_citations=citations_map,
        supported_refs=supported_refs,
        has_retrieval_traces=bool(traces),
        has_domain_outputs=bool(state.get("eligibility_present") or state.get("analytics_present")),
    )
    p_gaps = detect_partial_gaps(
        question,
        [c for k, c in citations_map.items() if k in supported_refs],
        has_retrieval_traces=bool(traces),
    )

    missing_info: list[dict[str, Any]] = []
    if single_gap is not None:
        missing_info.append(single_gap.to_dict())
    for pg in p_gaps:
        missing_info.append(pg.to_dict())
    for item in cov:
        if needs_focus(item, supported_refs) and not item.get("missing_field"):
            missing_info.append({"reason": "uncovered_subquestion", "field": str(item["part"])})

    if traces:
        updated_last = dict(traces[-1])
        updated_last["coverage"] = cov
        if single_gap is not None:
            updated_last["evidence_gap"] = single_gap.to_dict()
        traces[-1] = updated_last

    action = "synthesize"
    stop_reason = "sufficient"

    if search_rounds >= max_rounds:
        stop_reason = "budget_exhausted"
    elif not ctx.auto_rag_followup:
        stop_reason = "single_step_complete"
    elif int(state.get("subgraph_steps", 0)) >= max_rounds:
        stop_reason = "subgraph_step_cap"
    elif is_rewrite_only(supported_refs, rewrite_refs):
        stop_reason = "rewrite_verified"
    elif len(parts) > 1:
        uncovered = [
            str(item["part"])
            for item in cov
            if needs_focus(item, supported_refs) and str(item["part"]) not in focused_parts
        ]
        if uncovered and search_rounds < max_rounds:
            action = "plan_followup"
            stop_reason = "missing_subquestion"
        elif last_new == 0 and search_rounds >= 2:
            stop_reason = "no_gain_stop"
        elif missing_info:
            stop_reason = "partial_evidence"
        else:
            stop_reason = "sufficient"
    else:
        # Single-part question
        plan_dict = state.get("current_plan") or {}
        cur_scope = deserialize_filter(plan_dict.get("scope"))
        broad_scope = replace(cur_scope, category=None, categories=()) if cur_scope else None
        req_query = str(state.get("requested_query") or "").strip()
        req_extras = [
            str(x).strip() for x in (state.get("requested_extras") or []) if str(x).strip()
        ]
        has_rewrite_variant = bool(
            (not citations_map and suggest_collaborator_rewrite(question))
            or any(extract_terms(v) - extract_terms(question) for v in (req_query, *req_extras))
            or ctx.enable_llm_query_planner
        )

        if single_gap is None and supported_refs:
            stop_reason = "sufficient"
        elif (
            not supported_refs
            and not bool(state.get("rewrite_attempted", False))
            and search_rounds == 1
            and first_scope == broad_scope
            and has_rewrite_variant
        ):
            action = "plan_rewrite"
            stop_reason = "colloquial_rewrite"
        elif (
            ctx.enable_llm_evidence_judge
            and citations_map
            and not supported_refs
            and search_rounds < max_rounds
            and last_new > 0
        ):
            llm_ok, missing_q = await _optional_llm_evidence_judge(question, citations_map, ctx)
            if not llm_ok and missing_q:
                missing_info.append({"reason": "llm_judge_gap", "field": missing_q})
                action = "plan_followup"
                stop_reason = "llm_judge_followup"
            elif single_gap is not None and not is_recheck_ready(search_rounds, max_rounds):
                action = "plan_followup"
                stop_reason = "missing_field_recheck"
            else:
                stop_reason = (
                    "evidence_insufficient"  # A judge may suggest a query, never promote weak hits.
                )
        elif single_gap is not None and not is_recheck_ready(search_rounds, max_rounds):
            action = "plan_followup"
            stop_reason = "missing_field_recheck"
        elif last_new == 0 and search_rounds >= 2:
            stop_reason = "no_gain_stop"
        else:
            stop_reason = "evidence_insufficient"

    ctx.tracer.record(
        kind="node_exec",
        name="rag.assess_evidence",
        start_ms=start_ms,
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        attributes={"round": search_rounds, "verdict": f"{action}:{stop_reason}"},
    )
    emit_stream_event(
        runtime.stream_writer,
        "rag_stage",
        {
            "stage": "assess",
            "round": search_rounds,
            "action": action,
            "stop_reason": stop_reason,
            "missing_count": len(missing_info),
        },
    )
    return {
        "subquestion_coverage": cov,
        "missing_info": missing_info,
        "retrieval_traces": traces,
        "action": action,
        "stop_reason": stop_reason,
    }


def plan_followup_node(
    state: RagSubgraphState,
    runtime: Runtime[StudioRuntimeContext],
) -> dict[str, Any]:
    """Node 4a: Target ONLY uncovered subquestions or missing operation fields within locked scope."""
    ctx = runtime.context
    question = str(state.get("question") or "").strip()
    cov = list(state.get("subquestion_coverage") or [])
    focused_parts = set(state.get("focused_parts") or [])
    prior_searches = dict(state.get("prior_searches") or {})
    plan_dict = state.get("current_plan") or {}
    base_scope = deserialize_filter(plan_dict.get("scope")) or PlatformChunkFilter(
        status="current",
        client_platform=ctx.client_platform,
        client_version=ctx.client_version,
        user_role=ctx.user_role,
        effective_on=ctx.as_of_date,
    )
    broad = replace(base_scope, category=None, categories=())
    req_query = str(state.get("requested_query") or "").strip()
    req_extras = [str(x) for x in (state.get("requested_extras") or []) if str(x).strip()]

    supported = set(state.get("supported_refs") or [])
    missing = list(state.get("missing_info") or [])
    judge_query = next((m["field"] for m in missing if m["reason"] == "llm_judge_gap"), None)
    target = next(
        (
            item
            for item in cov
            if needs_focus(item, supported) and item["part"] not in focused_parts
        ),
        None,
    )
    part = str(target["part"]) if target else question
    field = target.get("missing_field") if target else None
    if not field and len(cov) == 1 and missing:
        field = str(missing[0].get("field") or "")
    plan = focus_plan(part, field, [req_query, *req_extras], broad)
    if judge_query:
        plan = replace(make_plan(judge_query, [part], broad, "focus"), target_part=part)
    if plan.key in prior_searches:
        plan = replace(make_plan(f"{plan.query} 规则 说明", [], broad, "focus"), target_part=part)
    if plan.key in prior_searches:
        return {"action": "synthesize", "stop_reason": "reuse_search"}

    return {
        "current_plan": _plan_to_dict(
            plan.query, plan.extras, plan.scope, plan.method, plan.key, plan.target_part
        ),
        "action": "retrieve",
    }


async def plan_rewrite_node(
    state: RagSubgraphState,
    runtime: Runtime[StudioRuntimeContext],
) -> dict[str, Any]:
    """Node 4b: Bounded independent cross-encoder rewrite pass preserving object/constraints/units."""
    ctx = runtime.context
    question = str(state.get("question") or "").strip()
    citations_raw = state.get("retrieved_citations") or {}
    prior_searches = dict(state.get("prior_searches") or {})
    plan_dict = state.get("current_plan") or {}
    base_scope = deserialize_filter(plan_dict.get("scope")) or PlatformChunkFilter(
        status="current",
        client_platform=ctx.client_platform,
        client_version=ctx.client_version,
        user_role=ctx.user_role,
        effective_on=ctx.as_of_date,
    )
    broad = replace(base_scope, category=None, categories=())
    req_query = str(state.get("requested_query") or "").strip()
    req_extras = [str(x) for x in (state.get("requested_extras") or []) if str(x).strip()]

    alias = suggest_collaborator_rewrite(question) if not citations_raw else None
    variant: str | None = None
    if alias:
        variant = next(
            (
                v
                for v in (req_query, *req_extras)
                if "协作者" in v and extract_terms(v) - extract_terms(question)
            ),
            alias,
        )
    else:
        for cand in (req_query, *req_extras):
            if extract_terms(cand) - extract_terms(question):
                variant = cand
                break

    if not variant and ctx.enable_llm_query_planner:
        req = LLMRequest(
            model=ctx.llm.model,
            system_prompt="将用户的口语化创作者问题改写为一句简短精准的平台帮助文档检索词，必须保留原对象、数量单位、时间与限制条件。只输出改写后的查询文本。",
            messages=(ChatMessage(role="user", content=question),),
            tools=(),
            max_output_tokens=80,
            temperature=0.0,
        )
        try:
            resp = await ctx.tracer.complete(
                ctx.llm, req, node="rag.query_planner", cancel_event=ctx.cancel_event
            )
            cand = resp.content.strip().splitlines()[0].strip() if resp.content.strip() else ""
            if cand and (extract_terms(cand) - extract_terms(question)):
                variant = cand
        except Exception:
            variant = None

    if not variant:
        return {"action": "synthesize", "stop_reason": "no_rewrite_candidate"}

    plan = make_plan(variant, [question, req_query, *req_extras], broad, "rewrite")
    if plan.key in prior_searches:
        return {"action": "synthesize", "stop_reason": "reuse_search"}

    return {
        "current_plan": _plan_to_dict(
            plan.query, plan.extras, plan.scope, plan.method, plan.key, plan.target_part
        ),
        "action": "retrieve",
    }


def synthesize_evidence_node(
    state: RagSubgraphState,
    runtime: Runtime[StudioRuntimeContext],
) -> dict[str, Any]:
    """Node 5: Package deduplicated evidence, coverage matrix, and explicit constraints for the Agent."""
    ctx = runtime.context
    question = str(state.get("question") or "").strip()
    search_rounds = int(state.get("search_rounds", 0))
    max_rounds = int(state.get("max_search_rounds", ctx.max_search_rounds))
    citations_map = _deserialize_citations(state.get("retrieved_citations"))
    supported_refs = set(state.get("supported_refs") or [])
    rewrite_refs = set(state.get("rewrite_refs") or [])
    traces = list(state.get("retrieval_traces") or [])
    cov = list(state.get("subquestion_coverage") or [])
    stop_reason = str(state.get("stop_reason") or "evidence_insufficient")
    sufficient = bool(cov) and all(not needs_focus(row, supported_refs) for row in cov)
    reuse_op = state.get("reuse_op")
    reuse_refs = list(state.get("reuse_refs") or [])

    single_gap = detect_single_evidence_gap(
        question=question,
        retrieved_citations=citations_map,
        supported_refs=supported_refs,
        has_retrieval_traces=bool(traces),
        has_domain_outputs=bool(state.get("eligibility_present") or state.get("analytics_present")),
    )

    if reuse_op:
        text = (
            format_gap_advice(
                single_gap,
                question=question,
                retrieval_rounds=len(traces),
                max_search_rounds=max_rounds,
            )
            if single_gap is not None
            else f"已检索过原问题或相同条件，参考 {reuse_refs}。保留已有结果，停止重复查询，只回答有证据的内容。"
        )
        return {
            "tool_output_text": text,
            "tool_details": {
                "op": reuse_op,
                "citation_ids": reuse_refs,
                "stop_reason": stop_reason,
            },
        }

    # Build structured guidance header
    hints: list[str] = []
    if cov:
        summary = "；".join(
            f"子问{i} {'、'.join([*p['supported_refs'], *p['rewrite_refs']][:2]) or '尚缺证据'}({p.get('status', '')})"
            for i, p in enumerate(cov, 1)
        )
        hints.append(
            f"原问题候选覆盖（需核对原文）：{summary}。累计检索 {search_rounds}/{max_rounds} 轮，停止原因={stop_reason}。"
        )

    if is_rewrite_only(supported_refs, rewrite_refs):
        hints.append(REWRITE_ADVICE + "核验通过的编号为 " + "、".join(sorted(rewrite_refs)))

    condition = time_condition(question, citations_map.values())
    if condition is not None:
        hints.append(condition.explain())

    if single_gap is not None:
        hints.append(
            format_gap_advice(
                single_gap,
                question=question,
                retrieval_rounds=len(traces),
                max_search_rounds=max_rounds,
            )
        )
    elif p_gaps := detect_partial_gaps(
        question,
        [c for k, c in citations_map.items() if k in supported_refs],
        has_retrieval_traces=bool(traces),
    ):
        hints.append(
            "保留已有依据的子问。其余项目单独说明无法确认，不要推断禁止或套用其他数值："
            + "、".join(g.field for g in p_gaps)
        )
    elif search_rounds >= max_rounds or stop_reason == "no_gain_stop":
        hints.append("请停止重复检索，依据已有证据逐问提交，缺失项明确无法确认。")

    # Select deduplicated citations (preferring latest round hits + supported refs without duplicating parent_id)
    seen_parents: set[tuple[str, str]] = set()
    ordered_refs: list[tuple[str, PlatformCitation]] = []
    priority_ids: list[str] = list(
        dict.fromkeys([*(state.get("last_round_refs") or []), *citations_map.keys()])
    )
    for cid in sorted(priority_ids, key=lambda k: k not in supported_refs):
        cit = citations_map.get(cid)
        if cit is None or (cit.doc_id, cit.parent_id) in seen_parents:
            continue
        seen_parents.add((cit.doc_id, cit.parent_id))
        ordered_refs.append((cid, cit))

    hint_prefix = ("\n".join(hints) + "\n") if hints else ""
    if not ordered_refs:
        text = (
            f"{hint_prefix}Search Round {search_rounds} returned 0 authorized documents "
            f"(filter='{state.get('last_filter_expr') or ''}'). "
            "If this involves high-tier privileges not yet unlocked for this creator "
            f"(current role='{ctx.user_role}'), state that clearly instead of guessing."
        )
        return {
            "tool_output_text": text,
            "tool_details": {
                "op": "search_platform_knowledge",
                "round": search_rounds,
                "citation_ids": [],
                "has_sufficient_evidence": False,
                "stop_reason": stop_reason,
            },
        }

    lines = [
        f"{hint_prefix}Search Round {search_rounds} | filter={state.get('last_filter_expr') or ''} | "
        f"sufficient={sufficient} | top_score={float(state.get('last_round_top_score', 0.0)):.4f}",
        "",
    ]
    if not supported_refs:
        missing_meta = (state.get("last_evidence_meta") or {}).get("missing") or "可靠依据"
        lines.append(
            f"当前证据不足，缺少 {missing_meta}。仅可说明已有依据的部分，明确告知缺失项无法确认。"
        )
    for ref_id, cit in ordered_refs:
        rr_str = f"{cit.rerank_score:.4f}" if cit.rerank_score is not None else "n/a"
        ver_range = (
            f"{cit.min_client_version or '0'}~{cit.max_client_version or 'latest'}"
            if (cit.min_client_version or cit.max_client_version)
            else "all"
        )
        tag = (
            "改写假说支撑"
            if ref_id in rewrite_refs
            else ("直接支撑" if ref_id in supported_refs else "候选参考")
        )
        lines.append(
            f"[{ref_id}] ({tag}) {cit.doc_title} (doc_id={cit.doc_id}, source={cit.source_type}, "
            f"status={cit.status}, client={cit.client_platform} {ver_range}, "
            f"effective={cit.effective_from}~{cit.effective_to or '长期'}, rerank={rr_str})"
        )
        if cit.entry_path:
            lines.append(f"功能入口: {cit.entry_path} (deep_link={cit.deep_link})")
        if cit.rule_ref:
            lines.append(f"关联规则ID: {cit.rule_ref}")
        lines.append(f"原文:\n{cit.parent_content}")
        lines.append("---")

    return {
        "tool_output_text": "\n".join(lines),
        "tool_details": {
            "op": "search_platform_knowledge",
            "round": search_rounds,
            "citation_ids": [cid for cid, _ in ordered_refs],
            "has_sufficient_evidence": sufficient,
            "stop_reason": stop_reason,
        },
    }


def route_after_plan(
    state: RagSubgraphState,
) -> Literal["hybrid_retrieve", "synthesize_evidence"]:
    if state.get("action") == "retrieve":
        return "hybrid_retrieve"
    return "synthesize_evidence"


def route_after_assess(
    state: RagSubgraphState,
) -> Literal["plan_followup", "plan_rewrite", "synthesize_evidence"]:
    act = state.get("action")
    if act == "plan_followup":
        return "plan_followup"
    if act == "plan_rewrite":
        return "plan_rewrite"
    return "synthesize_evidence"


def route_after_replan(
    state: RagSubgraphState,
) -> Literal["hybrid_retrieve", "synthesize_evidence"]:
    if state.get("action") == "retrieve":
        return "hybrid_retrieve"
    return "synthesize_evidence"
