"""LangGraph nodes for the upgraded dual-track Data Agent & Video Diagnosis Subgraph."""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
import time
from contextlib import nullcontext
from typing import Any, Literal

from langgraph.runtime import Runtime

from creator_ops.analytics import AnalyticsOperatorEngine
from creator_ops.analytics.evidence import DataEvidence
from creator_ops.data_sources import DataSourceRouter, ResolvedCreatorContext
from creator_ops.domain import (
    compute_audience_retention,
    compute_content_strategy_insights,
    compute_conversion_funnel,
    compute_follower_trends,
    compute_similar_videos_comparison,
    compute_traffic_sources,
    compute_video_metrics,
)
from creator_ops.metrics import SafeQueryBuilder, get_metric_registry
from creator_ops.models import ChatMessage, LLMRequest
from creator_ops.observability import emit_stream_event
from creator_ops.platform import TenantAccessError
from creator_ops.state import AnalyticsSubgraphState, StudioRuntimeContext, extract_integers


def _ensure_engine(ctx: StudioRuntimeContext) -> tuple[DataSourceRouter, SafeQueryBuilder, AnalyticsOperatorEngine]:
    router = ctx.data_router or DataSourceRouter(ctx.repo, None)
    qb = ctx.query_builder or SafeQueryBuilder(router)
    eng = ctx.analytics_engine or AnalyticsOperatorEngine(qb)
    return router, qb, eng


def _resolve_creator_ctx(ctx: StudioRuntimeContext, router: DataSourceRouter) -> ResolvedCreatorContext:
    try:
        # Parallel Send workers also share the connection during account lookup.
        with ctx.db_lock if ctx.db_lock is not None else nullcontext():
            return router.resolve_creator(ctx.creator_id, as_of_date=ctx.as_of_date)
    except KeyError:
        return ResolvedCreatorContext(
            creator_id=ctx.creator_id,
            display_name=ctx.creator_name,
            data_source=ctx.data_source,
            data_version=ctx.data_version,
            reference_date=ctx.as_of_date,
            is_historical_dataset=ctx.is_historical_dataset,
            author_id=ctx.author_id,
            client_platform=ctx.client_platform,
            client_version=ctx.client_version,
            user_role=ctx.user_role,
            primary_category="",
            video_count=0,
            date_min=ctx.data_date_min,
            date_max=ctx.data_date_max,
            sample_scope_note=ctx.sample_scope_note,
        )


def _find_cached_diagnosis(
    reports: list[dict[str, Any]], video_id: str, baseline_limit: int
) -> dict[str, Any] | None:
    for report in reports:
        if (
            report.get("video", {}).get("video_id") == video_id
            and report.get("baseline_limit") == baseline_limit
        ):
            return report
    return None


def _step_fingerprint(action: str, params: dict[str, Any]) -> str:
    raw = json.dumps({"action": action, "params": params}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _merge_analysis_context(
    prev_ctx: dict[str, Any],
    *,
    creator_ctx: ResolvedCreatorContext,
    args: dict[str, Any],
    new_evidences: list[dict[str, Any]],
) -> dict[str, Any]:
    """Update structured multi-turn AnalysisContext (inheritance + explicit overrides)."""
    merged = dict(prev_ctx)
    if (
        merged.get("creator_id") != creator_ctx.creator_id
        or merged.get("data_source") != creator_ctx.data_source
        or merged.get("data_version") != creator_ctx.data_version
    ):
        merged = {}

    merged["creator_id"] = creator_ctx.creator_id
    merged["author_id"] = creator_ctx.author_id
    merged["data_source"] = creator_ctx.data_source
    merged["data_version"] = creator_ctx.data_version
    merged["reference_date"] = creator_ctx.reference_date

    if args.get("metrics"):
        merged["metrics"] = list(args["metrics"])
    elif args.get("metric"):
        merged["metrics"] = [str(args["metric"])]
    if args.get("dimensions"):
        merged["dimensions"] = list(args["dimensions"])
    elif args.get("dimension"):
        merged["dimensions"] = [str(args["dimension"])]
    if args.get("time_range"):
        merged["time_range"] = dict(args["time_range"])
    elif args.get("days"):
        merged["time_range"] = {"type": "relative", "days": int(args["days"])}
    if "filters" in args and args["filters"] is not None:
        merged["filters"] = list(args["filters"])
    if "exclude_video_ids" in args and args["exclude_video_ids"] is not None:
        merged["excluded_video_ids"] = [str(x) for x in args["exclude_video_ids"]]
    elif new_evidences:
        # Fast-track queries execute their own scope. Discovery and hypothetical
        # probes do not replace the user's last measured population.
        ev = new_evidences[-1]
        summary = ev.get("summary") or {}
        if (
            ev.get("operator") != "calculate_what_if"
            and summary.get("scope") == "creator"
            and "excluded_video_ids" in summary
        ):
            merged["excluded_video_ids"] = [str(x) for x in summary["excluded_video_ids"]]
    if args.get("video_id"):
        merged["subject_video_ids"] = [str(args["video_id"])]
    elif args.get("video_ids"):
        merged["subject_video_ids"] = [str(x) for x in args["video_ids"]]
    if args.get("scope"):
        merged["scope"] = str(args["scope"])

    refs = list(merged.get("evidence_refs") or [])
    for ev in new_evidences:
        eid = str(ev.get("evidence_id") or "")
        if eid and eid not in refs:
            refs.append(eid)
    merged["evidence_refs"] = refs[-20:]
    return merged


def _execute_single_data_agent_op(
    tool_name: str,
    args: dict[str, Any],
    *,
    ctx: StudioRuntimeContext,
    router: DataSourceRouter,
    eng: AnalyticsOperatorEngine,
    creator_ctx: ResolvedCreatorContext,
    evidence_seq: int,
) -> tuple[dict[str, Any], DataEvidence | None, list[dict[str, Any]], str | None]:
    """Run one deterministic Data Agent discovery/operator/similarity tool."""
    reg = get_metric_registry()
    if tool_name == "list_metrics":
        data = {
            "data_source": creator_ctx.data_source,
            "metric_def_version": reg.version,
            "metrics": reg.list_metrics(
                source=creator_ctx.data_source,
                group=str(args.get("group") or "").strip() or None,
            ),
        }
        return data, None, [], None
    if tool_name == "describe_metric":
        data = reg.describe_metric(str(args.get("metric") or ""))
        return data, None, [], None
    if tool_name == "list_dimensions":
        data = {
            "data_source": creator_ctx.data_source,
            "dimensions": reg.list_dimensions(source=creator_ctx.data_source),
        }
        return data, None, [], None
    if tool_name == "get_data_coverage":
        scope = str(args.get("scope") or "creator")
        vid_arg = str(args.get("video_id") or "").strip() or None
        if creator_ctx.data_source == "kuairec_real" and router.kuairec_repo is not None:
            cov = router.kuairec_repo.get_data_coverage(
                author_id=creator_ctx.author_id if scope == "creator" else None,
                video_id=int(vid_arg) if (vid_arg and vid_arg.isdigit()) else None,
            )
        else:
            summary = ctx.repo.get_platform_summary()
            roll = ctx.repo.get_creator_rolling_stats(ctx.creator_id, window_days=90)
            cov = {
                "data_source": "platform_simulated",
                "data_version": creator_ctx.data_version,
                "is_historical_dataset": False,
                "reference_date": creator_ctx.reference_date,
                "date_range": {"start": roll.get("window_start"), "end": roll.get("window_end")},
                "video_count": creator_ctx.video_count,
                "available_dimensions": ["date", "video", "category", "duration_bucket", "upload_date", "lifecycle_stage"],
                "unavailable_fields": [],
                "platform_counts": summary.get("counts"),
                "sample_scope_note": creator_ctx.sample_scope_note,
            }
        return cov, None, [], None

    if tool_name == "query_metrics":
        p, ev, ch = eng.query_metrics(args, creator_ctx, evidence_seq=evidence_seq)
        return p, ev, ch, "data_query_called"
    if tool_name == "compare_periods":
        p, ev, ch = eng.compare_periods(args, creator_ctx, evidence_seq=evidence_seq)
        return p, ev, ch, "data_query_called"
    if tool_name == "compare_videos":
        p, ev, ch = eng.compare_videos(args, creator_ctx, evidence_seq=evidence_seq)
        return p, ev, ch, "video_diagnosis_called"
    if tool_name == "analyze_trend":
        p, ev, ch = eng.analyze_trend(args, creator_ctx, evidence_seq=evidence_seq)
        return p, ev, ch, "data_query_called"
    if tool_name == "analyze_distribution":
        p, ev, ch = eng.analyze_distribution(args, creator_ctx, evidence_seq=evidence_seq)
        return p, ev, ch, "data_query_called"
    if tool_name == "detect_anomalies":
        p, ev, ch = eng.detect_anomalies(args, creator_ctx, evidence_seq=evidence_seq)
        return p, ev, ch, "data_query_called"
    if tool_name == "analyze_contribution":
        p, ev, ch = eng.analyze_contribution(args, creator_ctx, evidence_seq=evidence_seq)
        return p, ev, ch, "data_query_called"
    if tool_name == "analyze_correlation":
        p, ev, ch = eng.analyze_correlation(args, creator_ctx, evidence_seq=evidence_seq)
        return p, ev, ch, "content_insights_called"
    if tool_name == "analyze_content_categories":
        p, ev, ch = eng.analyze_content_categories(args, creator_ctx, evidence_seq=evidence_seq)
        return p, ev, ch, "content_insights_called"
    if tool_name == "calculate_what_if":
        p, ev, ch = eng.calculate_what_if(args, creator_ctx, evidence_seq=evidence_seq)
        return p, ev, ch, "data_query_called"
    if tool_name == "find_similar_videos":
        if ctx.video_retriever is not None:
            p, ev, ch = ctx.video_retriever.find_similar_and_compare(
                video_id=str(args.get("video_id") or "").strip() or None,
                query_text=str(args.get("query_text") or "").strip() or None,
                same_category_only=bool(args.get("same_category_only", False)),
                match_duration_bucket=bool(args.get("match_duration_bucket", False)),
                top_k=max(3, min(int(args.get("top_k") or 10), 25)),
                better_performing_only=bool(args.get("better_performing_only", False)),
                target_metric=str(args.get("target_metric") or "plays"),
                evidence_seq=evidence_seq,
            )
            return p, ev, ch, "video_diagnosis_called"
        # Graceful comparable category+duration peer fallback when semantic index isn't mounted
        if creator_ctx.data_source == "kuairec_real" and router.kuairec_repo is not None:
            vid_str = str(args.get("video_id") or "").strip()
            if vid_str.isdigit():
                detail = router.kuairec_repo.get_video_detail(int(vid_str))
                if detail and detail.get("video"):
                    cat = detail["video"]["first_level_category_name"]
                    p, ev, ch = eng.compare_videos(
                        {
                            "metrics": ["plays", "completion_rate", "like_rate", "follows_per_1000_plays"],
                            "filters": [{"field": "category", "operator": "eq", "value": cat}],
                            "time_range": {"type": "all"},
                            "scope": "public_benchmark",
                            "limit": int(args.get("top_k") or 10),
                        },
                        creator_ctx,
                        evidence_seq=evidence_seq,
                    )
                    p["note"] = "当前未启用向量语义索引，已退回至同分类公开样本对比基线。"
                    return p, ev, ch, "video_diagnosis_called"
        raise ValueError("Video semantic retriever is not configured for this environment.")

    raise ValueError(f"Unknown Data Agent operator '{tool_name}'.")


# ==============================================================================
# TRACK A: FAST DETERMINISTIC OPERATOR / LEGACY COMPATIBILITY NODES
# ==============================================================================


def route_analytics_entry(
    state: AnalyticsSubgraphState,
) -> Literal["authorize_and_cache_check", "resolve_analysis_scope"]:
    if state.get("mode") == "autonomous" or state.get("tool_name") == "run_autonomous_analysis":
        return "resolve_analysis_scope"
    return "authorize_and_cache_check"


def authorize_and_cache_check_node(
    state: AnalyticsSubgraphState,
    runtime: Runtime[StudioRuntimeContext],
) -> dict[str, Any]:
    """Fast-track Node 1: Enforce tenant isolation and check legacy diagnosis cache."""
    ctx = runtime.context
    tool_name = str(state.get("tool_name") or "")
    args = dict(state.get("arguments") or {})
    req_cid = str(args.get("creator_id") or "").strip()
    if req_cid and req_cid != ctx.creator_id:
        return {
            "error_message": f"Access denied: cannot query data for creator '{req_cid}'."
        }

    existing = list(state.get("existing_diagnosis_reports") or [])
    if tool_name == "analyze_conversion_funnel" and ctx.data_source == "platform_simulated":
        vid = str(args.get("video_id") or "").strip()
        lim = max(1, min(int(args.get("baseline_limit") or 10), 20))
        cached = _find_cached_diagnosis(existing, vid, lim)
        if cached is not None:
            return {
                "raw_payload": cached,
                "new_diagnosis_report": None,
                "counter_increment": "video_diagnosis_called",
                "error_message": None,
                "tool_details": {
                    "op": "analyze_conversion_funnel",
                    "video_id": vid,
                    "primary_signal": cached.get("primary_signal"),
                    "signals": cached.get("signals"),
                    "cached": True,
                },
            }
    elif tool_name == "compare_similar_videos" and ctx.data_source == "platform_simulated":
        vid = str(args.get("video_id") or "").strip()
        lim = max(1, min(int(args.get("limit") or 10), 20))
        cached = _find_cached_diagnosis(existing, vid, lim)
        if cached is not None:
            payload = {
                "video_id": vid,
                "peer_sample_size": cached["peer_sample_size"],
                "peer_video_ids": cached["peer_video_ids"],
                "rows": cached["comparison_rows"],
                "markdown_table": cached["comparison_table"],
                "what_if_ctr_recovery": cached["what_if_ctr_recovery"],
            }
            return {
                "raw_payload": payload,
                "new_diagnosis_report": None,
                "counter_increment": "video_diagnosis_called",
                "error_message": None,
                "tool_details": {"op": "compare_similar_videos", "video_id": vid, "cached": True},
            }

    return {"error_message": None, "raw_payload": None}


def execute_analytics_op_node(
    state: AnalyticsSubgraphState,
    runtime: Runtime[StudioRuntimeContext],
) -> dict[str, Any]:
    """Fast-track Node 2: Run deterministic SQL+Python legacy tool or composable Data Agent operator."""
    t0 = time.perf_counter()
    start_ms = time.time_ns() // 1_000_000
    ctx = runtime.context
    tool_name = str(state.get("tool_name") or "")
    args = dict(state.get("arguments") or {})
    lock_cm = ctx.db_lock if ctx.db_lock is not None else nullcontext()

    router, _qb, eng = _ensure_engine(ctx)
    creator_ctx = _resolve_creator_ctx(ctx, router)
    ev_seq = max(1, int(state.get("evidence_seq_start") or 1))

    new_diag: dict[str, Any] | None = None
    counter_inc: str | None = None
    details: dict[str, Any] = {"op": tool_name, "data_source": creator_ctx.data_source}
    new_evidences: list[dict[str, Any]] = []
    op_charts: list[dict[str, Any]] = []

    try:
        with lock_cm:
            # --- New Composable Data Agent Tools ---
            if tool_name in {
                "list_metrics",
                "describe_metric",
                "list_dimensions",
                "get_data_coverage",
                "query_metrics",
                "compare_periods",
                "compare_videos",
                "analyze_trend",
                "analyze_distribution",
                "detect_anomalies",
                "analyze_contribution",
                "analyze_correlation",
                "analyze_content_categories",
                "calculate_what_if",
                "find_similar_videos",
            }:
                payload, ev, op_charts, counter_inc = _execute_single_data_agent_op(
                    tool_name,
                    args,
                    ctx=ctx,
                    router=router,
                    eng=eng,
                    creator_ctx=creator_ctx,
                    evidence_seq=ev_seq,
                )
                if ev is not None:
                    ev_dict = ev.to_dict()
                    new_evidences.append(ev_dict)
                    details["evidence_id"] = ev.evidence_id
                    details["cached"] = ev.cached
                    details["sample_size"] = ev.sample_size
                    # Compact view for LLM to prevent context bloat
                    payload = ev.compact_llm_view(max_rows=12)

            # --- Legacy Tools (Smart Dual-Source Support) ---
            elif tool_name == "list_creator_videos":
                limit = max(1, min(int(args.get("limit") or 10), 30))
                if creator_ctx.data_source == "kuairec_real" and router.kuairec_repo is not None and creator_ctx.author_id is not None:
                    cat = str(args.get("category") or args.get("topic_cluster") or "").strip() or None
                    vids = router.kuairec_repo.list_author_videos(
                        creator_ctx.author_id, limit=limit, category=cat
                    )
                    payload = {
                        "data_source": "kuairec_real",
                        "creator_id": creator_ctx.creator_id,
                        "count": len(vids),
                        "videos": vids,
                    }
                    details["count"] = len(vids)
                else:
                    topic = str(args.get("topic_cluster") or "").strip() or None
                    payload = ctx.repo.list_creator_videos(
                        ctx.creator_id, limit=limit, topic_cluster=topic
                    )
                    details["count"] = len(payload)

            elif tool_name == "get_video_metrics":
                vid = str(args.get("video_id") or "").strip()
                if creator_ctx.data_source == "kuairec_real":
                    if router.kuairec_repo is None or creator_ctx.author_id is None:
                        raise ValueError("当前账号没有可用的 KuaiRec 作者数据。")
                    if not vid.isdigit():
                        raise ValueError(f"KuaiRec video_id must be numeric, got '{vid}'.")
                    det = router.kuairec_repo.get_video_detail(int(vid), author_id=creator_ctx.author_id)
                    if det is None:
                        raise KeyError("当前作者的作品中未找到该视频。")
                    payload = det
                else:
                    payload = compute_video_metrics(ctx.repo, ctx.creator_id, vid)
                details["video_id"] = vid

            elif tool_name == "get_traffic_sources":
                if creator_ctx.data_source == "kuairec_real":
                    return {
                        "error_message": (
                            "KuaiRec 公开数据集不包含分流量渠道（推荐/搜索/关注）曝光与点击数据，"
                            "请改用 query_metrics / analyze_trend / analyze_contribution 分析播放、曝光与互动表现。"
                        )
                    }
                vid = str(args.get("video_id") or "").strip()
                wt = str(args.get("window_type") or "first_24h").strip()
                payload = compute_traffic_sources(ctx.repo, ctx.creator_id, vid, window_type=wt)
                details.update(video_id=vid, window_type=wt)

            elif tool_name == "get_audience_retention":
                if creator_ctx.data_source == "kuairec_real":
                    return {
                        "error_message": (
                            "KuaiRec 公开数据集不包含逐秒留存曲线，请改用 query_metrics 查询 "
                            "`completion_rate`、`valid_play_rate`、`long_play_rate`、`short_play_rate` 与 `avg_play_progress`。"
                        )
                    }
                vid = str(args.get("video_id") or "").strip()
                payload = compute_audience_retention(ctx.repo, ctx.creator_id, vid)
                details["video_id"] = vid

            elif tool_name == "compare_similar_videos":
                vid = str(args.get("video_id") or "").strip()
                lim = max(1, min(int(args.get("limit") or 10), 20))
                if creator_ctx.data_source == "kuairec_real":
                    p, ev, op_charts, counter_inc = _execute_single_data_agent_op(
                        "find_similar_videos",
                        {"video_id": vid, "top_k": lim},
                        ctx=ctx,
                        router=router,
                        eng=eng,
                        creator_ctx=creator_ctx,
                        evidence_seq=ev_seq,
                    )
                    if ev is not None:
                        new_evidences.append(ev.to_dict())
                        payload = ev.compact_llm_view(max_rows=12)
                    else:
                        payload = p
                else:
                    payload = compute_similar_videos_comparison(
                        ctx.repo, ctx.creator_id, vid, limit=lim
                    )
                    counter_inc = "video_diagnosis_called"
                details["video_id"] = vid

            elif tool_name == "analyze_conversion_funnel":
                vid = str(args.get("video_id") or "").strip()
                lim = max(1, min(int(args.get("baseline_limit") or 10), 20))
                if creator_ctx.data_source == "kuairec_real":
                    # KuaiRec real funnel: shows -> plays -> valid_plays -> complete_plays -> likes -> new_follows
                    p, ev, op_charts = eng.query_metrics(
                        {
                            "metrics": [
                                "shows",
                                "plays",
                                "valid_plays",
                                "complete_plays" if False else "completion_rate",
                                "valid_play_rate",
                                "short_play_rate",
                                "like_rate",
                                "collect_rate",
                                "follows_per_1000_plays",
                            ],
                            "dimensions": ["video"],
                            "filters": [{"field": "video_id", "operator": "eq", "value": vid}],
                            "time_range": {"type": "all"},
                            "scope": "public_benchmark",
                        },
                        creator_ctx,
                        evidence_seq=ev_seq,
                    )
                    new_evidences.append(ev.to_dict())
                    payload = ev.compact_llm_view(max_rows=10)
                    counter_inc = "video_diagnosis_called"
                else:
                    payload = compute_conversion_funnel(
                        ctx.repo, ctx.creator_id, vid, baseline_limit=lim
                    )
                    new_diag = payload
                    counter_inc = "video_diagnosis_called"
                    details.update(
                        video_id=vid,
                        primary_signal=payload.get("primary_signal"),
                        signals=payload.get("signals"),
                    )

            elif tool_name == "get_follower_trends":
                days = max(7, min(int(args.get("days") or 30), 90))
                if creator_ctx.data_source == "kuairec_real":
                    p, ev, op_charts = eng.analyze_trend(
                        {
                            "metrics": ["new_follows", "cancel_follows", "follows_per_1000_plays"],
                            "days": days,
                        },
                        creator_ctx,
                        evidence_seq=ev_seq,
                    )
                    new_evidences.append(ev.to_dict())
                    payload = ev.compact_llm_view(max_rows=15)
                    counter_inc = "follower_trends_called"
                else:
                    payload = compute_follower_trends(ctx.repo, ctx.creator_id, days=max(14, days))
                    counter_inc = "follower_trends_called"
                    details.update(days=days, signals=payload.get("signals"))

            elif tool_name == "get_content_insights":
                days = max(14, min(int(args.get("days") or 60), 180))
                if creator_ctx.data_source == "kuairec_real":
                    p, ev, op_charts = eng.analyze_content_categories(
                        {
                            "dimension": "category",
                            "metrics": ["plays", "completion_rate", "like_rate", "follows_per_1000_plays"],
                            "time_range": {"type": "relative", "days": days},
                        },
                        creator_ctx,
                        evidence_seq=ev_seq,
                    )
                    new_evidences.append(ev.to_dict())
                    payload = ev.compact_llm_view(max_rows=15)
                    counter_inc = "content_insights_called"
                else:
                    payload = compute_content_strategy_insights(ctx.repo, ctx.creator_id, days=max(30, days))
                    counter_inc = "content_insights_called"
                    details.update(days=days, sample_videos=payload.get("sample_videos"))
            else:
                return {"error_message": f"Unknown analytics tool '{tool_name}'."}
    except (KeyError, TenantAccessError, ValueError, PermissionError, RuntimeError) as exc:
        return {"error_message": str(exc)}

    dur_ms = (time.perf_counter() - t0) * 1000.0
    ctx.tracer.record(
        kind="node_exec",
        name=f"analytics.{tool_name}",
        start_ms=start_ms,
        duration_ms=dur_ms,
        attributes={
            "cached": details.get("cached"),
            "sample_size": details.get("sample_size"),
        },
    )
    if op_charts and isinstance(payload, dict):
        payload = {**payload, "_op_charts": op_charts}

    updated_ctx = _merge_analysis_context(
        dict(state.get("analysis_context") or {}),
        creator_ctx=creator_ctx,
        args=args,
        new_evidences=new_evidences,
    )
    return {
        "raw_payload": payload,
        "new_diagnosis_report": new_diag,
        "new_data_evidences": new_evidences,
        "updated_analysis_context": updated_ctx,
        "counter_increment": counter_inc,
        "tool_details": details,
        "error_message": None,
    }


def extract_charts_and_signals_node(
    state: AnalyticsSubgraphState,
    runtime: Runtime[StudioRuntimeContext],
) -> dict[str, Any]:
    """Fast-track Node 3: Stream charts live, strip verbose chart blobs from LLM payload, extract numbers."""
    if err := state.get("error_message"):
        return {
            "tool_output_text": str(err),
            "tool_details": {"op": state.get("tool_name"), "error": True},
            "new_charts": [],
            "new_data_evidences": [],
            "verified_numbers": [],
            "drilldown_hints": [],
        }

    details = dict(state.get("tool_details") or {"op": state.get("tool_name")})
    raw_payload = state.get("raw_payload")
    extracted_charts: list[dict[str, Any]] = []
    drilldown_hints: list[str] = []

    if isinstance(raw_payload, dict):
        payload = raw_payload.copy()
        for chart in payload.pop("_op_charts", []):
            extracted_charts.append(chart)
        for chart in payload.pop("charts", []):
            extracted_charts.append(chart)
            if details.get("op") == "get_follower_trends" and "x_axis" in chart and "series" in chart:
                payload["daily"] = {
                    "dates": chart["x_axis"],
                    **{series["name"]: series["data"] for series in chart["series"]},
                }
        if chart_spec := payload.pop("chart_spec", None):
            extracted_charts.append(chart_spec)
        payload.pop("comparison_rows", None)

        signals = set(payload.get("signals") or [])
        if details.get("op") == "analyze_conversion_funnel":
            if "low_ctr" in signals:
                drilldown_hints.append("get_traffic_sources")
            if "early_5s_retention_drop" in signals or "mid_video_retention_cliff" in signals:
                drilldown_hints.append("get_audience_retention")
            if "search_evergreen_tail" in signals:
                drilldown_hints.append("get_traffic_sources(window_type='total_90d')")
    else:
        payload = raw_payload

    existing_ids = set(state.get("existing_chart_ids") or [])
    fresh_charts: list[dict[str, Any]] = []
    for ch in extracted_charts:
        cid = str(ch.get("chart_id") or "")
        if cid and cid in existing_ids:
            continue
        if cid:
            existing_ids.add(cid)
        fresh_charts.append(ch)
        emit_stream_event(runtime.stream_writer, "chart", ch)

    verified = sorted(extract_integers(json.dumps(payload, ensure_ascii=False)))
    compact_text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return {
        "new_charts": fresh_charts,
        "verified_numbers": verified,
        "drilldown_hints": drilldown_hints,
        "tool_output_text": compact_text,
        "tool_details": details,
    }


def route_after_auth(
    state: AnalyticsSubgraphState,
) -> Literal["execute_analytics_op", "extract_charts_and_signals"]:
    if state.get("error_message") or state.get("raw_payload") is not None:
        return "extract_charts_and_signals"
    return "execute_analytics_op"


# ==============================================================================
# TRACK B: AUTONOMOUS MULTI-STEP PLANNING & HYPOTHESIS VERIFICATION NODES
# ==============================================================================


def resolve_analysis_scope_node(
    state: AnalyticsSubgraphState,
    runtime: Runtime[StudioRuntimeContext],
) -> dict[str, Any]:
    """Autonomous Node 1: Merge multi-turn AnalysisContext with incoming objective & constraints."""
    ctx = runtime.context
    args = dict(state.get("arguments") or {})
    prev_ctx = dict(state.get("analysis_context") or {})
    same_context = (
        prev_ctx.get("creator_id") == ctx.creator_id
        and prev_ctx.get("data_source") == ctx.data_source
        and prev_ctx.get("data_version") == ctx.data_version
    )
    inherited = prev_ctx if same_context else {}

    objective = str(args.get("objective") or state.get("question") or "综合运营数据分析").strip()
    metrics = list(args.get("metrics") or inherited.get("metrics") or [])
    if not metrics:
        metrics = ["plays", "new_follows", "follows_per_1000_plays", "completion_rate"]
    dimensions = list(args.get("dimensions") or inherited.get("dimensions") or [])
    if args.get("time_range"):
        time_range = dict(args["time_range"])
    elif args.get("days"):
        time_range = {"type": "relative", "days": int(args["days"])}
    elif inherited.get("time_range"):
        time_range = dict(inherited["time_range"])
    else:
        time_range = {"type": "relative", "days": 14}

    filters = list(args["filters"]) if "filters" in args else list(inherited.get("filters") or [])
    exclude_ids = (
        [str(x) for x in args["exclude_video_ids"]]
        if "exclude_video_ids" in args
        else list(inherited.get("excluded_video_ids") or [])
    )
    baseline_mode = str(args.get("scope") or inherited.get("scope") or "creator")

    emit_stream_event(
        runtime.stream_writer,
        "analysis_stage",
        {"stage": "resolve_scope", "objective": objective, "time_range": time_range},
    )
    return {
        "objective": objective,
        "target_metrics": metrics,
        "dimensions": dimensions,
        "time_range": time_range,
        "filters": filters,
        "exclude_video_ids": exclude_ids,
        "baseline_mode": baseline_mode,
        "plan_history": [],
        "executed_steps": [],
        "step_outputs": {},
        "executed_fingerprints": [],
        "new_data_evidences": [],
        "new_charts": [],
        "anomaly_signals": [],
        "hypotheses": [],
        "data_gaps": [],
        "plan_rounds": 0,
        "max_plan_rounds": max(1, min(ctx.max_plan_rounds, 3)),
        "steps_executed": 0,
        "max_steps": max(3, min(ctx.max_analysis_steps, 10)),
        "consecutive_no_gain": 0,
        "last_step_gain": 0,
        "stop_reason": "",
    }


def inspect_data_coverage_node(
    state: AnalyticsSubgraphState,
    runtime: Runtime[StudioRuntimeContext],
) -> dict[str, Any]:
    """Autonomous Node 2: Verify data availability, sample size, date coverage & field limits."""
    ctx = runtime.context
    router, _qb, eng = _ensure_engine(ctx)
    creator_ctx = _resolve_creator_ctx(ctx, router)
    lock_cm = ctx.db_lock if ctx.db_lock is not None else nullcontext()
    with lock_cm:
        cov, _, _, _ = _execute_single_data_agent_op(
            "get_data_coverage",
            {"scope": state.get("baseline_mode") or "creator"},
            ctx=ctx,
            router=router,
            eng=eng,
            creator_ctx=creator_ctx,
            evidence_seq=int(state.get("evidence_seq_start") or 1),
        )
    gaps = list(state.get("data_gaps") or [])
    v_cnt = int(cov.get("video_count") or 0)
    if v_cnt == 0:
        gaps.append("当前创作者与筛选范围内暂无可用视频观测数据，无法执行进一步指标计算。")
        return {
            "data_coverage": cov,
            "data_gaps": gaps,
            "next_action": "synthesize",
            "stop_reason": "no_data_available",
        }
    if v_cnt == 1:
        gaps.append(
            "当前作者在数据集中仅有 1 条样本作品，无法在同作者内部构建多作品对比基线，已自动补充同类别公开基线参考。"
        )
    emit_stream_event(
        runtime.stream_writer,
        "analysis_stage",
        {
            "stage": "coverage_checked",
            "data_source": cov.get("data_source"),
            "video_count": v_cnt,
            "date_range": cov.get("date_range"),
        },
    )
    return {
        "data_coverage": cov,
        "data_gaps": gaps,
        "next_action": "plan",
    }


def route_after_coverage(
    state: AnalyticsSubgraphState,
) -> Literal["plan_analysis", "synthesize_analysis"]:
    if state.get("next_action") == "synthesize":
        return "synthesize_analysis"
    return "plan_analysis"


async def plan_analysis_node(
    state: AnalyticsSubgraphState,
    runtime: Runtime[StudioRuntimeContext],
) -> dict[str, Any]:
    """Autonomous Node 3: Generate or dynamically revise a structured AnalysisPlan."""
    t0 = time.perf_counter()
    start_ms = time.time_ns() // 1_000_000
    ctx = runtime.context
    plan_round = int(state.get("plan_rounds") or 0) + 1
    objective = str(state.get("objective") or "")
    metrics = list(state.get("target_metrics") or ["plays", "follows_per_1000_plays"])
    dims = list(state.get("dimensions") or [])
    tr = dict(state.get("time_range") or {"type": "relative", "days": 14})
    filters = list(state.get("filters") or [])
    exclude_ids = list(state.get("exclude_video_ids") or [])
    scope = str(state.get("baseline_mode") or "creator")
    executed_fps = set(state.get("executed_fingerprints") or [])
    cov = dict(state.get("data_coverage") or {})
    signals = list(state.get("anomaly_signals") or [])

    base_params: dict[str, Any] = {
        "time_range": tr,
        "filters": filters,
        "exclude_video_ids": exclude_ids,
        "scope": scope,
    }
    steps: list[dict[str, Any]] = []
    rationale = ""

    # Optional LLM dynamic planner for initial round when explicitly enabled
    llm_steps: list[dict[str, Any]] = []
    if plan_round == 1 and ctx.enable_llm_data_planner:
        try:
            prompt = (
                f"你是视频创作者数据分析规划器。请为以下分析目标生成 2-4 步 JSON 分析计划（steps 数组），"
                f"每步包含 id, action, params, depends_on。\n"
                f"可用 action: compare_periods, analyze_trend, analyze_content_categories, "
                f"analyze_distribution, detect_anomalies, analyze_contribution, analyze_correlation, calculate_what_if。\n"
                f"目标：{objective}\n可用日期：{cov.get('date_range')}\n样本视频数：{cov.get('video_count')}\n"
                f"只输出严格 JSON：{{\"steps\": [...]}}"
            )
            req = LLMRequest(
                model=ctx.llm.model,
                system_prompt="只输出紧凑 JSON 对象，不要解释。",
                messages=(ChatMessage(role="user", content=prompt),),
                tools=(),
                max_output_tokens=600,
                temperature=0.0,
            )
            resp = await ctx.tracer.complete(
                ctx.llm, req, node="analytics.plan_analysis", cancel_event=ctx.cancel_event
            )
            raw = resp.content.strip()
            start_i, end_i = raw.find("{"), raw.rfind("}")
            if start_i != -1 and end_i > start_i:
                parsed = json.loads(raw[start_i : end_i + 1])
                allowed_ops = {
                    "compare_periods",
                    "analyze_trend",
                    "analyze_content_categories",
                    "analyze_distribution",
                    "detect_anomalies",
                    "analyze_contribution",
                    "analyze_correlation",
                    "calculate_what_if",
                    "query_metrics",
                    "compare_videos",
                }
                for idx, st in enumerate(parsed.get("steps") or [], start=1):
                    act = str(st.get("action") or "")
                    if act in allowed_ops:
                        p = {**base_params, **dict(st.get("params") or {})}
                        llm_steps.append(
                            {
                                "id": str(st.get("id") or f"r{plan_round}_s{idx}"),
                                "action": act,
                                "params": p,
                                "depends_on": list(st.get("depends_on") or []),
                            }
                        )
        except Exception:
            llm_steps = []

    if llm_steps:
        steps = llm_steps[:4]
        rationale = "基于大模型动态生成初始分析计划。"
    elif plan_round == 1:
        # Adaptive Round-1 initial plan driven by requested metrics, dimensions, and sample coverage
        primary_m = metrics[0]
        steps.append(
            {
                "id": "r1_period",
                "action": "compare_periods",
                "params": {**base_params, "metrics": metrics[:4]},
                "depends_on": [],
            }
        )
        steps.append(
            {
                "id": "r1_trend",
                "action": "analyze_trend",
                "params": {**base_params, "metrics": metrics[:2]},
                "depends_on": [],
            }
        )
        if int(cov.get("video_count") or 0) >= 2:
            steps.append(
                {
                    "id": "r1_dist",
                    "action": "analyze_distribution",
                    "params": {**base_params, "metric": primary_m, "dimension": "video"},
                    "depends_on": [],
                }
            )
            if dims and dims[0] in {"category", "duration_bucket", "lifecycle_stage"}:
                steps.append(
                    {
                        "id": "r1_dim",
                        "action": "analyze_content_categories",
                        "params": {**base_params, "dimension": dims[0], "metrics": metrics[:4]},
                        "depends_on": [],
                    }
                )
        elif ctx.data_source == "kuairec_real":
            # Single-video real author: automatically pull public category benchmark!
            steps.append(
                {
                    "id": "r1_peer_cat",
                    "action": "analyze_content_categories",
                    "params": {
                        "dimension": "category",
                        "metrics": metrics[:4],
                        "time_range": tr,
                        "scope": "public_benchmark",
                    },
                    "depends_on": [],
                }
            )
        rationale = "初始诊断：并行评估周期环比变化、逐日趋势与个体分布（或同类公开基线）。"
    else:
        # Round 2+ dynamic plan revision based on intermediate signals & observations
        sig_types = {str(s.get("type") or "") for s in signals}
        followups: list[dict[str, Any]] = []

        if "ratio_shift" in sig_types or "period_divergence" in sig_types:
            ratio_m = next(
                (str(s.get("metric")) for s in signals if s.get("type") in {"ratio_shift", "period_divergence"} and s.get("metric")),
                "follows_per_1000_plays",
            )
            followups.append(
                {
                    "id": f"r{plan_round}_contrib_cat",
                    "action": "analyze_contribution",
                    "params": {**base_params, "metric": ratio_m, "dimension": "category"},
                    "depends_on": [],
                }
            )
            followups.append(
                {
                    "id": f"r{plan_round}_contrib_dur",
                    "action": "analyze_contribution",
                    "params": {**base_params, "metric": ratio_m, "dimension": "duration_bucket"},
                    "depends_on": [],
                }
            )

        if "outlier_skew" in sig_types and not exclude_ids:
            followups.append(
                {
                    "id": f"r{plan_round}_excl_top",
                    "action": "calculate_what_if",
                    "params": {
                        **base_params,
                        "scenario_type": "exclude_outlier_impact",
                        "metrics": metrics[:4],
                    },
                    "depends_on": [],
                }
            )

        if "volume_shift" in sig_types and int(cov.get("video_count") or 0) >= 2:
            vol_m = next(
                (str(s.get("metric")) for s in signals if s.get("type") == "volume_shift" and s.get("metric")),
                "plays",
            )
            followups.append(
                {
                    "id": f"r{plan_round}_contrib_vid",
                    "action": "analyze_contribution",
                    "params": {**base_params, "metric": vol_m, "dimension": "video"},
                    "depends_on": [],
                }
            )

        if "series_anomaly" not in sig_types and plan_round == 2:
            followups.append(
                {
                    "id": f"r{plan_round}_anom",
                    "action": "detect_anomalies",
                    "params": {**base_params, "metric": metrics[0], "dimension": "date"},
                    "depends_on": [],
                }
            )

        steps = followups
        rationale = f"第 {plan_round} 轮动态下钻：根据上轮异常/偏斜/变化信号追加归因与稳健性检验。"

    # Explicitly requested decomposition is part of the task even for small movements.
    # Plain grouping (dimensions) does not imply an attribution request.
    contribution = (state.get("arguments") or {}).get("contribution_dimension")
    if plan_round == 1 and contribution in ("category", "duration_bucket", "video"):
        requested = {
            "id": "r1_requested_contribution",
            "action": "analyze_contribution",
            "params": {**base_params, "metric": metrics[0], "dimension": contribution},
            "depends_on": [],
        }
        if not any(
            s["action"] == requested["action"] and s["params"] == requested["params"]
            for s in steps
        ):
            steps.insert(1 if steps and steps[0]["action"] == "compare_periods" else 0, requested)
            rationale += " 首轮纳入用户指定的主指标贡献拆解。"

    # Deduplicate against already-executed query fingerprints
    fresh_steps = [
        st for st in steps if _step_fingerprint(st["action"], st["params"]) not in executed_fps
    ]
    remaining_budget = max(0, int(state.get("max_steps") or 8) - int(state.get("steps_executed") or 0))
    fresh_steps = fresh_steps[:remaining_budget]

    plan_doc = {
        "objective": objective,
        "revision": plan_round,
        "rationale": rationale,
        "steps": [
            {"id": s["id"], "action": s["action"], "depends_on": s.get("depends_on") or []}
            for s in fresh_steps
        ],
    }
    history = [*list(state.get("plan_history") or []), plan_doc]
    ctx.tracer.record(
        kind="node_exec",
        name="analytics.plan_analysis",
        start_ms=start_ms,
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        attributes={"round": plan_round, "steps": len(fresh_steps)},
    )
    emit_stream_event(runtime.stream_writer, "analysis_plan", plan_doc)
    return {
        "analysis_plan": plan_doc,
        "plan_history": history,
        "pending_steps": fresh_steps,
        "plan_rounds": plan_round,
    }


async def execute_plan_steps_node(
    state: AnalyticsSubgraphState,
    runtime: Runtime[StudioRuntimeContext],
) -> dict[str, Any]:
    """Autonomous Node 4: Execute pending plan steps with dependency waves, conditional parallelism & dedup."""
    ctx = runtime.context
    if ctx.cancel_event is not None and ctx.cancel_event.is_set():
        raise asyncio.CancelledError("Autonomous analytics execution cancelled.")

    pending = list(state.get("pending_steps") or [])
    if not pending:
        return {"pending_steps": [], "last_step_gain": 0}

    router, _qb, eng = _ensure_engine(ctx)
    creator_ctx = _resolve_creator_ctx(ctx, router)
    executed_steps = list(state.get("executed_steps") or [])
    step_outputs = dict(state.get("step_outputs") or {})
    executed_fps = list(state.get("executed_fingerprints") or [])
    evidences = list(state.get("new_data_evidences") or [])
    charts = list(state.get("new_charts") or [])
    existing_chart_ids = set(state.get("existing_chart_ids") or []) | {
        str(c.get("chart_id") or "") for c in charts if c.get("chart_id")
    }
    seq_cursor = int(state.get("evidence_seq_start") or 1) + len(evidences)
    steps_executed = int(state.get("steps_executed") or 0)
    max_steps = int(state.get("max_steps") or 8)
    new_gain = 0

    wave_lock = ctx.db_lock if ctx.db_lock is not None else threading.RLock()

    def _run_one(step: dict[str, Any], ev_seq: int) -> tuple[dict[str, Any], dict[str, Any] | None, DataEvidence | None, list[dict[str, Any]], str | None]:
        t0 = time.perf_counter()
        try:
            with wave_lock:
                payload, ev, ch, _ = _execute_single_data_agent_op(
                    step["action"],
                    step["params"],
                    ctx=ctx,
                    router=router,
                    eng=eng,
                    creator_ctx=creator_ctx,
                    evidence_seq=ev_seq,
                )
            return step, payload, ev, ch, None
        except Exception as exc:
            return step, None, None, [], f"{type(exc).__name__}: {exc}"
        finally:
            ctx.tracer.record(
                kind="tool_exec",
                name=f"data_agent.{step['action']}",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
            )

    # Wave execution honoring depends_on; independent steps within a wave run in parallel via asyncio.gather
    done_ids = {str(s["id"]) for s in executed_steps}
    remaining = list(pending)
    while remaining and steps_executed < max_steps:
        if ctx.cancel_event is not None and ctx.cancel_event.is_set():
            raise asyncio.CancelledError("Autonomous analytics execution cancelled.")
        ready = [s for s in remaining if all(dep in done_ids for dep in (s.get("depends_on") or []))]
        if not ready:
            ready = [remaining[0]]
        batch_cap = max(1, min(len(ready), max_steps - steps_executed))
        wave = ready[:batch_cap]
        wave_ids = {s["id"] for s in wave}
        remaining = [s for s in remaining if s["id"] not in wave_ids]

        # Run independent wave steps concurrently using worker threads (safe under db_lock)
        tasks = []
        for idx, st in enumerate(wave):
            emit_stream_event(
                runtime.stream_writer,
                "analysis_step",
                {"step_id": st["id"], "action": st["action"], "status": "running"},
            )
            tasks.append(asyncio.to_thread(_run_one, st, seq_cursor + idx))
        results = await asyncio.gather(*tasks)

        for st, payload, ev, ch_list, err in results:
            fp = _step_fingerprint(st["action"], st["params"])
            if fp not in executed_fps:
                executed_fps.append(fp)
            steps_executed += 1
            done_ids.add(str(st["id"]))
            if err is not None:
                executed_steps.append({"id": st["id"], "action": st["action"], "status": "error", "error": err})
                emit_stream_event(
                    runtime.stream_writer,
                    "analysis_step",
                    {"step_id": st["id"], "action": st["action"], "status": "error"},
                )
                continue
            ev_id: str | None = None
            if ev is not None:
                ev_id = f"E{seq_cursor}"
                ev_dict = {**ev.to_dict(), "evidence_id": ev_id}
                evidences.append(ev_dict)
                seq_cursor += 1
                new_gain += 1
            step_outputs[str(st["id"])] = {
                "action": st["action"],
                "evidence_id": ev_id,
                "payload": payload,
            }
            for ch in ch_list:
                ch_bound = {**ch, "evidence_id": ev_id} if ev_id else ch
                cid = str(ch_bound.get("chart_id") or "")
                if cid and cid in existing_chart_ids:
                    continue
                if cid:
                    existing_chart_ids.add(cid)
                charts.append(ch_bound)
                emit_stream_event(runtime.stream_writer, "chart", ch_bound)
            executed_steps.append(
                {
                    "id": st["id"],
                    "action": st["action"],
                    "status": "done",
                    "evidence_id": ev_id,
                    "cached": ev.cached if ev is not None else False,
                }
            )
            emit_stream_event(
                runtime.stream_writer,
                "analysis_step",
                {"step_id": st["id"], "action": st["action"], "status": "done", "evidence_id": ev_id},
            )

    return {
        "pending_steps": [],
        "executed_steps": executed_steps,
        "step_outputs": step_outputs,
        "executed_fingerprints": executed_fps,
        "new_data_evidences": evidences,
        "new_charts": charts,
        "steps_executed": steps_executed,
        "last_step_gain": new_gain,
    }


def analyze_observations_node(
    state: AnalyticsSubgraphState,
    runtime: Runtime[StudioRuntimeContext],
) -> dict[str, Any]:
    """Autonomous Node 5: Deterministically scan executed results for anomalies, skew, and mix shifts."""
    del runtime
    step_outputs = dict(state.get("step_outputs") or {})
    signals: list[dict[str, Any]] = []
    gaps = list(state.get("data_gaps") or [])

    for sid, rec in step_outputs.items():
        act = str(rec.get("action") or "")
        ev_id = rec.get("evidence_id")
        p = rec.get("payload") or {}
        if not isinstance(p, dict):
            continue

        if act == "compare_periods":
            mc = (p.get("comparison") or {}).get("metric_changes") or {}
            p_chg = (mc.get("plays") or {}).get("delta_pct")
            f_chg = (mc.get("follows_per_1000_plays") or {}).get("delta_pct")
            if p_chg is not None and f_chg is not None and (p_chg * f_chg < 0) and abs(f_chg) >= 10.0:
                signals.append(
                    {
                        "type": "period_divergence",
                        "metric": "follows_per_1000_plays",
                        "step_id": sid,
                        "evidence_id": ev_id,
                        "summary": f"播放量环比 {p_chg:+.1f}% 与每千次播放涨粉效率环比 {f_chg:+.1f}% 呈反向背离。",
                    }
                )
            for mid, info in mc.items():
                dp = info.get("delta_pct")
                dpp = info.get("delta_pp")
                if dp is not None and abs(float(dp)) >= 15.0:
                    kind = "ratio_shift" if (dpp is not None or mid == "follows_per_1000_plays") else "volume_shift"
                    signals.append(
                        {
                            "type": kind,
                            "metric": mid,
                            "delta_pct": dp,
                            "delta_pp": dpp,
                            "step_id": sid,
                            "evidence_id": ev_id,
                            "summary": f"{info.get('label', mid)} 环比变化 {info.get('formatted_change', '')}。",
                        }
                    )

        elif act == "analyze_distribution":
            dist = p.get("distribution") or {}
            if dist.get("outlier_skew_flag"):
                signals.append(
                    {
                        "type": "outlier_skew",
                        "metric": dist.get("metric"),
                        "top1_pct": dist.get("top1_concentration_pct"),
                        "skew_ratio": dist.get("mean_to_median_ratio"),
                        "step_id": sid,
                        "evidence_id": ev_id,
                        "summary": (
                            f"头部单品集中度高（Top1占比 {dist.get('top1_concentration_pct')}%，"
                            f"均值/中位数={dist.get('mean_to_median_ratio')}），均值易受个别爆款拉高。"
                        ),
                    }
                )

        elif act == "analyze_contribution":
            ca = p.get("contribution_analysis") or {}
            if ca.get("simpson_paradox_detected"):
                signals.append(
                    {
                        "type": "simpson_paradox",
                        "metric": ca.get("metric"),
                        "dimension": ca.get("dimension"),
                        "step_id": sid,
                        "evidence_id": ev_id,
                        "summary": f"检测到辛普森悖论风险：整体 {ca.get('metric')} 变化方向与多数分组自身效率变化相反，主要由 {ca.get('dimension')} 权重结构变化驱动。",
                    }
                )
            for fl in ca.get("structural_flags") or []:
                signals.append(
                    {
                        "type": str(fl),
                        "metric": ca.get("metric"),
                        "dimension": ca.get("dimension"),
                        "step_id": sid,
                        "evidence_id": ev_id,
                        "summary": f"按 {ca.get('dimension')} 分解 {ca.get('metric')} 呈现 `{fl}` 特征。",
                    }
                )
            if ca.get("outlier_dominance"):
                signals.append(
                    {
                        "type": "outlier_skew",
                        "metric": ca.get("metric"),
                        "step_id": sid,
                        "evidence_id": ev_id,
                        "summary": str(ca["outlier_dominance"].get("note") or ""),
                    }
                )

        elif act == "detect_anomalies":
            ad = p.get("anomaly_detection") or {}
            if ad.get("status") == "anomaly_detected":
                signals.append(
                    {
                        "type": "series_anomaly",
                        "count": len(ad.get("anomalies") or []),
                        "step_id": sid,
                        "evidence_id": ev_id,
                        "summary": str(ad.get("note") or ""),
                    }
                )
            elif ad.get("status") in {"insufficient_sample", "data_missing"}:
                note = str(ad.get("note") or "")
                if note and note not in gaps:
                    gaps.append(note)

    return {"anomaly_signals": signals, "data_gaps": gaps}


def evaluate_hypotheses_node(
    state: AnalyticsSubgraphState,
    runtime: Runtime[StudioRuntimeContext],
) -> dict[str, Any]:
    """Autonomous Node 6: Maintain structured hypotheses (supported/contradicted/inconclusive/unavailable)."""
    ctx = runtime.context
    step_outputs = dict(state.get("step_outputs") or {})
    signals = list(state.get("anomaly_signals") or [])
    hyps: list[dict[str, Any]] = []

    # Hypothesis 1: Single-video outlier dominance
    excl_rec = next(
        (r for r in step_outputs.values() if r.get("action") == "calculate_what_if" and (r.get("payload") or {}).get("scenario_type") == "exclude_outlier_impact"),
        None,
    )
    skew_sig = next((s for s in signals if s.get("type") == "outlier_skew"), None)
    if excl_rec is not None:
        mc = (excl_rec.get("payload") or {}).get("metric_comparison") or {}
        plays_dp = (mc.get("plays") or {}).get("delta_pct")
        supported = plays_dp is not None and abs(float(plays_dp)) >= 25.0
        hyps.append(
            {
                "id": "H_outlier_dominance",
                "statement": "整体指标显著受个别头部爆款作品拉动或稀释",
                "status": "supported" if supported else "contradicted",
                "evidence_ids": [x for x in [skew_sig.get("evidence_id") if skew_sig else None, excl_rec.get("evidence_id")] if x],
                "summary": f"剔除播放最高作品后播放量变化 {plays_dp}%。",
                "limitation": "仅验证剔除头部单品后的机械重算影响，不含平台推荐联动效应。",
            }
        )
    elif skew_sig is not None:
        hyps.append(
            {
                "id": "H_outlier_dominance",
                "statement": "整体均值受个别高播放单品显著拉动",
                "status": "inconclusive",
                "evidence_ids": [x for x in [skew_sig.get("evidence_id")] if x],
                "summary": skew_sig.get("summary", ""),
                "limitation": "尚待剔除头部作品重新聚合以量化影响幅度。",
            }
        )

    # Hypothesis 2: Category/Duration Mix Shift vs Within-Group Rate Drop
    ratio_contribs = [
        r
        for r in step_outputs.values()
        if r.get("action") == "analyze_contribution"
        and (r.get("payload") or {}).get("contribution_analysis", {}).get("method") == "kitagawa_bennet_mix_rate"
    ]
    for idx, rc in enumerate(ratio_contribs, start=1):
        ca = (rc.get("payload") or {}).get("contribution_analysis") or {}
        dim = ca.get("dimension")
        flags = set(ca.get("structural_flags") or [])
        if "mix_shift_dominated" in flags or "simpson_paradox_detected" in flags:
            status = "supported"
            desc = f"按 {dim} 分解，结构权重变化（Mix）主导总体比率变化（含辛普森悖论检测={ca.get('simpson_paradox_detected')}）。"
        elif "within_group_rate_dominated" in flags:
            status = "contradicted"
            desc = f"按 {dim} 分解，变化主要由各分组自身效率（Rate）变化驱动，而非结构权重偏移。"
        else:
            status = "inconclusive"
            desc = f"按 {dim} 分解，结构变化与组内效率变化幅度接近或变动较小。"
        hyps.append(
            {
                "id": f"H_mix_shift_{dim}_{idx}",
                "statement": f"整体效率变化主要由不同 {dim} 播放占比结构变化导致（而非同类型内容自身效率变化）",
                "status": status,
                "evidence_ids": [x for x in [rc.get("evidence_id")] if x],
                "summary": desc,
                "limitation": "Kitagawa-Bennet 为数学恒等分解，反映结构与组内贡献，不等同推荐算法因果归因。",
            }
        )

    # Hypothesis 3: Platform traffic-source / recommendation algorithm change (unavailable in KuaiRec!)
    if ctx.data_source == "kuairec_real":
        hyps.append(
            {
                "id": "H_traffic_channel_shift",
                "statement": "曝光/流量来源渠道（推荐流 vs 搜索 vs 关注页）结构变化导致表现波动",
                "status": "unavailable",
                "evidence_ids": [],
                "summary": "KuaiRec 公开数据集中未提供分渠道流量来源与推荐算法内部日志，该假设无法通过当前数据直接验证。",
                "limitation": "需要接入分渠道曝光/点击与逐秒留存明细数据方可进一步验证。",
            }
        )

    emit_stream_event(
        runtime.stream_writer,
        "hypotheses_update",
        {"count": len(hyps), "hypotheses": hyps},
    )
    return {"hypotheses": hyps}


def decide_next_action_node(
    state: AnalyticsSubgraphState,
    runtime: Runtime[StudioRuntimeContext],
) -> dict[str, Any]:
    """Autonomous Node 7: Stop early on zero gain, budget exhaustion, or sufficient evidence."""
    del runtime
    plan_rounds = int(state.get("plan_rounds") or 0)
    max_rounds = int(state.get("max_plan_rounds") or 3)
    steps_exec = int(state.get("steps_executed") or 0)
    max_steps = int(state.get("max_steps") or 8)
    last_gain = int(state.get("last_step_gain") or 0)
    no_gain_streak = (int(state.get("consecutive_no_gain") or 0) + 1) if last_gain == 0 else 0
    signals = list(state.get("anomaly_signals") or [])
    hyps = list(state.get("hypotheses") or [])

    if steps_exec >= max_steps or plan_rounds >= max_rounds:
        return {
            "consecutive_no_gain": no_gain_streak,
            "next_action": "synthesize",
            "stop_reason": "budget_reached",
        }
    if no_gain_streak >= 1:
        return {
            "consecutive_no_gain": no_gain_streak,
            "next_action": "synthesize",
            "stop_reason": "no_new_evidence_gain",
        }

    # Check if there are actionable drilldown signals not yet resolved
    needs_drilldown = any(
        s.get("type") in {"period_divergence", "ratio_shift", "volume_shift", "outlier_skew"}
        for s in signals
    )
    has_unresolved_hyp = any(h.get("status") == "inconclusive" for h in hyps)
    if (needs_drilldown or has_unresolved_hyp) and plan_rounds < max_rounds:
        return {
            "consecutive_no_gain": 0,
            "next_action": "replan",
            "stop_reason": "",
        }

    return {
        "consecutive_no_gain": 0,
        "next_action": "synthesize",
        "stop_reason": "sufficient_evidence",
    }


def route_after_decide(
    state: AnalyticsSubgraphState,
) -> Literal["plan_analysis", "synthesize_analysis"]:
    if state.get("next_action") == "replan":
        return "plan_analysis"
    return "synthesize_analysis"


def _diagnostic_view(evidence: dict[str, Any]) -> dict[str, Any]:
    """Project one step without duplicate tables. Preserve full evidence in graph state."""
    view = DataEvidence(**evidence).compact_llm_view(max_rows=4)
    summary = view["summary"]
    for key in ("data_version", "data_source", "dimensions", "time_range", "coverage", "caveats", "cached"):
        if summary.get(key) == view.get(key):
            summary.pop(key, None)
    for key in ("query_id", "query_ms", "metrics"):
        summary.pop(key, None)
    if view["operator"] in {
        "compare_periods", "analyze_distribution", "analyze_contribution", "detect_anomalies"
    }:
        summary.pop("rows", None)
    if summary.get("comparison"):
        summary["comparison"].pop("previous_rows", None)
    return view


def synthesize_analysis_node(
    state: AnalyticsSubgraphState,
    runtime: Runtime[StudioRuntimeContext],
) -> dict[str, Any]:
    """Autonomous Node 8: Package compact grounded evidences, hypotheses, charts, and AnalysisContext."""
    ctx = runtime.context
    router, _qb, _eng = _ensure_engine(ctx)
    creator_ctx = _resolve_creator_ctx(ctx, router)
    evidences = list(state.get("new_data_evidences") or [])
    hyps = list(state.get("hypotheses") or [])
    signals = list(state.get("anomaly_signals") or [])
    gaps = list(state.get("data_gaps") or [])
    plan_hist = list(state.get("plan_history") or [])
    charts = list(state.get("new_charts") or [])

    # Show the requested figures before optional drill-down detail in bounded LLM previews.
    priority = {"compare_periods": 0, "analyze_contribution": 1, "analyze_trend": 2}
    compact_evidences = [
        _diagnostic_view(ev)
        for ev in sorted(evidences, key=lambda e: priority.get(str(e.get("operator")), 3))
    ]

    updated_ctx = _merge_analysis_context(
        dict(state.get("analysis_context") or {}),
        creator_ctx=creator_ctx,
        args={
            "metrics": state.get("target_metrics"),
            "dimensions": state.get("dimensions"),
            "time_range": state.get("time_range"),
            "filters": state.get("filters"),
            "exclude_video_ids": state.get("exclude_video_ids"),
            "scope": state.get("baseline_mode"),
        },
        new_evidences=evidences,
    )

    summary_doc = {
        "mode": "autonomous_analysis",
        "objective": state.get("objective"),
        "data_source": creator_ctx.data_source,
        "data_version": creator_ctx.data_version,
        "is_historical_dataset": creator_ctx.is_historical_dataset,
        "reference_date": creator_ctx.reference_date,
        "stop_reason": state.get("stop_reason") or "completed",
        "plan_revisions": len(plan_hist),
        "steps_executed": int(state.get("steps_executed") or 0),
        "data_gaps": gaps,
        "evidences": compact_evidences,
        "anomaly_signals": signals,
        "hypotheses": hyps,
        "coverage": state.get("data_coverage"),
        "chart_ids": [str(c.get("chart_id") or "") for c in charts if c.get("chart_id")],
    }
    compact_text = json.dumps(summary_doc, ensure_ascii=False, separators=(",", ":"))
    verified = sorted(extract_integers(json.dumps(summary_doc, ensure_ascii=False)))

    ctx.tracer.record(
        kind="node_exec",
        name="analytics.synthesize_analysis",
        attributes={
            "plan_revisions": len(plan_hist),
            "steps_executed": int(state.get("steps_executed") or 0),
            "hypotheses": len(hyps),
            "stop_reason": summary_doc["stop_reason"],
        },
    )
    return {
        "updated_analysis_context": updated_ctx,
        "verified_numbers": verified,
        "counter_increment": "data_query_called",
        "tool_output_text": compact_text,
        "tool_details": {
            "op": "run_autonomous_analysis",
            "plan_revisions": len(plan_hist),
            "steps_executed": int(state.get("steps_executed") or 0),
            "stop_reason": summary_doc["stop_reason"],
            "evidence_count": len(evidences),
            "hypotheses_count": len(hyps),
        },
    }
