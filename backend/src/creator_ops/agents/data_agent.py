"""Independent Data Agent built as a standalone compiled LangGraph StateGraph."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import threading
import time
import uuid
from contextlib import nullcontext
from functools import lru_cache
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from creator_ops.agents.protocol import (
    AgentBudget,
    AgentResult,
    AgentTask,
    HandoffRequest,
    UnifiedEvidence,
)
from creator_ops.analytics.evidence import DataEvidence
from creator_ops.models import ChatMessage, LLMRequest
from creator_ops.nodes.analytics_nodes import (
    _ensure_engine,
    _execute_single_data_agent_op,
    _merge_analysis_context,
    _resolve_creator_ctx,
)
from creator_ops.observability import emit_stream_event
from creator_ops.state import StudioRuntimeContext, extract_integers

DATA_AGENT_SYSTEM_PROMPT = """你是 CreatorOps 的独立专业数据分析智能体（Data Agent）。
职责：
1. 基于指标语义层、安全参数化查询协议与 KuaiRec/平台运营数据，自主完成多轮探索与假设验证：
   理解业务目标 → 检查数据覆盖范围 → 选择指标与维度 → 制定/迭代分析计划 → 执行查询 → 观察数据与异常 → 提出假设 → 追加查询验证 → 形成结构化结论。
2. 仅调用数据与分析工具，严格区分：数据事实、数学贡献度分解、统计相关性、待验证假设与不可验证的因果结论。
3. 所有数字必须可追溯到真实 `DataEvidence`（`E#`），遵守 KuaiRec 历史时间范围、禁止将播放曝光比称为 CTR、禁止跨日累加去重用户数。
4. 遇到需要查平台规则/政策的问题时，通过 HandoffRequest 告知 Supervisor，严禁直接编造政策结论。"""

_POLICY_REF_RE = re.compile(
    r"(?:平台(?:最新)?(?:政策|规则)|激励(?:政策|计划|门槛)|违规|申诉|版本变化)"
)
_WORST_EXCLUDE_RE = re.compile(r"排除.{0,6}(?:最差|最低|表现差|垫底).{0,4}(\d+|一|两|二|三|四|五)?")
_SIMILAR_VIDEO_RE = re.compile(r"(?:相似|同类|对标|历史优质|爆款).{0,8}(?:视频|作品|内容)")
_CN_NUM = {"一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5}

_ALLOWED_AGENT_OPS: frozenset[str] = frozenset(
    {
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
    }
)


class DataAgentState(TypedDict, total=False):
    """Independent local working state of the Data Agent."""

    task: dict[str, Any]
    objective: str
    target_metrics: list[str]
    dimensions: list[str]
    contribution_dimension: str | None
    time_range: dict[str, Any]
    filters: list[dict[str, Any]]
    exclude_video_ids: list[str]
    exclude_worst_n: int
    include_similar_videos: bool
    scope: str
    analysis_context: dict[str, Any]
    evidence_seq_start: int
    existing_chart_ids: list[str]

    # Autonomous loop state
    data_coverage: dict[str, Any]
    plan_rounds: int
    max_plan_rounds: int
    steps_executed: int
    max_steps: int
    plan_history: list[dict[str, Any]]
    pending_steps: list[dict[str, Any]]
    executed_steps: list[dict[str, Any]]
    step_outputs: dict[str, Any]
    executed_fingerprints: list[str]
    anomaly_signals: list[dict[str, Any]]
    hypotheses: list[dict[str, Any]]
    data_gaps: list[str]
    ranked_video_ids: list[dict[str, Any]]
    consecutive_no_gain: int
    last_step_gain: int
    next_action: str
    stop_reason: str

    # Artifacts
    new_data_evidences: list[dict[str, Any]]
    new_charts: list[dict[str, Any]]
    updated_analysis_context: dict[str, Any]
    tools_used: list[str]
    tokens_used: int
    handoff_requests: list[dict[str, Any]]
    agent_result: dict[str, Any]


def _fp(action: str, params: dict[str, Any]) -> str:
    raw = json.dumps({"action": action, "params": params}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _infer_exclude_worst_n(objective: str, explicit: Any) -> int:
    if isinstance(explicit, int) and explicit > 0:
        return min(explicit, 10)
    m = _WORST_EXCLUDE_RE.search(objective)
    if not m:
        return 0
    raw = m.group(1)
    if not raw:
        return 3
    if raw.isdigit():
        return max(1, min(int(raw), 10))
    return _CN_NUM.get(raw, 3)


def _infer_default_metrics(objective: str, inherited: list[str]) -> list[str]:
    if inherited:
        return list(inherited)
    metrics: list[str] = []
    if any(k in objective for k in ("播放", "流量", "曝光", "下滑", "下降", "掉量", "表现", "增长")):
        metrics.append("plays")
    if any(k in objective for k in ("完播", "留存", "质量")):
        metrics.append("completion_rate")
    if any(k in objective for k in ("涨粉", "关注", "掉粉", "转粉")):
        metrics.append("follows_per_1000_plays")
        metrics.append("new_follows")
    if any(k in objective for k in ("点赞", "互动")):
        metrics.append("like_rate")
    if any(k in objective for k in ("收藏",)):
        metrics.append("collect_rate")
    if not metrics:
        metrics = ["plays", "completion_rate", "follows_per_1000_plays", "new_follows"]
    elif "plays" not in metrics:
        metrics.append("plays")
    elif len(metrics) == 1:
        metrics.extend(["completion_rate", "follows_per_1000_plays", "new_follows"])
    return list(dict.fromkeys(metrics))[:5]


def understand_and_check_coverage_node(
    state: DataAgentState,
    runtime: Runtime[StudioRuntimeContext],
) -> dict[str, Any]:
    """Step 1: Resolve business goal, inherit/override AnalysisContext, and verify data coverage."""
    t0 = time.perf_counter()
    start_ms = time.time_ns() // 1_000_000
    ctx = runtime.context
    task_raw = dict(state.get("task") or {})
    task_ctx = dict(task_raw.get("context") or {})
    objective = str(task_raw.get("objective") or state.get("objective") or "运营数据分析").strip()
    budget = AgentBudget.from_dict(task_raw.get("budget"))

    prev_ac = dict(state.get("analysis_context") or {})
    same_ctx = (
        prev_ac.get("creator_id") == ctx.creator_id
        and prev_ac.get("data_source") == ctx.data_source
        and prev_ac.get("data_version") == ctx.data_version
    )
    inherited = prev_ac if same_ctx else {}

    metrics = list(task_ctx.get("metrics") or []) or _infer_default_metrics(
        objective, list(inherited.get("metrics") or [])
    )
    dimensions = list(task_ctx.get("dimensions") or inherited.get("dimensions") or [])
    contrib_dim = task_ctx.get("contribution_dimension")
    if not contrib_dim and any(k in objective for k in ("哪类视频", "什么类型", "分类", "品类", "题材")):
        contrib_dim = "category"
    elif not contrib_dim and any(k in objective for k in ("时长", "多长")):
        contrib_dim = "duration_bucket"
    elif not contrib_dim and any(k in objective for k in ("哪条视频", "哪些视频", "单个作品", "拖累")):
        contrib_dim = "video"

    if task_ctx.get("time_range"):
        time_range = dict(task_ctx["time_range"])
    elif task_ctx.get("days"):
        time_range = {"type": "relative", "days": int(task_ctx["days"])}
    elif "30天" in objective or "一个月" in objective or "近一月" in objective:
        time_range = {"type": "relative", "days": 30}
    elif "7天" in objective or "七天" in objective or "一周" in objective:
        time_range = {"type": "relative", "days": 7}
    elif inherited.get("time_range"):
        time_range = dict(inherited["time_range"])
    else:
        time_range = {"type": "relative", "days": 14}

    filters = list(task_ctx["filters"]) if "filters" in task_ctx else list(inherited.get("filters") or [])
    exclude_ids = (
        [str(x) for x in task_ctx["exclude_video_ids"]]
        if "exclude_video_ids" in task_ctx and task_ctx["exclude_video_ids"] is not None
        else list(inherited.get("excluded_video_ids") or [])
    )
    exclude_worst_n = _infer_exclude_worst_n(objective, task_ctx.get("exclude_worst_n"))
    include_similar = bool(
        task_ctx.get("include_similar_videos") or _SIMILAR_VIDEO_RE.search(objective)
    )
    scope = str(task_ctx.get("scope") or inherited.get("scope") or "creator")

    # Inspect real data coverage deterministically
    router, _qb, eng = _ensure_engine(ctx)
    creator_ctx = _resolve_creator_ctx(ctx, router)
    lock_cm = ctx.db_lock if ctx.db_lock is not None else nullcontext()
    with lock_cm:
        cov, _, _, _ = _execute_single_data_agent_op(
            "get_data_coverage",
            {"scope": scope},
            ctx=ctx,
            router=router,
            eng=eng,
            creator_ctx=creator_ctx,
            evidence_seq=int(state.get("evidence_seq_start") or 1),
        )

    gaps: list[str] = []
    v_cnt = int(cov.get("video_count") or 0)
    next_action = "plan"
    stop_reason = ""
    if v_cnt == 0:
        gaps.append("当前创作者及筛选条件下暂无可用视频观测数据，无法执行进一步分析。")
        next_action = "synthesize"
        stop_reason = "no_data_available"
    elif v_cnt == 1:
        gaps.append(
            "当前作者在数据集中仅包含 1 条视频样本，无法构建多作品内部对比，将结合公开同类基线补充参照。"
        )
    if creator_ctx.is_historical_dataset:
        gaps.append(
            f"当前数据来自 KuaiRec 历史公开样本集（实际可用区间 {creator_ctx.date_min} ~ {creator_ctx.date_max}，参考日期 {creator_ctx.reference_date}），并非今日实时运营后台数据。"
        )

    handoffs: list[dict[str, Any]] = []
    if _POLICY_REF_RE.search(objective):
        handoffs.append(
            HandoffRequest(
                request_id=f"ho_{uuid.uuid4().hex[:8]}",
                from_agent="data_agent",
                kind="need_knowledge",
                recommended_agent="knowledge_agent",
                reason="用户目标中涉及平台规则或政策条款，需由 Knowledge Agent 检索权威规则证据，不能仅凭运营数据推断政策变更。",
                objective=objective,
                blocking=False,
            ).to_dict()
        )

    ctx.tracer.record(
        kind="node_exec",
        name="data_agent.check_coverage",
        start_ms=start_ms,
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        attributes={
            "agent_name": "data_agent",
            "task_id": task_raw.get("task_id"),
            "sample_size": v_cnt,
        },
    )
    emit_stream_event(
        runtime.stream_writer,
        "analysis_stage",
        {
            "stage": "coverage_checked",
            "agent": "data_agent",
            "data_source": cov.get("data_source"),
            "video_count": v_cnt,
            "date_range": cov.get("date_range"),
        },
    )
    return {
        "objective": objective,
        "target_metrics": metrics,
        "dimensions": dimensions,
        "contribution_dimension": contrib_dim,
        "time_range": time_range,
        "filters": filters,
        "exclude_video_ids": exclude_ids,
        "exclude_worst_n": exclude_worst_n,
        "include_similar_videos": include_similar,
        "scope": scope,
        "data_coverage": cov,
        "plan_rounds": 0,
        "max_plan_rounds": max(2, min(budget.max_turns, 4)),
        "steps_executed": 0,
        "max_steps": max(4, min(budget.max_tool_calls, ctx.max_analysis_steps + 2, 10)),
        "plan_history": [],
        "executed_steps": [],
        "step_outputs": {},
        "executed_fingerprints": [],
        "anomaly_signals": [],
        "hypotheses": [],
        "data_gaps": gaps,
        "ranked_video_ids": list(inherited.get("ranked_video_ids") or []),
        "new_data_evidences": [],
        "new_charts": [],
        "tools_used": ["get_data_coverage"],
        "tokens_used": 0,
        "consecutive_no_gain": 0,
        "last_step_gain": 0,
        "handoff_requests": handoffs,
        "next_action": next_action,
        "stop_reason": stop_reason,
    }


async def plan_analysis_iteration_node(
    state: DataAgentState,
    runtime: Runtime[StudioRuntimeContext],
) -> dict[str, Any]:
    """Step 2: Autonomous iterative planning — adapts each round based on observed results & hypotheses."""
    t0 = time.perf_counter()
    start_ms = time.time_ns() // 1_000_000
    ctx = runtime.context
    plan_round = int(state.get("plan_rounds") or 0) + 1
    objective = str(state.get("objective") or "")
    metrics = list(state.get("target_metrics") or ["plays", "completion_rate"])
    dims = list(state.get("dimensions") or [])
    contrib_dim = state.get("contribution_dimension")
    tr = dict(state.get("time_range") or {"type": "relative", "days": 14})
    filters = list(state.get("filters") or [])
    exclude_ids = list(state.get("exclude_video_ids") or [])
    exclude_worst_n = int(state.get("exclude_worst_n") or 0)
    include_similar = bool(state.get("include_similar_videos", False))
    scope = str(state.get("scope") or "creator")
    executed_fps = set(state.get("executed_fingerprints") or [])
    cov = dict(state.get("data_coverage") or {})
    signals = list(state.get("anomaly_signals") or [])
    ranked_videos = list(state.get("ranked_video_ids") or [])
    tokens_used = int(state.get("tokens_used") or 0)

    base_params: dict[str, Any] = {
        "time_range": tr,
        "filters": filters,
        "exclude_video_ids": exclude_ids,
        "scope": scope,
    }
    steps: list[dict[str, Any]] = []
    rationale = ""

    # Autonomous LLM planning iteration when explicitly enabled
    if ctx.enable_llm_data_planner and plan_round <= 2:
        obs_brief = {
            "round": plan_round,
            "objective": objective,
            "metrics": metrics,
            "time_range": tr,
            "video_count": cov.get("video_count"),
            "signals": signals[:6],
            "executed_actions": [s.get("action") for s in (state.get("executed_steps") or [])],
            "hypotheses": state.get("hypotheses") or [],
        }
        prompt = (
            f"请根据当前观测状态制定第 {plan_round} 轮数据分析动作（2-4 步 JSON 数组 `steps`），"
            f"每步含 id, action, params, depends_on。\n"
            f"可用 action: {sorted(_ALLOWED_AGENT_OPS)}。\n"
            f"若已有证据已足够验证主要假设，可输出 {{\"steps\": [], \"stop\": true}}。\n"
            f"当前状态：{json.dumps(obs_brief, ensure_ascii=False)}"
        )
        req = LLMRequest(
            model=ctx.llm.model,
            system_prompt=DATA_AGENT_SYSTEM_PROMPT + "\n只输出严格 JSON，不要额外文本。",
            messages=(ChatMessage(role="user", content=prompt),),
            tools=(),
            max_output_tokens=600,
            temperature=0.0,
        )
        try:
            resp = await ctx.tracer.complete(
                ctx.llm, req, node="data_agent.plan_iteration", cancel_event=ctx.cancel_event
            )
            tokens_used += resp.usage.total_tokens
            raw = resp.content.strip()
            s_i, e_i = raw.find("{"), raw.rfind("}")
            if s_i != -1 and e_i > s_i:
                parsed = json.loads(raw[s_i : e_i + 1])
                if parsed.get("stop") and plan_round > 1:
                    return {
                        "pending_steps": [],
                        "plan_rounds": plan_round,
                        "tokens_used": tokens_used,
                        "stop_reason": "llm_sufficient",
                    }
                for idx, st in enumerate(parsed.get("steps") or [], start=1):
                    act = str(st.get("action") or "")
                    if act in _ALLOWED_AGENT_OPS:
                        steps.append(
                            {
                                "id": str(st.get("id") or f"da_r{plan_round}_s{idx}"),
                                "action": act,
                                "params": {**base_params, **dict(st.get("params") or {})},
                                "depends_on": list(st.get("depends_on") or []),
                            }
                        )
                if steps:
                    rationale = f"Data Agent 第 {plan_round} 轮自主推理生成分析动作。"
        except Exception:
            steps = []

    if not steps:
        primary_m = metrics[0]
        v_cnt = int(cov.get("video_count") or 0)
        if plan_round == 1:
            steps.append(
                {
                    "id": "da_r1_period",
                    "action": "compare_periods",
                    "params": {**base_params, "metrics": metrics[:4]},
                    "depends_on": [],
                }
            )
            steps.append(
                {
                    "id": "da_r1_trend",
                    "action": "analyze_trend",
                    "params": {**base_params, "metrics": metrics[:2]},
                    "depends_on": [],
                }
            )
            if v_cnt >= 2:
                steps.append(
                    {
                        "id": "da_r1_dist",
                        "action": "analyze_distribution",
                        "params": {**base_params, "metric": primary_m, "dimension": "video"},
                        "depends_on": [],
                    }
                )
                steps.append(
                    {
                        "id": "da_r1_videos",
                        "action": "query_metrics",
                        "params": {
                            **base_params,
                            "metrics": metrics[:4],
                            "dimensions": ["video"],
                            "order_by": [{"metric": primary_m, "direction": "desc"}],
                            "limit": 12,
                        },
                        "depends_on": [],
                    }
                )
                if contrib_dim in {"category", "duration_bucket", "video"}:
                    steps.append(
                        {
                            "id": "da_r1_contrib",
                            "action": "analyze_contribution",
                            "params": {**base_params, "metric": primary_m, "dimension": contrib_dim},
                            "depends_on": [],
                        }
                    )
                elif dims and dims[0] in {"category", "duration_bucket", "lifecycle_stage"}:
                    steps.append(
                        {
                            "id": "da_r1_cat",
                            "action": "analyze_content_categories",
                            "params": {**base_params, "dimension": dims[0], "metrics": metrics[:4]},
                            "depends_on": [],
                        }
                    )
            elif ctx.data_source == "kuairec_real":
                steps.append(
                    {
                        "id": "da_r1_pub_bench",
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
            rationale = "第 1 轮探索：并行获取周期环比、日级趋势、作品分布、视频明细与指定维度分解。"
        else:
            # Round 2+: True observation-driven drilldown & hypothesis verification!
            sig_types = {str(s.get("type") or "") for s in signals}
            executed_actions = {str(s.get("action") or "") for s in (state.get("executed_steps") or [])}

            # 1) Counterfactual worst-N exclusion verification if requested!
            if exclude_worst_n > 0 and ranked_videos and not exclude_ids:
                worst_ids = [
                    str(v["video_id"])
                    for v in sorted(ranked_videos, key=lambda x: float(x.get("primary_value") or 0.0))[
                        :exclude_worst_n
                    ]
                    if v.get("video_id")
                ]
                if worst_ids:
                    steps.append(
                        {
                            "id": f"da_r{plan_round}_excl_worst",
                            "action": "query_metrics",
                            "params": {
                                **base_params,
                                "metrics": metrics[:4],
                                "exclude_video_ids": worst_ids,
                                "comparison": {"type": "previous_period"},
                            },
                            "depends_on": [],
                        }
                    )

            # 2) Verify which category/duration/video drove metric shift
            if sig_types & {"volume_shift", "ratio_shift", "period_divergence"} and v_cnt >= 2:
                shift_metric = next(
                    (
                        str(s.get("metric"))
                        for s in signals
                        if s.get("type") in {"period_divergence", "ratio_shift", "volume_shift"}
                        and s.get("metric")
                    ),
                    primary_m,
                )
                for dim in ("category", "video", "duration_bucket"):
                    if dim != contrib_dim:
                        steps.append(
                            {
                                "id": f"da_r{plan_round}_contrib_{dim}",
                                "action": "analyze_contribution",
                                "params": {**base_params, "metric": shift_metric, "dimension": dim},
                                "depends_on": [],
                            }
                        )
                        if len(steps) >= 3:
                            break

            # 3) Outlier dominance counterfactual test
            if "outlier_skew" in sig_types and not exclude_ids and "calculate_what_if" not in executed_actions:
                steps.append(
                    {
                        "id": f"da_r{plan_round}_whatif_outlier",
                        "action": "calculate_what_if",
                        "params": {
                            **base_params,
                            "scenario_type": "exclude_outlier_impact",
                            "metrics": metrics[:4],
                        },
                        "depends_on": [],
                    }
                )

            # 4) Time-series anomaly verification
            if "detect_anomalies" not in executed_actions:
                steps.append(
                    {
                        "id": f"da_r{plan_round}_anom",
                        "action": "detect_anomalies",
                        "params": {**base_params, "metric": primary_m, "dimension": "date"},
                        "depends_on": [],
                    }
                )

            # 5) Similar high-performing peer videos when helpful for growth/content strategy
            if (
                (include_similar or "增长" in objective or "选题" in objective or "优质" in objective)
                and "find_similar_videos" not in executed_actions
                and ctx.data_source == "kuairec_real"
                and ranked_videos
            ):
                top_vid = str(ranked_videos[0].get("video_id") or "")
                if top_vid:
                    steps.append(
                        {
                            "id": f"da_r{plan_round}_similar",
                            "action": "find_similar_videos",
                            "params": {
                                "video_id": top_vid,
                                "top_k": 8,
                                "target_metric": primary_m,
                            },
                            "depends_on": [],
                        }
                    )

            # 6) Category breakdown if not yet run
            if "analyze_content_categories" not in executed_actions and v_cnt >= 2 and not steps:
                steps.append(
                    {
                        "id": f"da_r{plan_round}_cats",
                        "action": "analyze_content_categories",
                        "params": {**base_params, "dimension": "category", "metrics": metrics[:4]},
                        "depends_on": [],
                    }
                )

            rationale = f"第 {plan_round} 轮假设验证：基于前轮异常/偏斜/变化信号追加下钻归因、反事实检验与同类对照。"

    fresh_steps = [st for st in steps if _fp(st["action"], st["params"]) not in executed_fps]
    remaining_budget = max(0, int(state.get("max_steps") or 8) - int(state.get("steps_executed") or 0))
    fresh_steps = fresh_steps[:remaining_budget]

    plan_doc = {
        "objective": objective,
        "agent": "data_agent",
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
        name="data_agent.plan_iteration",
        start_ms=start_ms,
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        attributes={"agent_name": "data_agent", "round": plan_round, "steps": len(fresh_steps)},
    )
    emit_stream_event(runtime.stream_writer, "analysis_plan", plan_doc)
    return {
        "plan_history": history,
        "pending_steps": fresh_steps,
        "plan_rounds": plan_round,
        "tokens_used": tokens_used,
    }


async def execute_analysis_wave_node(
    state: DataAgentState,
    runtime: Runtime[StudioRuntimeContext],
) -> dict[str, Any]:
    """Step 3: Execute ready plan steps concurrently in dependency waves under db_lock & cancellation."""
    ctx = runtime.context
    if ctx.cancel_event is not None and ctx.cancel_event.is_set():
        raise asyncio.CancelledError("Data Agent cancelled.")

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
    tools_used = list(state.get("tools_used") or [])
    ranked_videos = list(state.get("ranked_video_ids") or [])
    primary_m = (state.get("target_metrics") or ["plays"])[0]
    existing_chart_ids = set(state.get("existing_chart_ids") or []) | {
        str(c.get("chart_id") or "") for c in charts if c.get("chart_id")
    }
    seq_cursor = int(state.get("evidence_seq_start") or 1) + len(evidences)
    steps_executed = int(state.get("steps_executed") or 0)
    max_steps = int(state.get("max_steps") or 8)
    new_gain = 0
    wave_lock = ctx.db_lock if ctx.db_lock is not None else threading.RLock()

    def _run_one(
        step: dict[str, Any], ev_seq: int
    ) -> tuple[dict[str, Any], dict[str, Any] | None, DataEvidence | None, list[dict[str, Any]], str | None]:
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
                attributes={"agent_name": "data_agent"},
            )

    done_ids = {str(s["id"]) for s in executed_steps}
    remaining = list(pending)
    while remaining and steps_executed < max_steps:
        if ctx.cancel_event is not None and ctx.cancel_event.is_set():
            raise asyncio.CancelledError("Data Agent cancelled.")
        ready = [s for s in remaining if all(dep in done_ids for dep in (s.get("depends_on") or []))]
        if not ready:
            ready = [remaining[0]]
        wave = ready[: max(1, min(len(ready), max_steps - steps_executed))]
        wave_ids = {s["id"] for s in wave}
        remaining = [s for s in remaining if s["id"] not in wave_ids]

        tasks = []
        for idx, st in enumerate(wave):
            emit_stream_event(
                runtime.stream_writer,
                "analysis_step",
                {"step_id": st["id"], "agent": "data_agent", "action": st["action"], "status": "running"},
            )
            tasks.append(asyncio.to_thread(_run_one, st, seq_cursor + idx))
        results = await asyncio.gather(*tasks)

        for st, payload, ev, ch_list, err in results:
            fp = _fp(st["action"], st["params"])
            if fp not in executed_fps:
                executed_fps.append(fp)
            if st["action"] not in tools_used:
                tools_used.append(st["action"])
            steps_executed += 1
            done_ids.add(str(st["id"]))
            if err is not None:
                executed_steps.append(
                    {"id": st["id"], "action": st["action"], "status": "error", "error": err}
                )
                emit_stream_event(
                    runtime.stream_writer,
                    "analysis_step",
                    {"step_id": st["id"], "agent": "data_agent", "action": st["action"], "status": "error"},
                )
                continue

            ev_id: str | None = None
            if ev is not None:
                ev_id = f"E{seq_cursor}"
                evidences.append({**ev.to_dict(), "evidence_id": ev_id})
                seq_cursor += 1
                new_gain += 1

            step_outputs[str(st["id"])] = {
                "action": st["action"],
                "evidence_id": ev_id,
                "payload": payload,
            }

            # Capture ranked videos for follow-up turns ("排除表现最差的三条视频")
            if st["action"] == "query_metrics" and isinstance(payload, dict):
                rows = payload.get("rows") or []
                if rows and any("video_id" in r or "video" in r for r in rows if isinstance(r, dict)):
                    extracted = []
                    for r in rows:
                        if not isinstance(r, dict):
                            continue
                        vid = str(r.get("video_id") or r.get("video") or "").strip()
                        if vid:
                            extracted.append(
                                {
                                    "video_id": vid,
                                    "primary_metric": primary_m,
                                    "primary_value": r.get(primary_m),
                                    "category": r.get("category") or r.get("first_level_category_name"),
                                }
                            )
                    if extracted:
                        ranked_videos = extracted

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
                {
                    "step_id": st["id"],
                    "agent": "data_agent",
                    "action": st["action"],
                    "status": "done",
                    "evidence_id": ev_id,
                },
            )

    return {
        "pending_steps": [],
        "executed_steps": executed_steps,
        "step_outputs": step_outputs,
        "executed_fingerprints": executed_fps,
        "new_data_evidences": evidences,
        "new_charts": charts,
        "ranked_video_ids": ranked_videos,
        "steps_executed": steps_executed,
        "last_step_gain": new_gain,
        "tools_used": tools_used,
    }


def observe_and_verify_hypotheses_node(
    state: DataAgentState,
    runtime: Runtime[StudioRuntimeContext],
) -> dict[str, Any]:
    """Step 4: Observe intermediate outputs, detect anomalies/shifts, and evaluate structured hypotheses."""
    ctx = runtime.context
    step_outputs = dict(state.get("step_outputs") or {})
    signals: list[dict[str, Any]] = []
    gaps = list(state.get("data_gaps") or [])
    hyps: list[dict[str, Any]] = []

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
                        "summary": f"播放量环比 {p_chg:+.1f}% 与每千播涨粉环比 {f_chg:+.1f}% 呈反向背离。",
                    }
                )
            for mid, info in mc.items():
                dp = info.get("delta_pct")
                dpp = info.get("delta_pp")
                if dp is not None and abs(float(dp)) >= 12.0:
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
                        "step_id": sid,
                        "evidence_id": ev_id,
                        "summary": f"头部集中度高（Top1 占比 {dist.get('top1_concentration_pct')}%），均值易受个别视频影响。",
                    }
                )

        elif act == "analyze_contribution":
            ca = p.get("contribution_analysis") or {}
            dim = ca.get("dimension")
            metric = ca.get("metric")
            if ca.get("simpson_paradox_detected"):
                signals.append(
                    {
                        "type": "simpson_paradox",
                        "metric": metric,
                        "dimension": dim,
                        "step_id": sid,
                        "evidence_id": ev_id,
                        "summary": f"检测到辛普森悖论：整体 {metric} 与多数 {dim} 组内效率变动反向。",
                    }
                )
            flags = set(ca.get("structural_flags") or [])
            if ca.get("method") == "kitagawa_bennet_mix_rate":
                if "mix_shift_dominated" in flags or "simpson_paradox_detected" in flags:
                    h_status = "supported"
                    desc = f"按 {dim} 拆解，结构权重变化（Mix）主导整体 {metric} 变动。"
                elif "within_group_rate_dominated" in flags:
                    h_status = "contradicted"
                    desc = f"按 {dim} 拆解，各分组自身效率（Rate）变化为主要驱动，非单纯结构偏移。"
                else:
                    h_status = "inconclusive"
                    desc = f"按 {dim} 拆解，结构与组内效率贡献接近或波动较小。"
                hyps.append(
                    {
                        "id": f"H_mix_{dim}_{sid}",
                        "statement": f"整体 {metric} 变动主要由 {dim} 流量结构偏移驱动",
                        "status": h_status,
                        "evidence_ids": [ev_id] if ev_id else [],
                        "summary": desc,
                        "limitation": "Kitagawa-Bennet 为数学恒等分解，不等同推荐算法因果证明。",
                    }
                )
            elif ca.get("contributors"):
                top_c = ca["contributors"][0]
                hyps.append(
                    {
                        "id": f"H_driver_{dim}_{sid}",
                        "statement": f"特定 {dim} 分组（{top_c.get('group')}）是 {metric} 变动的首要贡献项",
                        "status": "supported" if abs(float(top_c.get("contribution_share_pct") or 0.0)) >= 35.0 else "inconclusive",
                        "evidence_ids": [ev_id] if ev_id else [],
                        "summary": f"{dim}={top_c.get('group')} 贡献绝对变动 {top_c.get('delta')}（占比 {top_c.get('contribution_share_pct')}%）。",
                        "limitation": "加法贡献反映已观测到的数学拆分，不直接证明内容质量或算法单一因果。",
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

    # Outlier dominance hypothesis
    excl_rec = next(
        (
            r
            for r in step_outputs.values()
            if r.get("action") == "calculate_what_if"
            and (r.get("payload") or {}).get("scenario_type") == "exclude_outlier_impact"
        ),
        None,
    )
    skew_sig = next((s for s in signals if s.get("type") == "outlier_skew"), None)
    if excl_rec is not None:
        mc = (excl_rec.get("payload") or {}).get("metric_comparison") or {}
        plays_dp = (mc.get("plays") or {}).get("delta_pct")
        hyps.append(
            {
                "id": "H_outlier_dominance",
                "statement": "整体指标显著受个别头部作品拉动",
                "status": "supported" if (plays_dp is not None and abs(float(plays_dp)) >= 25.0) else "contradicted",
                "evidence_ids": [x for x in [skew_sig.get("evidence_id") if skew_sig else None, excl_rec.get("evidence_id")] if x],
                "summary": f"剔除头部作品后播放量重算变化 {plays_dp}%。",
                "limitation": "属于排除单品后的机械重算（反事实敏感性），不含推荐系统联动变化。",
            }
        )
    elif skew_sig is not None:
        hyps.append(
            {
                "id": "H_outlier_dominance",
                "statement": "整体均值受个别高播放单品显著拉动",
                "status": "inconclusive",
                "evidence_ids": [x for x in [skew_sig.get("evidence_id")] if x],
                "summary": str(skew_sig.get("summary") or ""),
                "limitation": "尚待剔除单品重算量化影响。",
            }
        )

    if ctx.data_source == "kuairec_real":
        hyps.append(
            {
                "id": "H_traffic_channel_shift",
                "statement": "推荐流/搜索/关注页分渠道流量结构或推荐算法变动导致波动",
                "status": "unavailable",
                "evidence_ids": [],
                "summary": "KuaiRec 公开数据集不含分渠道流量来源与推荐算法内部日志，该假设无法通过当前数据验证。",
                "limitation": "需接入分渠道曝光/点击与逐秒留存数据方可验证。",
            }
        )

    # Decide continue vs finish
    plan_rounds = int(state.get("plan_rounds") or 0)
    max_rounds = int(state.get("max_plan_rounds") or 3)
    steps_exec = int(state.get("steps_executed") or 0)
    max_steps = int(state.get("max_steps") or 8)
    last_gain = int(state.get("last_step_gain") or 0)
    no_gain = (int(state.get("consecutive_no_gain") or 0) + 1) if last_gain == 0 else 0

    next_action = "synthesize"
    stop_reason = "sufficient_evidence"
    if steps_exec >= max_steps or plan_rounds >= max_rounds:
        stop_reason = "budget_reached"
    elif no_gain >= 1 and plan_rounds >= 2:
        stop_reason = "no_new_evidence_gain"
    else:
        needs_more = (
            (plan_rounds == 1 and bool(state.get("exclude_worst_n")) and not state.get("exclude_video_ids"))
            or (plan_rounds == 1 and bool(state.get("include_similar_videos")))
            or any(
                s.get("type") in {"period_divergence", "ratio_shift", "volume_shift", "outlier_skew"}
                for s in signals
            )
            or any(h.get("status") == "inconclusive" for h in hyps)
        )
        if needs_more and plan_rounds < max_rounds and steps_exec < max_steps:
            next_action = "plan"
            stop_reason = ""

    emit_stream_event(
        runtime.stream_writer,
        "hypotheses_update",
        {"agent": "data_agent", "count": len(hyps), "hypotheses": hyps},
    )
    return {
        "anomaly_signals": signals,
        "hypotheses": hyps,
        "data_gaps": gaps,
        "consecutive_no_gain": no_gain,
        "next_action": next_action,
        "stop_reason": stop_reason,
    }


def _distill_finding_summary(operator: str, raw_summary: dict[str, Any] | None) -> dict[str, Any]:
    """Strip repeated metadata/coverage/caveat blobs so Supervisor gets crisp grounded numbers."""
    if not isinstance(raw_summary, dict):
        return {}
    out: dict[str, Any] = {}
    if raw_summary.get("totals"):
        out["totals"] = raw_summary["totals"]
    if raw_summary.get("excluded_video_ids"):
        out["excluded_video_ids"] = raw_summary["excluded_video_ids"]
    if operator == "compare_periods":
        if raw_summary.get("comparison"):
            out["comparison"] = raw_summary["comparison"]
    elif operator == "analyze_trend":
        if raw_summary.get("trend_summaries"):
            out["trend_summaries"] = raw_summary["trend_summaries"]
    elif operator == "analyze_distribution":
        dist = raw_summary.get("distribution")
        if isinstance(dist, dict):
            compact_dist = {
                k: v
                for k, v in dist.items()
                if k not in {"values", "all_rows", "raw_items"}
            }
            for list_key in ("top_items", "bottom_items", "outliers"):
                if isinstance(compact_dist.get(list_key), list):
                    compact_dist[list_key] = compact_dist[list_key][:4]
            out["distribution"] = compact_dist
    elif operator == "analyze_contribution":
        ca = raw_summary.get("contribution_analysis")
        if isinstance(ca, dict):
            compact_ca = {k: v for k, v in ca.items() if k not in {"all_items", "raw_rows"}}
            for list_key in ("items", "top_contributors", "top_negative", "top_positive", "contributors"):
                if isinstance(compact_ca.get(list_key), list):
                    compact_ca[list_key] = compact_ca[list_key][:8]
            out["contribution_analysis"] = compact_ca
    elif operator == "detect_anomalies":
        ad = raw_summary.get("anomaly_detection")
        if isinstance(ad, dict):
            compact_ad = {k: v for k, v in ad.items() if k != "all_points"}
            if isinstance(compact_ad.get("anomalies"), list):
                compact_ad["anomalies"] = compact_ad["anomalies"][:5]
            out["anomaly_detection"] = compact_ad
    elif operator == "find_similar_videos":
        for k in ("reference_video", "comparable_baseline", "retrieval_method", "query_text"):
            if raw_summary.get(k) is not None:
                out[k] = raw_summary[k]
        sims = raw_summary.get("similar_videos") or raw_summary.get("results") or raw_summary.get("rows")
        if isinstance(sims, list):
            out["similar_videos"] = sims[:4]
    elif operator == "calculate_what_if":
        for k in ("scenario_type", "assumptions", "baseline", "projected", "delta", "what_if", "summary_text"):
            if raw_summary.get(k) is not None:
                out[k] = raw_summary[k]
    else:
        if raw_summary.get("comparison"):
            out["comparison"] = raw_summary["comparison"]
        if isinstance(raw_summary.get("rows"), list) and raw_summary["rows"]:
            out["rows"] = [
                {
                    k: v
                    for k, v in row.items()
                    if k not in {"author_id", "sample_daily_rows", "sample_videos"}
                }
                if isinstance(row, dict)
                else row
                for row in raw_summary["rows"][:5]
            ]
    if not out and isinstance(raw_summary.get("rows"), list):
        out["rows"] = raw_summary["rows"][:4]
    return out


def synthesize_data_result_node(
    state: DataAgentState,
    runtime: Runtime[StudioRuntimeContext],
) -> dict[str, Any]:
    """Step 5: Package compact grounded Data Agent findings, UnifiedEvidences, charts, and AgentResult."""
    ctx = runtime.context
    router, _qb, _eng = _ensure_engine(ctx)
    creator_ctx = _resolve_creator_ctx(ctx, router)
    task_raw = dict(state.get("task") or {})
    task_id = str(task_raw.get("task_id") or f"da_{uuid.uuid4().hex[:8]}")

    evidences = list(state.get("new_data_evidences") or [])
    hyps = list(state.get("hypotheses") or [])
    signals = list(state.get("anomaly_signals") or [])
    gaps = list(dict.fromkeys(state.get("data_gaps") or []))
    plan_hist = list(state.get("plan_history") or [])
    charts = list(state.get("new_charts") or [])
    ranked_videos = list(state.get("ranked_video_ids") or [])

    findings: list[dict[str, Any]] = []
    unified_evidences: list[dict[str, Any]] = []
    evidence_ids: list[str] = []

    for ev in evidences:
        eid = str(ev.get("evidence_id") or "")
        if not eid:
            continue
        evidence_ids.append(eid)
        op_name = str(ev.get("operator") or "query_metrics")
        distilled = _distill_finding_summary(op_name, ev.get("summary"))
        findings.append(
            {
                "evidence_id": eid,
                "operator": op_name,
                "time_range": ev.get("time_range"),
                "sample_size": ev.get("sample_size"),
                "summary": distilled,
            }
        )
        source_type: Literal["video_retrieval", "data_query"] = (
            "video_retrieval" if op_name == "find_similar_videos" else "data_query"
        )
        unified_evidences.append(
            UnifiedEvidence(
                evidence_id=eid,
                source_type=source_type,
                source_agent="data_agent",
                source_tool=op_name,
                source_reference=f"{ev.get('data_source')}:{ev.get('query_id')}",
                content=json.dumps(distilled, ensure_ascii=False)[:800],
                query_parameters={
                    "dimensions": ev.get("dimensions") or [],
                    "filters": ev.get("filters") or [],
                    "calculation_method": ev.get("calculation_method"),
                },
                time_range=dict(ev.get("time_range") or {}),
                applicability={
                    "creator_id": ctx.creator_id,
                    "data_source": ev.get("data_source"),
                    "data_version": ev.get("data_version"),
                    "sample_size": ev.get("sample_size"),
                },
            ).to_dict()
        )

    updated_ac = _merge_analysis_context(
        dict(state.get("analysis_context") or {}),
        creator_ctx=creator_ctx,
        args={
            "metrics": state.get("target_metrics"),
            "dimensions": state.get("dimensions"),
            "time_range": state.get("time_range"),
            "filters": state.get("filters"),
            "exclude_video_ids": state.get("exclude_video_ids"),
            "scope": state.get("scope"),
        },
        new_evidences=evidences,
    )
    if ranked_videos:
        updated_ac["ranked_video_ids"] = ranked_videos[:12]

    # Build concise factual summary + clear post-delegation guidance to avoid redundant re-queries
    summary_parts = [
        f"Data Agent 完成 {len(plan_hist)} 轮自主探索（共执行 {int(state.get('steps_executed') or 0)} 步分析，生成 {len(evidences)} 条可追溯数据证据 {evidence_ids} 与 {len(charts)} 张图表，数据源={creator_ctx.data_source}，参考日期={creator_ctx.reference_date}）。"
    ]
    if signals:
        summary_parts.append(
            "关键观测信号："
            + "；".join(str(s.get("summary") or "") for s in signals[:4] if s.get("summary"))
        )
    if hyps:
        h_brief = "；".join(f"[{h['status']}] {h['statement']}（{h['summary']}）" for h in hyps[:4])
        summary_parts.append("假设检验：" + h_brief)
    if gaps:
        summary_parts.append("数据范围与限制：" + "；".join(gaps[:3]))
    if evidences:
        summary_parts.append(
            "后续建议：以上证据已覆盖周期对比、趋势、分布、多维贡献度拆解与异常验证，请直接整合这些证据并调用 submit_assistant_answer 输出结论（除非存在未覆盖的新筛选/排除条件，无需重复调用相同分析算子）。"
        )

    updated_ac["last_findings_summary"] = " ".join(summary_parts)[:600]

    cov_raw = state.get("data_coverage") or {}
    compact_cov = {
        k: cov_raw[k]
        for k in ("data_source", "reference_date", "date_range", "video_count", "missing_days_count")
        if k in cov_raw
    }

    verified_nums = sorted(extract_integers(json.dumps(findings, ensure_ascii=False)))
    status: Literal["completed", "partial"] = "completed" if evidences else "partial"
    handoffs = tuple(HandoffRequest.from_dict(h) for h in (state.get("handoff_requests") or []))
    agent_res = AgentResult(
        task_id=task_id,
        agent_name="data_agent",
        status=status,
        summary="\n".join(summary_parts),
        findings=tuple(findings),
        evidence_ids=tuple(evidence_ids),
        artifacts={
            "data_evidences": evidences,
            "charts": charts,
            "chart_ids": [str(c.get("chart_id") or "") for c in charts if c.get("chart_id")],
            "hypotheses": hyps,
            "analysis_plans": plan_hist,
            "anomaly_signals": signals,
            "data_gaps": gaps,
            "coverage_summary": compact_cov,
            "updated_analysis_context": updated_ac,
            "verified_numbers": verified_nums,
            "unified_evidences": unified_evidences,
            "stop_reason": state.get("stop_reason") or "completed",
        },
        limitations=tuple(gaps),
        followup_requests=handoffs,
        steps_executed=int(state.get("steps_executed") or 0),
        tokens_used=int(state.get("tokens_used") or 0),
        tools_used=tuple(state.get("tools_used") or ()),
    )
    return {
        "updated_analysis_context": updated_ac,
        "agent_result": agent_res.to_dict(),
    }


def _route_after_coverage(
    state: DataAgentState,
) -> Literal["plan_analysis_iteration", "synthesize_data_result"]:
    if state.get("next_action") == "synthesize":
        return "synthesize_data_result"
    return "plan_analysis_iteration"


def _route_after_plan(
    state: DataAgentState,
) -> Literal["execute_analysis_wave", "synthesize_data_result"]:
    if state.get("pending_steps"):
        return "execute_analysis_wave"
    return "synthesize_data_result"


def _route_after_observe(
    state: DataAgentState,
) -> Literal["plan_analysis_iteration", "synthesize_data_result"]:
    if state.get("next_action") == "plan":
        return "plan_analysis_iteration"
    return "synthesize_data_result"


def build_data_agent_graph() -> Any:
    """Compile the standalone Data Agent LangGraph StateGraph."""
    builder = StateGraph(DataAgentState, context_schema=StudioRuntimeContext)
    builder.add_node("understand_and_check_coverage", understand_and_check_coverage_node)
    builder.add_node("plan_analysis_iteration", plan_analysis_iteration_node)
    builder.add_node("execute_analysis_wave", execute_analysis_wave_node)
    builder.add_node("observe_and_verify_hypotheses", observe_and_verify_hypotheses_node)
    builder.add_node("synthesize_data_result", synthesize_data_result_node)

    builder.add_edge(START, "understand_and_check_coverage")
    builder.add_conditional_edges(
        "understand_and_check_coverage",
        _route_after_coverage,
        {
            "plan_analysis_iteration": "plan_analysis_iteration",
            "synthesize_data_result": "synthesize_data_result",
        },
    )
    builder.add_conditional_edges(
        "plan_analysis_iteration",
        _route_after_plan,
        {
            "execute_analysis_wave": "execute_analysis_wave",
            "synthesize_data_result": "synthesize_data_result",
        },
    )
    builder.add_edge("execute_analysis_wave", "observe_and_verify_hypotheses")
    builder.add_conditional_edges(
        "observe_and_verify_hypotheses",
        _route_after_observe,
        {
            "plan_analysis_iteration": "plan_analysis_iteration",
            "synthesize_data_result": "synthesize_data_result",
        },
    )
    builder.add_edge("synthesize_data_result", END)
    return builder.compile(name="creator_ops_data_agent")


@lru_cache(maxsize=1)
def get_data_agent_graph() -> Any:
    return build_data_agent_graph()


async def run_data_agent_task(
    task: AgentTask,
    ctx: StudioRuntimeContext,
    shared_snapshot: dict[str, Any],
) -> AgentResult:
    """Execute a Data Agent task with independent local state, timeout, and structured AgentResult."""
    t0 = time.perf_counter()
    start_ms = time.time_ns() // 1_000_000
    existing_evs = list(shared_snapshot.get("data_evidences") or [])
    existing_charts = list(shared_snapshot.get("charts") or [])
    init_state: dict[str, Any] = {
        "task": task.to_dict(),
        "objective": task.objective,
        "analysis_context": dict(shared_snapshot.get("analysis_context") or {}),
        "evidence_seq_start": int(shared_snapshot.get("evidence_seq_start") or (len(existing_evs) + 1)),
        "existing_chart_ids": [
            str(c.get("chart_id") or "") for c in existing_charts if c.get("chart_id")
        ],
    }
    try:
        out = await asyncio.wait_for(
            get_data_agent_graph().ainvoke(init_state, context=ctx),
            timeout=task.budget.timeout_sec,
        )
        raw = dict(out.get("agent_result") or {})
        dur_ms = (time.perf_counter() - t0) * 1000.0
        res = AgentResult(
            task_id=task.task_id,
            agent_name="data_agent",
            status=raw.get("status", "completed"),
            summary=str(raw.get("summary") or ""),
            findings=tuple(raw.get("findings") or ()),
            evidence_ids=tuple(raw.get("evidence_ids") or ()),
            artifacts=dict(raw.get("artifacts") or {}),
            limitations=tuple(raw.get("limitations") or ()),
            followup_requests=tuple(
                HandoffRequest.from_dict(h) for h in (raw.get("followup_requests") or [])
            ),
            error=raw.get("error"),
            latency_ms=dur_ms,
            steps_executed=int(raw.get("steps_executed") or 0),
            tokens_used=int(raw.get("tokens_used") or 0),
            tools_used=tuple(raw.get("tools_used") or ()),
        )
        ctx.tracer.record(
            kind="agent_exec",
            name="data_agent",
            status="ok" if res.status in {"completed", "partial"} else "error",
            start_ms=start_ms,
            duration_ms=dur_ms,
            attributes={
                "agent_name": "data_agent",
                "task_id": task.task_id,
                "parent_task_id": task.parent_task_id,
                "steps_executed": res.steps_executed,
                "evidence_ids": list(res.evidence_ids),
            },
        )
        return res
    except TimeoutError:
        dur_ms = (time.perf_counter() - t0) * 1000.0
        ctx.tracer.record(
            kind="agent_exec",
            name="data_agent",
            status="timeout",
            start_ms=start_ms,
            duration_ms=dur_ms,
            error="timeout",
            attributes={"agent_name": "data_agent", "task_id": task.task_id},
        )
        return AgentResult(
            task_id=task.task_id,
            agent_name="data_agent",
            status="timeout",
            summary="Data Agent 深度分析超时，请缩小时间范围或减少维度后重试。",
            limitations=("数据分析子任务超时。",),
            error=f"Data Agent timed out after {task.budget.timeout_sec}s.",
            latency_ms=dur_ms,
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        dur_ms = (time.perf_counter() - t0) * 1000.0
        ctx.tracer.record(
            kind="agent_exec",
            name="data_agent",
            status="error",
            start_ms=start_ms,
            duration_ms=dur_ms,
            error=str(exc),
            attributes={"agent_name": "data_agent", "task_id": task.task_id},
        )
        return AgentResult(
            task_id=task.task_id,
            agent_name="data_agent",
            status="failed",
            summary="Data Agent 执行发生异常。",
            limitations=("数据分析子任务失败，请检查指标或时间范围后重试。",),
            error=f"{type(exc).__name__}: {exc}",
            latency_ms=dur_ms,
        )
