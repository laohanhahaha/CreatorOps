"""LangGraph nodes for the compiled Personalized Eligibility Assessment Subgraph."""

from __future__ import annotations

import json
import re
import time
from contextlib import nullcontext
from typing import Any, Literal

from langgraph.runtime import Runtime

from creator_ops.domain import evaluate_eligibility
from creator_ops.retrieval import assess_followers
from creator_ops.state import EligibilitySubgraphState, StudioRuntimeContext


def load_account_and_rule_node(
    state: EligibilitySubgraphState,
    runtime: Runtime[StudioRuntimeContext],
) -> dict[str, Any]:
    """Node 1: Lock authenticated creator from RuntimeContext and validate creator/rule existence."""
    ctx = runtime.context
    requested = str(state.get("requested_creator_id") or "").strip() or ctx.creator_id
    if requested != ctx.creator_id:
        return {
            "error_message": f"Access denied: cannot evaluate eligibility for '{requested}'."
        }

    lock_cm = ctx.db_lock if ctx.db_lock is not None else nullcontext()
    with lock_cm:
        profile = ctx.repo.get_creator_profile(ctx.creator_id)
    if profile is None:
        return {"error_message": f"Creator '{ctx.creator_id}' not found."}
    return {"profile": profile, "error_message": None}


def compute_eligibility_metrics_node(
    state: EligibilitySubgraphState,
    runtime: Runtime[StudioRuntimeContext],
) -> dict[str, Any]:
    """Node 2: Execute deterministic Python+SQL rule engine and rolling-window computation."""
    t0 = time.perf_counter()
    start_ms = time.time_ns() // 1_000_000
    ctx = runtime.context
    rule_id = str(state.get("rule_id") or "creator_incentive_v2").strip()
    lock_cm = ctx.db_lock if ctx.db_lock is not None else nullcontext()
    try:
        with lock_cm:
            assessment = evaluate_eligibility(
                ctx.repo,
                ctx.creator_id,
                rule_id=rule_id,
                as_of_date=ctx.as_of_date,
            )
    except KeyError as exc:
        return {"error_message": str(exc)}

    data = assessment.to_dict()
    verified = sorted(assessment.verified_integers())
    ctx.tracer.record(
        kind="node_exec",
        name="eligibility.compute_metrics",
        start_ms=start_ms,
        duration_ms=(time.perf_counter() - t0) * 1000.0,
    )
    return {
        "assessment": data,
        "verified_numbers": verified,
        "error_message": None,
    }


def check_hypothetical_premises_node(
    state: EligibilitySubgraphState,
    runtime: Runtime[StudioRuntimeContext],
) -> dict[str, Any]:
    """Node 3: Evaluate user-supplied hypothetical thresholds without mutating real profile data."""
    del runtime
    data = dict(state.get("assessment") or {})
    question = str(state.get("question") or "")
    verified = set(state.get("verified_numbers") or [])
    premise = assess_followers(question, data)
    if premise is not None:
        data["hypothetical_follower_check"] = premise.explain()
        verified.add(premise.value)
        if premise.gap is not None:
            verified.add(premise.gap)
    return {
        "assessment": data,
        "verified_numbers": sorted(verified),
    }


def _account_summary(data: dict[str, Any]) -> str:
    """Render only measured facts. Keep each assertion scoped to one metric and window."""
    status = "已满足" if data["overall_eligible"] else "未满足"
    sentences = [f"截至{data['as_of_date']}，当前账号{status}{data['program_name']}准入条件。"]
    labels = {
        "follower_count": "当前粉丝数",
        "rolling_30d_valid_views": "近30天有效播放量",
        "rolling_30d_original_uploads": "近30天公开原创投稿",
        "active_high_violations_90d": "近90天有效严重违规",
    }
    for criterion in data["criteria"]:
        metric = criterion["metric"]
        if metric == "is_real_name_verified":
            sentences.append("已完成实名认证。" if criterion["actual"] else "未完成实名认证。")
        elif metric == "account_status":
            sentences.append("账号状态正常。" if criterion["passed"] else "账号状态不符合要求。")
        elif metric in labels:
            unit = criterion["unit"]
            line = f"{labels[metric]}为{criterion['actual']:,}{unit}"
            if not criterion["passed"] and criterion["op"] == ">=" and criterion.get("gap"):
                line += f"，还差{criterion['gap']:,}{unit}"
            elif not criterion["passed"]:
                line += "，未达标"
            sentences.append(line + "。")
    if any(c["metric"] == "rolling_30d_valid_views" for c in data["criteria"]):
        sentences.append(f"未来3天将滚出有效播放{data['expiring_views_next_3d']:,}次。")
    return "\n".join(sentences)


def current_account_submission(
    question: str, assessments: list[dict[str, Any]], ctx: StudioRuntimeContext
) -> dict[str, Any] | None:
    """Offer a measured summary for a single, unambiguous current-account eligibility task."""
    if not assessments or ctx.data_source != "platform_simulated":
        return None
    programs = {"创作激励": "creator_incentive_v2", "商单": "brand_collab_v1"}
    requested = [rule for name, rule in programs.items() if name in question]
    if len(requested) != 1 or not re.search(r"我|本人|当前账号", question):
        return None
    if not re.search(r"满足|准入|资格|达标|差多少|还差|缺口|能否开通", question):
        return None
    if any(n not in {"30", "90", "3"} for n in re.findall(r"(\d+)\s*(?:天|日)", question)):
        return None
    # A summary cannot settle hypothetical, other-account, policy, or diagnostic subquestions.
    if re.search(
        r"假设|假如|如果(?![^，。？]{0,6}不够)|若|预计|预估|测算|多久|什么时候|何时|"
        r"补发|打款|申诉|入口|流程|步骤|规则|条款|门槛|引用|如何|怎么|为什么|建议|趋势|分析|"
        r"别人|对方|其他账号|cr_|kr_author_|\d{4}[-年]|上月|昨天|过去|再涨|增加|增长|新增",
        question,
        re.I,
    ):
        return None
    if any(
        a.get("rule_id") != requested[0]
        or a.get("creator_id") != ctx.creator_id
        or a.get("as_of_date") != ctx.as_of_date
        or a.get("rule_status") != "current"
        or a.get("hypothetical_follower_check")
        or not a.get("criteria")
        for a in assessments
    ):
        return None
    return {
        "intent": "goal_assessment",
        "answer_markdown": _account_summary(assessments[-1]),
        "rule_ids": requested,
    }


def package_eligibility_output_node(
    state: EligibilitySubgraphState,
    runtime: Runtime[StudioRuntimeContext],
) -> dict[str, Any]:
    """Node 4: Emit structured JSON evidence and telemetry details back to Main Graph."""
    del runtime
    if err := state.get("error_message"):
        return {
            "tool_output_text": str(err),
            "tool_details": {"op": "evaluate_eligibility", "error": True},
        }
    data = dict(state.get("assessment") or {})
    if data.get("criteria") and data.get("rule_status") == "current":
        data["account_summary"] = _account_summary(data)
    return {
        "tool_output_text": json.dumps(data, ensure_ascii=False, separators=(",", ":")),
        "tool_details": {
            "op": "evaluate_eligibility",
            "rule_id": data.get("rule_id"),
            "overall_eligible": data.get("overall_eligible"),
            "passed_count": data.get("passed_count"),
            "total_count": data.get("total_count"),
        },
    }


def route_after_load(
    state: EligibilitySubgraphState,
) -> Literal["compute_eligibility_metrics", "package_eligibility_output"]:
    if state.get("error_message"):
        return "package_eligibility_output"
    return "compute_eligibility_metrics"


def route_after_compute(
    state: EligibilitySubgraphState,
) -> Literal["check_hypothetical_premises", "package_eligibility_output"]:
    if state.get("error_message"):
        return "package_eligibility_output"
    return "check_hypothetical_premises"
