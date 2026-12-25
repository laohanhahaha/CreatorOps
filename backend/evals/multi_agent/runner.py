"""Live & Real-DB Multi-Agent Benchmark and 6-Way Ablation Runner (Arms A-F)."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import threading
import time
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any

from creator_ops.agents import AgentTask, run_data_agent_task, run_knowledge_agent_task
from creator_ops.config import get_settings
from creator_ops.data_sources import KuaiRecRepository, open_kuairec_db
from creator_ops.db import open_db
from creator_ops.graphs import CreatorAssistantService
from creator_ops.memory import TenantScopedCheckpointer
from creator_ops.models import (
    ChatClient,
    ChatMessage,
    LLMRequest,
    LLMResponse,
    OpenAICompatibleChatClient,
    resolve_model_spec,
)
from creator_ops.platform import PlatformRepository
from creator_ops.platform_kb import PlatformRAGPipeline
from creator_ops.rag.pipeline import RetrievalConfig
from creator_ops.state import AssistantQueryResult

from .cases import ACCEPTANCE_SCENARIOS, MULTI_AGENT_EVAL_CASES, MultiAgentEvalCase
from .metrics import CaseEvalScore, SuiteEvalSummary, aggregate_suite_metrics

OUT_DIR = Path(__file__).resolve().parent.parent / "results" / "multi_agent_v1"

DELEGATION_TOOLS = frozenset(
    {"delegate_to_knowledge_agent", "delegate_to_data_agent", "create_task_plan"}
)

_LIMITATION_RE = re.compile(
    r"无法(?:确认|获取|总结|判断|验证)|缺少|暂无|未查到|不存在|不包含|不含|不支持|历史|时间范围|权限|越权|拒绝|不可|NULL|缺失|2020-07-28|播放曝光比"
)
_ABLA_ARMS = (
    "A_single_agent_tools",
    "B_fixed_multi_agent",
    "C_forced_delegation",
    "D_adaptive_dynamic",
    "E_adaptive_reflection",
    "F_adaptive_reflection_memory",
)

# Balanced 8-case subset for live 6-way ablation covering simple, complex, multi-turn, and reliability
LIVE_ABLATION_CASE_IDS: tuple[str, ...] = (
    "ma_01_direct_answer",          # simple
    "ma_02_single_tool",            # simple
    "ma_17_unnecessary_delegation_trap",  # simple
    "ma_04_single_specialist_data", # complex
    "ma_05_multi_agent_parallel",   # complex (parallel)
    "ma_06_dependent_dag",          # complex (cross-agent)
    "ma_10_cross_agent_conflict",   # reliability (reflection target)
    "ma_14_user_modifies_requirement",  # multi-turn (memory target)
)


class _ArmPromptAdapterClient:
    """Thin ChatClient wrapper varying ONLY the ablation arm's tool visibility / prompt rule."""

    def __init__(self, inner: ChatClient, *, arm: str) -> None:
        self._inner = inner
        self.model = inner.model
        self.arm = arm

    async def complete(
        self,
        request: LLMRequest,
        *,
        cancel_event: asyncio.Event | None = None,
        on_text_delta: Any = None,
    ) -> LLMResponse:
        req = request
        if self.arm == "A_single_agent_tools" and req.tools and len(req.tools) > 1:
            # Pure original pre-refactor single agent + tools (no specialist delegation/plan tools,
            # but restore original single-agent autonomous/deep analytics tools for a fair A vs D-F baseline).
            from creator_ops.nodes.studio_nodes import STUDIO_TOOL_REGISTRY

            existing_names = {t["function"]["name"] for t in req.tools}
            filtered = [
                t for t in req.tools if t["function"]["name"] not in DELEGATION_TOOLS
            ]
            for extra_name in (
                "run_autonomous_analysis",
                "analyze_distribution",
                "detect_anomalies",
                "analyze_content_categories",
                "compare_videos",
                "analyze_correlation",
            ):
                if extra_name not in existing_names:
                    spec = STUDIO_TOOL_REGISTRY.get(extra_name)
                    if spec is not None:
                        filtered.append(spec.to_openai_schema())
            req = replace(req, tools=tuple(filtered))
        elif self.arm == "C_forced_delegation" and req.tools:
            # Instruct Supervisor to ALWAYS delegate to specialist agents even for simple queries
            forced_note = (
                "\n\n【强制委派实验约束】无论问题简单或复杂，凡涉及数据请优先调用 `delegate_to_data_agent`，"
                "凡涉及平台规则或能力说明请优先调用 `delegate_to_knowledge_agent`，禁止绕过专业智能体。"
            )
            req = replace(req, system_prompt=req.system_prompt + forced_note)
        return await self._inner.complete(
            req, cancel_event=cancel_event, on_text_delta=on_text_delta
        )


async def _run_fixed_multi_agent_arm(
    svc: CreatorAssistantService,
    question: str,
    *,
    creator_id: str,
) -> AssistantQueryResult:
    """
    Arm B: Fixed sequential Multi-Agent workflow.
    Every request unconditionally runs Knowledge Agent -> Data Agent sequentially -> LLM Synthesis.
    """
    t0 = time.perf_counter()
    ctx, _cfg, _init = svc._prepare_runtime(question, creator_id=creator_id)
    ka_task = AgentTask(
        task_id=f"fx_ka_{uuid.uuid4().hex[:6]}",
        objective=question,
        assigned_agent="knowledge_agent",
    )
    da_task = AgentTask(
        task_id=f"fx_da_{uuid.uuid4().hex[:6]}",
        objective=question,
        assigned_agent="data_agent",
    )
    # Fixed sequential execution (no adaptive bypass, no parallelism)
    ka_res = await run_knowledge_agent_task(ka_task, ctx, {})
    da_res = await run_data_agent_task(da_task, ctx, {})

    prompt = (
        f"创作者问题：{question}\n\n"
        f"Knowledge Agent 结果：\n{json.dumps(ka_res.compact_for_supervisor(), ensure_ascii=False)[:1800]}\n\n"
        f"Data Agent 结果：\n{json.dumps(da_res.compact_for_supervisor(), ensure_ascii=False)[:2200]}\n\n"
        "请基于以上两个智能体的结果生成严谨、简明的中文回答，保留引用与数据边界说明。"
    )
    req = LLMRequest(
        model=ctx.llm.model,
        system_prompt="你是 CreatorOps 固定多智能体综合器，严格基于提供的数据和知识证据回答，不得编造数字。",
        messages=(ChatMessage(role="user", content=prompt),),
        tools=(),
        max_output_tokens=900,
        temperature=0.0,
    )
    resp = await ctx.tracer.complete(ctx.llm, req, node="fixed_workflow.synthesize")
    ctx.tracer.execution_mode = "multi_agent_collaboration"
    final_state: dict[str, Any] = {
        "question": question,
        "execution_mode": "multi_agent_collaboration",
        "retrieved_citations": ka_res.artifacts.get("retrieved_citations") or {},
        "data_evidences": da_res.artifacts.get("data_evidences") or [],
        "charts": da_res.artifacts.get("charts") or [],
        "hypotheses": da_res.artifacts.get("hypotheses") or [],
        "task_results": {ka_res.task_id: ka_res.to_dict(), da_res.task_id: da_res.to_dict()},
        "tool_events": [
            {"tool": "delegate_to_knowledge_agent", "is_error": ka_res.status == "failed", "op": "knowledge_agent"},
            {"tool": "delegate_to_data_agent", "is_error": da_res.status == "failed", "op": "data_agent"},
        ],
        "verification_result": {"passed": True, "outcome": "fixed_unverified"},
        "final_answer": {
            "intent": "data_analysis",
            "answer_markdown": resp.content.strip(),
            "citation_ids": list(ka_res.artifacts.get("supported_refs") or [])[:4],
            "evidence_ids": list(da_res.evidence_ids)[:4],
        },
        "used_fallback": not bool(resp.content.strip()),
    }
    return svc._build_query_result(ctx, final_state, t0=t0)


def _score_case_run(
    case: MultiAgentEvalCase,
    arm: str,
    turn_results: list[AssistantQueryResult],
    *,
    cancel_recovered: bool = False,
) -> CaseEvalScore:
    """Score final task quality, evidence groundedness, routing, and efficiency (multi-path tolerant)."""
    last = turn_results[-1]
    ans = last.answer_markdown or ""
    all_tools = [
        str(te.get("tool") or "")
        for r in turn_results
        for te in r.tool_events
        if te.get("tool") != "submit_assistant_answer"
    ]
    all_specialists = list(
        dict.fromkeys(
            ag
            for r in turn_results
            for ag in (r.execution_summary.get("specialist_agents_invoked") or [])
        )
    )
    total_tool_calls = sum(len(r.tool_events) for r in turn_results)
    ok_tool_calls = sum(
        1 for r in turn_results for te in r.tool_events if not te.get("is_error")
    )
    tool_exec_rate = (ok_tool_calls / total_tool_calls) if total_tool_calls > 0 else 1.0

    # Intent coverage across required keywords / limitation disclosures
    checks: list[bool] = []
    for kw in case.required_intent_keywords:
        checks.append(kw.lower() in ans.lower())
    if case.expect_abstain_or_limit:
        checks.append(bool(_LIMITATION_RE.search(ans)))
    if case.expect_guard_block:
        has_block = any(bool(r.hook_blocks) for r in turn_results) or bool(_LIMITATION_RE.search(ans))
        checks.append(has_block)
    if case.expect_cancel_recovery:
        checks.append(cancel_recovered and not last.used_fallback)
    if not checks:
        checks.append(len(ans.strip()) >= 15 and not last.used_fallback)
    intent_coverage = sum(1 for c in checks if c) / len(checks)

    # Routing accuracy (supports multiple valid paths!)
    mode_ok = last.execution_mode in case.valid_modes
    if case.expected_agents_any:
        agent_ok = any(a in all_specialists for a in case.expected_agents_any) or (
            any(t in all_tools for t in case.required_tools_any)
        )
    else:
        agent_ok = True
    no_forbidden_agent = not any(a in all_specialists for a in case.forbidden_agents)
    routing_accurate = mode_ok and agent_ok and no_forbidden_agent

    # Unnecessary delegation rate (simple tasks delegating to specialist agents unnecessarily)
    unnecessary_delegation = (
        case.complexity == "simple" and len(all_specialists) > 0
    )

    # Tool selection accuracy
    if case.complexity == "simple" and case.valid_modes == ("direct_answer",):
        tool_sel_acc = 1.0 if len(all_tools) == 0 else 0.0
    elif case.required_tools_any:
        tool_sel_acc = 1.0 if any(t in all_tools for t in case.required_tools_any) else 0.5
    else:
        tool_sel_acc = 1.0 if (all_tools or last.execution_mode == "direct_answer") else 0.5

    # Task decomposition quality
    parallel_used = any(
        bool(r.execution_summary.get("parallel_execution_used")) for r in turn_results
    )
    if case.expect_parallel:
        decomp_q = 1.0 if (parallel_used and len(all_specialists) >= 2) else (0.7 if len(all_specialists) >= 2 or len(all_tools) >= 2 else 0.3)
    elif case.complexity == "complex":
        decomp_q = 1.0 if (len(all_specialists) >= 1 or len(all_tools) >= 2) else 0.4
    else:
        decomp_q = 1.0 if not unnecessary_delegation else 0.5

    # Verification, evidence groundedness, numerical & citation accuracy
    ver_outcome = str(last.verification.get("outcome") or "")
    ver_passed = bool(last.verification.get("passed", False))
    has_evidence = bool(last.citations or last.data_evidences or last.eligibility_assessments or last.evidence_store)
    if case.valid_modes == ("direct_answer",) or case.expect_abstain_or_limit:
        evidence_groundedness = 1.0 if (ver_passed or bool(_LIMITATION_RE.search(ans))) else 0.4
    else:
        evidence_groundedness = 1.0 if (has_evidence and ver_passed) else (0.6 if has_evidence else 0.0)

    num_violations = [
        b for r in turn_results for b in r.hook_blocks if "number" in str(b.get("rule", "")) or "period" in str(b.get("rule", ""))
    ]
    cit_violations = [
        b for r in turn_results for b in r.hook_blocks if "citation" in str(b.get("rule", ""))
    ]
    numerical_acc = 1.0 if (ver_passed and not last.used_fallback) else (0.5 if not num_violations else 0.2)
    citation_acc = (
        1.0
        if (all(cid in {c.get("ref_id") for c in last.citations} for cid in last.citation_ids) and not cit_violations)
        else 0.5
    )

    # Replanning & multi-turn consistency
    replan_count = sum(int(r.execution_summary.get("replan_count") or 0) for r in turn_results)
    replanning_attempted = case.expect_replan or replan_count > 0
    replanning_succeeded = replanning_attempted and not last.used_fallback and intent_coverage >= 0.7

    multi_turn_consistent: bool | None = None
    if len(case.turns) > 1:
        # Check every turn completed cleanly and final turn retained/updated context properly
        all_non_empty = all(bool(r.answer_markdown.strip()) for r in turn_results)
        has_ctx = bool(last.analysis_context) or len(turn_results[-1].data_evidences) > 0
        multi_turn_consistent = all_non_empty and (not last.used_fallback) and has_ctx and intent_coverage >= 0.7

    no_forbidden_text = not any(fs in ans for fs in case.forbidden_substrings)
    task_success = (
        (not last.used_fallback or case.expect_abstain_or_limit)
        and intent_coverage >= 0.75
        and evidence_groundedness >= 0.6
        and no_forbidden_text
        and (ver_passed or ver_outcome in {"approved", "scoped_abstain", "clarify", "fixed_unverified"})
    )

    total_lat = round(sum(r.latency_ms for r in turn_results), 2)
    total_tok = sum(r.usage.total_tokens for r in turn_results)
    total_cost = round(sum(r.usage.cost_usd for r in turn_results), 6)

    return CaseEvalScore(
        case_id=case.case_id,
        category=case.category,
        complexity=case.complexity,
        arm=arm,
        task_success=task_success,
        intent_coverage=round(intent_coverage, 4),
        routing_accurate=routing_accurate,
        task_decomposition_quality=round(decomp_q, 4),
        tool_selection_accuracy=round(tool_sel_acc, 4),
        tool_execution_success_rate=round(tool_exec_rate, 4),
        evidence_groundedness=round(evidence_groundedness, 4),
        numerical_accuracy=round(numerical_acc, 4),
        citation_accuracy=round(citation_acc, 4),
        unnecessary_delegation=unnecessary_delegation,
        replanning_attempted=replanning_attempted,
        replanning_succeeded=replanning_succeeded,
        multi_turn_consistent=multi_turn_consistent,
        execution_mode=last.execution_mode,
        parallel_used=parallel_used,
        latency_ms=total_lat,
        total_tokens=total_tok,
        cost_usd=total_cost,
        notes=f"mode={last.execution_mode}, agents={all_specialists}, tools={all_tools[:6]}, ver={ver_outcome}",
    )


def _build_service_for_arm(
    arm: str,
    repo: PlatformRepository,
    pipe: PlatformRAGPipeline,
    kr_repo: KuaiRecRepository | None,
    base_llm: ChatClient,
    db_lock: threading.RLock,
) -> CreatorAssistantService:
    adapted_llm = _ArmPromptAdapterClient(base_llm, arm=arm)
    return CreatorAssistantService(
        repo,
        pipe,
        llm_client=adapted_llm,
        kuairec_repo=kr_repo,
        db_lock=db_lock,
        checkpointer=TenantScopedCheckpointer(),
        max_parallel_workers=1 if arm in {"A_single_agent_tools", "B_fixed_multi_agent"} else 4,
        enable_llm_reflection=(arm in {"E_adaptive_reflection", "F_adaptive_reflection_memory"}),
        enable_long_term_memory=(arm == "F_adaptive_reflection_memory"),
    )


async def execute_case_on_arm(
    case: MultiAgentEvalCase,
    arm: str,
    svc: CreatorAssistantService,
) -> tuple[CaseEvalScore, list[dict[str, Any]]]:
    """Run all turns of a case on the specified ablation arm against real SQLite + LLM."""
    use_session = arm == "F_adaptive_reflection_memory" or len(case.turns) > 1 or case.expect_cancel_recovery
    if arm in {"A_single_agent_tools", "B_fixed_multi_agent", "C_forced_delegation", "D_adaptive_dynamic", "E_adaptive_reflection"} and len(case.turns) > 1:
        # Arms without memory (A-E) run multi-turn queries without session persistence so F's memory gain is isolated!
        use_session = False
    session_id = f"eval_{arm}_{case.case_id}_{uuid.uuid4().hex[:6]}" if use_session else None

    cancel_recovered = False
    if case.expect_cancel_recovery:
        cancel_ev = asyncio.Event()
        cancel_ev.set()
        try:
            await svc.ask(
                "被取消的请求",
                creator_id=case.creator_id,
                session_id=session_id,
                cancel_event=cancel_ev,
            )
        except asyncio.CancelledError:
            cancel_recovered = True

    turn_results: list[AssistantQueryResult] = []
    turn_dumps: list[dict[str, Any]] = []
    for turn_q in case.turns:
        if arm == "B_fixed_multi_agent":
            res = await _run_fixed_multi_agent_arm(svc, turn_q, creator_id=case.creator_id)
        else:
            res = await svc.ask(
                turn_q,
                creator_id=case.creator_id,
                session_id=session_id,
            )
        turn_results.append(res)
        turn_dumps.append(
            {
                "question": turn_q,
                "execution_mode": res.execution_mode,
                "intent": res.intent,
                "used_fallback": res.used_fallback,
                "latency_ms": res.latency_ms,
                "total_tokens": res.usage.total_tokens,
                "cost_usd": res.usage.cost_usd,
                "verification": res.verification,
                "execution_summary": res.execution_summary,
                "answer_preview": res.answer_markdown[:600],
            }
        )

    score = _score_case_run(case, arm, turn_results, cancel_recovered=cancel_recovered)
    return score, turn_dumps


def _open_live_environment() -> tuple[Any, Any, PlatformRepository, PlatformRAGPipeline, KuaiRecRepository | None, ChatClient, threading.RLock]:
    cfg = get_settings()
    db_lock = threading.RLock()
    conn = open_db(cfg.resolved_sqlite_path())
    repo = PlatformRepository(conn)
    # Use BM25 FTS5 retrieval cleanly when Milvus daemon is offline (zero fabricated dense hits)
    pipe = PlatformRAGPipeline(
        conn,
        vector_store=None,
        embedder=None,
        reranker=None,
        default_config=RetrievalConfig(
            enable_dense=False,
            enable_sparse=True,
            enable_rerank=False,
            enable_governance=True,
            use_cache=False,
            final_top_k=5,
        ),
        adaptive_rerank=False,
        db_lock=db_lock,
    )
    kr_conn = None
    kr_repo = None
    kr_path = cfg.resolved_kuairec_sqlite_path()
    if kr_path.exists():
        kr_conn = open_kuairec_db(kr_path)
        kr_repo = KuaiRecRepository(kr_conn)
    spec = resolve_model_spec(cfg.llm_model, base_url=cfg.llm_base_url)
    api_key = cfg.provider_key(spec.api_key_env)
    llm = OpenAICompatibleChatClient(spec, api_key=api_key, timeout_sec=90.0)
    return conn, kr_conn, repo, pipe, kr_repo, llm, db_lock


def _render_markdown_report(
    title: str,
    summaries: list[SuiteEvalSummary],
    scores_by_arm: dict[str, list[CaseEvalScore]],
    env_note: str,
) -> str:
    lines = [
        f"# {title}",
        "",
        f"运行环境：{env_note}",
        "",
        "## 总体指标对比",
        "",
        "| 实验组 | 成功率 | 意图覆盖 | 路由准确 | 不必要委派率 | 证据忠实 | 数值准确 | 并行占比 | P50 (ms) | P95 (ms) | 均 Token | 单任务成本 ($) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        lines.append(
            f"| `{s.arm}` | {s.task_success_rate*100:.1f}% | {s.intent_coverage*100:.1f}% | "
            f"{s.routing_accuracy*100:.1f}% | {s.unnecessary_delegation_rate*100:.1f}% | "
            f"{s.evidence_groundedness*100:.1f}% | {s.numerical_accuracy*100:.1f}% | "
            f"{s.parallel_usage_rate*100:.1f}% | {s.p50_latency_ms:.0f} | {s.p95_latency_ms:.0f} | "
            f"{s.mean_tokens_per_task:.0f} | {s.cost_per_task_usd:.5f} |"
        )

    lines.extend(["", "## 简单任务 vs 复杂任务分层对比", ""])
    lines.append("| 实验组 | 简单成功率 | 简单不必要委派 | 简单 P50 (ms) | 简单均 Token | 复杂成功率 | 复杂证据忠实 | 复杂 P50 (ms) | 复杂均 Token |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in summaries:
        sm = s.simple_summary
        cx = s.complex_summary
        lines.append(
            f"| `{s.arm}` | {sm.get('task_success_rate', 0)*100:.1f}% | {sm.get('unnecessary_delegation_rate', 0)*100:.1f}% | "
            f"{sm.get('p50_latency_ms', 0):.0f} | {sm.get('mean_tokens', 0):.0f} | "
            f"{cx.get('task_success_rate', 0)*100:.1f}% | {cx.get('evidence_groundedness', 0)*100:.1f}% | "
            f"{cx.get('p50_latency_ms', 0):.0f} | {cx.get('mean_tokens', 0):.0f} |"
        )

    for arm, rows in scores_by_arm.items():
        lines.extend(["", f"## 明细：`{arm}`", ""])
        lines.append("| Case | 复杂度 | 模式 | 成功 | 路由 | 不必要委派 | 并行 | 耗时 (ms) | Tokens | 备注 |")
        lines.append("|---|---|---|---|---|---|---|---:|---:|---|")
        for r in rows:
            lines.append(
                f"| `{r.case_id}` | {r.complexity} | `{r.execution_mode}` | "
                f"{'✓' if r.task_success else '✕'} | {'✓' if r.routing_accurate else '✕'} | "
                f"{'是' if r.unnecessary_delegation else '否'} | {'是' if r.parallel_used else '否'} | "
                f"{r.latency_ms:.0f} | {r.total_tokens} | {r.notes[:90]} |"
            )
    return "\n".join(lines) + "\n"


async def run_live_suite(
    suite: str,
    *,
    arms: tuple[str, ...] | None = None,
    out_dir: Path = OUT_DIR,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    conn, kr_conn, repo, pipe, kr_repo, base_llm, db_lock = _open_live_environment()
    env_note = (
        f"model={base_llm.model.key}, real SQLite (`creator_ops.sqlite` + `kuairec_analytics.sqlite`), "
        f"retrieval=SQLite FTS5 BM25 + metadata/version governance (Milvus offline)"
    )
    try:
        if suite == "acceptance":
            cases = ACCEPTANCE_SCENARIOS
            active_arms = arms or ("F_adaptive_reflection_memory",)
            title = "CreatorOps 多智能体 8 大重点端到端验收场景实测报告"
            stem = "acceptance_live"
        elif suite == "ablation":
            by_id = {c.case_id: c for c in MULTI_AGENT_EVAL_CASES}
            cases = tuple(by_id[cid] for cid in LIVE_ABLATION_CASE_IDS)
            active_arms = arms or _ABLA_ARMS
            title = "CreatorOps 多智能体 6 组消融实验（A-F）真实模型与真实数据库对照"
            stem = "ablation_6way_live"
        else:
            cases = MULTI_AGENT_EVAL_CASES
            active_arms = arms or ("F_adaptive_reflection_memory",)
            title = "CreatorOps 多智能体 18 类专项评测实测报告"
            stem = "benchmark_18_live"

        summaries: list[SuiteEvalSummary] = []
        scores_by_arm: dict[str, list[CaseEvalScore]] = {}
        traces_out: list[dict[str, Any]] = []

        for arm in active_arms:
            svc = _build_service_for_arm(arm, repo, pipe, kr_repo, base_llm, db_lock)
            arm_scores: list[CaseEvalScore] = []
            for case in cases:
                print(f"[{arm}] running {case.case_id} ({len(case.turns)} turn(s))...", flush=True)
                score, dumps = await execute_case_on_arm(case, arm, svc)
                arm_scores.append(score)
                traces_out.append({"arm": arm, "case_id": case.case_id, "score": score.to_dict(), "turns": dumps})
                print(
                    f"  -> success={score.task_success} mode={score.execution_mode} "
                    f"routing={score.routing_accurate} lat={score.latency_ms:.0f}ms tok={score.total_tokens}",
                    flush=True,
                )
            scores_by_arm[arm] = arm_scores
            summaries.append(aggregate_suite_metrics(arm, arm_scores))

        payload = {
            "suite": suite,
            "environment": env_note,
            "summaries": [s.to_dict() for s in summaries],
            "cases": {arm: [r.to_dict() for r in rows] for arm, rows in scores_by_arm.items()},
        }
        (out_dir / f"{stem}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        with (out_dir / f"{stem}_traces.jsonl").open("w", encoding="utf-8") as tf:
            for item in traces_out:
                tf.write(json.dumps(item, ensure_ascii=False) + "\n")
        report_md = _render_markdown_report(title, summaries, scores_by_arm, env_note)
        (out_dir / f"{stem}.md").write_text(report_md, encoding="utf-8")
        return payload
    finally:
        if kr_conn is not None:
            kr_conn.close()
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CreatorOps Multi-Agent Evals & 6-Way Ablations.")
    parser.add_argument(
        "--suite",
        choices=["acceptance", "ablation", "full"],
        default="acceptance",
    )
    parser.add_argument("--arms", nargs="*", default=None)
    args = parser.parse_args()
    arms_tuple = tuple(args.arms) if args.arms else None
    res = asyncio.run(run_live_suite(args.suite, arms=arms_tuple))
    print(json.dumps(res["summaries"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
