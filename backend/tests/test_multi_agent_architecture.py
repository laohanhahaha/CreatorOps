"""Comprehensive tests for CreatorOps Supervisor + Agents as Tools + LangGraph Dynamic Orchestration."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from creator_ops.agents import (
    AgentResult,
    AgentSpec,
    AgentTask,
    PlanTaskItem,
    TaskPlan,
    UnifiedEvidence,
    build_default_agent_registry,
    merge_evidence_store,
    run_data_agent_task,
    run_knowledge_agent_task,
    update_plan_with_replan,
    validate_evidence_store,
    validate_task_plan,
)
from creator_ops.api.main import create_app
from creator_ops.config import Settings
from creator_ops.data_sources import DataSourceRouter, KuaiRecRepository
from creator_ops.graphs import CreatorAssistantService
from creator_ops.memory import (
    ContextManager,
    LongTermMemoryStore,
    TenantScopedCheckpointer,
    extract_explicit_user_memories,
)
from creator_ops.models import MockChatClient, mock_text_response, mock_tool_response
from creator_ops.observability import GraphTraceRecorder
from creator_ops.skills import discover_platform_skills
from creator_ops.state import StudioRuntimeContext
from creator_ops.tools import build_studio_tool_registry
from tests.test_assistant_m9 import _setup_platform_env
from tests.test_data_agent_upgrade import (
    _build_synthetic_kuairec_db,
    _DeterministicHashEmbedder,
    _DeterministicReranker,
    _InMemPlatformVectorStore,
)


def _setup_dual_env(tmp_path: Path):
    conn, repo, pipe, *_ = _setup_platform_env(tmp_path)
    kr_conn = _build_synthetic_kuairec_db(tmp_path / "kuairec.sqlite")
    kr_repo = KuaiRecRepository(kr_conn)
    return conn, repo, pipe, kr_conn, kr_repo


# ==============================================================================
# 1. REGISTRY, TOOL SCOPING & DAG TASK PLAN VALIDATION
# ==============================================================================


def test_agent_registry_extensibility_and_tool_scoping() -> None:
    tool_reg = build_studio_tool_registry()
    sup_kr = tool_reg.for_agent("supervisor", data_source="kuairec_real")
    sup_sim = tool_reg.for_agent("supervisor", data_source="platform_simulated")
    data_tools = tool_reg.for_agent("data_agent", data_source="kuairec_real")
    kb_tools = tool_reg.for_agent("knowledge_agent")

    # Simulated-only tools are hidden on KuaiRec to reduce context noise & mis-calls
    assert "get_traffic_sources" not in sup_kr.names()
    assert "get_traffic_sources" in sup_sim.names()
    # Specialist scopes are strictly isolated
    assert "delegate_to_data_agent" in sup_kr.names()
    assert "delegate_to_knowledge_agent" in sup_kr.names()
    assert "delegate_to_data_agent" not in data_tools.names()
    assert "search_platform_knowledge" not in data_tools.names()
    assert "evaluate_eligibility" not in data_tools.names()
    assert "query_metrics" not in kb_tools.names()
    assert "search_platform_knowledge" in kb_tools.names()

    # Registry supports registering additional specialist agents without touching graph code
    ag_reg = build_default_agent_registry()
    assert set(ag_reg.names()) == {"knowledge_agent", "data_agent"}
    ag_reg.register(
        AgentSpec(
            agent_name="custom_trend_agent",
            display_name="Trend Agent",
            delegation_tool_name="delegate_to_trend_agent",
            description="Custom extensible specialist agent.",
            capabilities=("trend_forecast",),
            input_schema={"type": "object", "properties": {"objective": {"type": "string"}}},
            output_schema={"type": "object"},
            allowed_tools=("analyze_trend",),
        )
    )
    assert ag_reg.get("custom_trend_agent") is not None
    assert ag_reg.get_by_tool("delegate_to_trend_agent") is not None


def test_task_plan_dag_validation_and_replanning_reuse() -> None:
    known_agents = {"knowledge_agent", "data_agent"}
    known_tools = {"query_metrics", "analyze_user_comments"}

    # Valid DAG -> 2 parallel waves + 1 dependent synthesis task
    valid_plan = TaskPlan(
        plan_id="p_ok",
        goal="综合增长计划",
        tasks=[
            PlanTaskItem(task_id="t1", objective="历史数据分析", assigned_agent="data_agent"),
            PlanTaskItem(task_id="t2", objective="平台政策检索", assigned_agent="knowledge_agent"),
            PlanTaskItem(task_id="t3", objective="评论反馈检查", assigned_agent="tool:analyze_user_comments"),
            PlanTaskItem(
                task_id="t4",
                objective="整合策略",
                assigned_agent="supervisor",
                dependencies=["t1", "t2", "t3"],
            ),
        ],
    )
    v = validate_task_plan(valid_plan, known_agents=known_agents, known_tools=known_tools)
    assert v.valid is True
    assert len(v.waves) == 2
    assert set(v.waves[0]) == {"t1", "t2", "t3"}
    assert v.waves[1] == ("t4",)

    # Invalid cases: unknown agent, unknown tool, missing dep, duplicate id, cycle
    bad_agent = TaskPlan(
        plan_id="p1",
        goal="x",
        tasks=[PlanTaskItem(task_id="t1", objective="o", assigned_agent="ghost_agent")],
    )
    assert not validate_task_plan(bad_agent, known_agents=known_agents, known_tools=known_tools).valid

    bad_dep = TaskPlan(
        plan_id="p2",
        goal="x",
        tasks=[
            PlanTaskItem(
                task_id="t1", objective="o", assigned_agent="data_agent", dependencies=["missing"]
            )
        ],
    )
    assert not validate_task_plan(bad_dep, known_agents=known_agents, known_tools=known_tools).valid

    dup_id = TaskPlan(
        plan_id="p3",
        goal="x",
        tasks=[
            PlanTaskItem(task_id="t1", objective="a", assigned_agent="data_agent"),
            PlanTaskItem(task_id="t1", objective="b", assigned_agent="knowledge_agent"),
        ],
    )
    assert not validate_task_plan(dup_id, known_agents=known_agents, known_tools=known_tools).valid

    cyclic = TaskPlan(
        plan_id="p4",
        goal="x",
        tasks=[
            PlanTaskItem(task_id="t1", objective="a", assigned_agent="data_agent", dependencies=["t2"]),
            PlanTaskItem(task_id="t2", objective="b", assigned_agent="knowledge_agent", dependencies=["t1"]),
        ],
    )
    cv = validate_task_plan(cyclic, known_agents=known_agents, known_tools=known_tools)
    assert not cv.valid and any("Circular" in e for e in cv.errors)

    # Replanning preserves completed tasks and marks obsolete pending tasks skipped
    valid_plan.tasks[0].status = "completed"
    valid_plan.tasks[0].result_summary = "已完成数据归因"
    revised = update_plan_with_replan(
        valid_plan,
        goal="修正后的增长计划",
        new_tasks=[
            PlanTaskItem(task_id="t1", objective="尝试覆盖已完成任务", assigned_agent="data_agent"),
            PlanTaskItem(task_id="t5", objective="追加相似视频对照", assigned_agent="data_agent", dependencies=["t1"]),
        ],
        skip_task_ids=["t3"],
        rationale="评论库无关联数据，跳过评论任务并追加相似视频对照",
    )
    assert revised.revision == 2
    by_id = {t.task_id: t for t in revised.tasks}
    assert by_id["t1"].status == "completed" and by_id["t1"].result_summary == "已完成数据归因"
    assert by_id["t3"].status == "skipped"
    assert "t5" in by_id


# ==============================================================================
# 2. FOUR ADAPTIVE EXECUTION MODES & DYNAMIC TRANSITION
# ==============================================================================


async def test_mode1_direct_answer_and_mode2_multi_ordinary_tools(tmp_path: Path) -> None:
    conn, repo, pipe, kr_conn, kr_repo = _setup_dual_env(tmp_path)
    try:
        # Mode 1a: Plain-text conversational greeting -> 1 LLM call, 0 tools, direct_answer, not fallback
        llm_plain = MockChatClient(
            [mock_text_response("你好！我是 CreatorOps 创作者智能运营助手，可以帮助你做运营数据分析、平台规则查询与创作建议。")]
        )
        svc = CreatorAssistantService(repo, pipe, kuairec_repo=kr_repo, llm_client=llm_plain)
        r1 = await svc.ask("你能帮我做什么？", creator_id="kr_author_100")
        assert not r1.used_fallback
        assert r1.execution_mode == "direct_answer"
        assert r1.execution_summary["specialist_agents_invoked"] == []
        assert r1.timing["model_calls"] == 1
        assert "CreatorOps" in r1.answer_markdown

        # Mode 1b: Plain-text unverified factual claim on eligibility question STILL fails closed!
        llm_bad = MockChatClient([mock_text_response("你差 99,999 次播放即可开通激励。")])
        svc_bad = CreatorAssistantService(repo, pipe, llm_client=llm_bad)
        r_bad = await svc_bad.ask("我离创作激励还差多少播放？", creator_id="cr_0001")
        assert r_bad.used_fallback is True
        assert "99,999" not in r_bad.answer_markdown

        # Mode 2: Multiple ordinary tools (get_creator_profile + query_metrics) stay in direct_tool_use!
        llm_tools = MockChatClient(
            [
                mock_tool_response(
                    ("p1", "get_creator_profile", {}),
                    ("q1", "query_metrics", {"metrics": ["plays"], "time_range": {"type": "relative", "days": 7}}),
                ),
                mock_tool_response(
                    (
                        "sub",
                        "submit_assistant_answer",
                        {
                            "intent": "data_analysis",
                            "answer_markdown": "在历史样本期 2020-07-29 至 2020-08-04（近 7 天），账号总播放量为 280,000 次。[E1]",
                            "evidence_ids": ["E1"],
                        },
                    )
                ),
            ]
        )
        svc2 = CreatorAssistantService(repo, pipe, kuairec_repo=kr_repo, llm_client=llm_tools)
        r2 = await svc2.ask("我最近七天的播放量是多少？", creator_id="kr_author_100")
        assert not r2.used_fallback
        assert r2.execution_mode == "direct_tool_use"
        assert r2.execution_summary["specialist_agents_invoked"] == []
        assert r2.execution_summary["parallel_execution_used"] is True
        assert len(r2.data_evidences) == 1
    finally:
        kr_conn.close()
        conn.close()


async def test_mode3_standalone_knowledge_and_data_specialist_agents(tmp_path: Path) -> None:
    conn, repo, pipe, kr_conn, kr_repo = _setup_dual_env(tmp_path)
    try:
        router = DataSourceRouter(repo, kr_repo)
        resolved_sim = router.resolve_creator("cr_0001")
        ctx_sim = StudioRuntimeContext(
            creator_id=resolved_sim.creator_id,
            creator_name=resolved_sim.display_name,
            client_platform=resolved_sim.client_platform,
            client_version=resolved_sim.client_version,
            user_role=resolved_sim.user_role,
            as_of_date=resolved_sim.reference_date,
            repo=repo,
            pipeline=pipe,
            llm=MockChatClient([]),
            skills=discover_platform_skills(),
            tracer=GraphTraceRecorder(),
            context_manager=ContextManager(),
            data_router=router,
            data_source="platform_simulated",
        )
        # Standalone Knowledge Agent comparing v1 vs v2 incentive policies + emitting need_data handoff!
        ka_task = AgentTask(
            task_id="ka_cmp",
            objective="比较不同版本的平台激励政策，告诉我哪些条件发生了变化，以及这些变化对我有什么影响。",
            assigned_agent="knowledge_agent",
            context={"compare_versions": True, "effective_dates": ["2026-03-15", "2026-12-18"]},
        )
        ka_res = await run_knowledge_agent_task(ka_task, ctx_sim, {})
        assert ka_res.agent_name == "knowledge_agent"
        assert ka_res.steps_executed >= 2
        assert ka_res.evidence_ids
        assert any(h.kind == "need_data" and h.recommended_agent == "data_agent" for h in ka_res.followup_requests)
        assert ka_res.artifacts.get("version_snapshots")

        # Standalone Data Agent diagnosing Simpson's Paradox & excluding worst video on KuaiRec author 100
        resolved_kr = router.resolve_creator("kr_author_100")
        ctx_kr = StudioRuntimeContext(
            creator_id=resolved_kr.creator_id,
            creator_name=resolved_kr.display_name,
            client_platform=resolved_kr.client_platform,
            client_version=resolved_kr.client_version,
            user_role=resolved_kr.user_role,
            as_of_date=resolved_kr.reference_date,
            repo=repo,
            pipeline=pipe,
            llm=MockChatClient([]),
            skills=discover_platform_skills(),
            tracer=GraphTraceRecorder(),
            context_manager=ContextManager(),
            data_router=router,
            data_source="kuairec_real",
            data_version=resolved_kr.data_version,
            author_id=resolved_kr.author_id,
            is_historical_dataset=True,
            data_date_min=resolved_kr.date_min,
            data_date_max=resolved_kr.date_max,
        )
        da_task = AgentTask(
            task_id="da_diag",
            objective="深入分析最近7天播放量与每千次播放涨粉效率变化的原因，并验证是哪类视频造成的",
            assigned_agent="data_agent",
            context={"days": 7, "contribution_dimension": "category"},
        )
        da_res = await run_data_agent_task(da_task, ctx_kr, {})
        assert da_res.agent_name == "data_agent"
        assert da_res.status == "completed"
        assert da_res.steps_executed >= 3
        assert len(da_res.evidence_ids) >= 3
        assert any("辛普森" in str(s.get("summary", "")) for s in (da_res.artifacts.get("anomaly_signals") or []))
        assert da_res.artifacts.get("updated_analysis_context", {}).get("ranked_video_ids")
    finally:
        kr_conn.close()
        conn.close()


async def test_mode4_true_parallel_send_execution_and_evidence_reconciliation(
    tmp_path: Path,
) -> None:
    """Verify LangGraph Send runs specialist agents truly concurrently, preserves tool_call_id order, and merges unified evidence."""
    conn, repo, pipe, kr_conn, kr_repo = _setup_dual_env(tmp_path)
    try:
        # Custom slow specialist runners to prove true wall-clock parallelism (2 x 0.18s < 0.30s)
        reg = build_default_agent_registry()
        orig_ka = reg.get("knowledge_agent")
        orig_da = reg.get("data_agent")
        assert orig_ka is not None and orig_da is not None
        assert orig_ka.runner is not None and orig_da.runner is not None
        ka_runner_orig = orig_ka.runner
        da_runner_orig = orig_da.runner

        async def slow_ka(task: AgentTask, ctx: Any, snap: dict[str, Any]) -> AgentResult:
            await asyncio.sleep(0.18)
            return await ka_runner_orig(task, ctx, snap)

        async def slow_da(task: AgentTask, ctx: Any, snap: dict[str, Any]) -> AgentResult:
            await asyncio.sleep(0.18)
            return await da_runner_orig(task, ctx, snap)

        reg.register(
            AgentSpec(
                **{**orig_ka.__dict__, "runner": slow_ka}  # type: ignore[arg-type]
            )
            if hasattr(orig_ka, "__dict__")
            else AgentSpec(
                agent_name=orig_ka.agent_name,
                display_name=orig_ka.display_name,
                delegation_tool_name=orig_ka.delegation_tool_name,
                description=orig_ka.description,
                capabilities=orig_ka.capabilities,
                input_schema=orig_ka.input_schema,
                output_schema=orig_ka.output_schema,
                allowed_tools=orig_ka.allowed_tools,
                model_config=orig_ka.model_config,
                timeout_sec=orig_ka.timeout_sec,
                execution_budget=orig_ka.execution_budget,
                runner=slow_ka,
            )
        )
        reg.register(
            AgentSpec(
                agent_name=orig_da.agent_name,
                display_name=orig_da.display_name,
                delegation_tool_name=orig_da.delegation_tool_name,
                description=orig_da.description,
                capabilities=orig_da.capabilities,
                input_schema=orig_da.input_schema,
                output_schema=orig_da.output_schema,
                allowed_tools=orig_da.allowed_tools,
                model_config=orig_da.model_config,
                timeout_sec=orig_da.timeout_sec,
                execution_budget=orig_da.execution_budget,
                runner=slow_da,
            )
        )

        llm = MockChatClient(
            [
                mock_tool_response(
                    (
                        "plan_1",
                        "create_task_plan",
                        {
                            "goal": "分析账号数据、平台政策与评论区意见",
                            "tasks": [
                                {"task_id": "t_data", "objective": "分析近期运营数据", "assigned_agent": "data_agent"},
                                {"task_id": "t_kb", "objective": "检索最新激励政策", "assigned_agent": "knowledge_agent"},
                                {"task_id": "t_cmt", "objective": "检查评论区反馈", "assigned_agent": "tool:analyze_user_comments"},
                            ],
                        },
                    )
                ),
                mock_tool_response(
                    ("c_da", "delegate_to_data_agent", {"task_id": "t_data", "objective": "分析近7天播放与涨粉表现", "days": 7}),
                    ("c_ka", "delegate_to_knowledge_agent", {"task_id": "t_kb", "objective": "创作激励计划最新条件是什么？"}),
                    ("c_cm", "analyze_user_comments", {}),
                ),
                mock_tool_response(
                    (
                        "sub_1",
                        "submit_assistant_answer",
                        {
                            "intent": "content_strategy",
                            "answer_markdown": (
                                "1. 历史数据（2020-07-29 至 2020-08-04）：账号总播放 280,000 次 [E1]。\n"
                                "2. 平台政策：已检索激励政策文档 [P1-C1]。\n"
                                "3. 评论区意见：当前 KuaiRec 历史数据集不含评论原始文本，缺少真实评论关联，无法总结评论区意见。\n"
                                "4. 建议优先级：先通过小样本 A/B 选题验证美食与喜剧比例，并以千播涨粉作为验证指标，注意历史样本局限性。"
                            ),
                            "citation_ids": ["P1-C1"],
                            "evidence_ids": ["E1"],
                        },
                    )
                ),
            ]
        )
        svc = CreatorAssistantService(
            repo, pipe, kuairec_repo=kr_repo, llm_client=llm, agent_registry=reg
        )
        t0 = time.perf_counter()
        events = [
            ev
            async for ev in svc.ask_stream(
                "分析我的账号数据、查询平台最新政策，并总结最近评论区的用户意见。",
                creator_id="kr_author_100",
            )
        ]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        result = next(ev["data"] for ev in events if ev["event"] == "result")

        assert not result["used_fallback"]
        assert result["execution_mode"] == "multi_agent_collaboration"
        assert set(result["execution_summary"]["specialist_agents_invoked"]) == {
            "data_agent",
            "knowledge_agent",
        }
        assert result["execution_summary"]["parallel_execution_used"] is True
        # Wall clock for the parallel batch must be strictly less than sum of the two 180ms agents!
        batches = result["execution_summary"]["parallel_batches"]
        assert batches and batches[-1]["size"] == 3
        assert batches[-1]["wall_ms"] < batches[-1]["sum_worker_ms"]
        assert elapsed_ms < 2500.0

        # Exact tool_call_id order preserved in LLM message history
        tool_msgs = [m for m in llm.requests[-1].messages if m.role == "tool"]
        assert [m.tool_call_id for m in tool_msgs[-3:]] == ["c_da", "c_ka", "c_cm"]
        # Real SSE collaboration events emitted
        ev_names = {ev["event"] for ev in events}
        assert {"plan_update", "agent_start", "agent_end", "execution_mode", "verification", "result"}.issubset(
            ev_names
        )
        # Unified evidence store contains data + KB + comment evidence
        assert len(result["evidence_store"]) >= 3
        source_types = {v["source_type"] for v in result["evidence_store"].values()}
        assert {"data_query", "kb_citation", "comment_analysis"}.issubset(source_types)
    finally:
        kr_conn.close()
        conn.close()


# ==============================================================================
# 3. PARTIAL SUBTASK FAILURE, TIMEOUT ISOLATION & REFLECTION
# ==============================================================================


async def test_partial_subtask_failure_isolation_and_undisclosed_failure_guard(
    tmp_path: Path,
) -> None:
    """When one parallel agent fails/times out, sibling succeeds; verifier blocks answers hiding the failure."""
    conn, repo, pipe, kr_conn, kr_repo = _setup_dual_env(tmp_path)
    try:
        reg = build_default_agent_registry()
        orig_ka = reg.get("knowledge_agent")
        assert orig_ka is not None

        async def failing_ka(task: AgentTask, ctx: Any, snap: dict[str, Any]) -> AgentResult:
            del ctx, snap
            return AgentResult(
                task_id=task.task_id,
                agent_name="knowledge_agent",
                status="timeout",
                summary="Knowledge Agent 超时。",
                limitations=("知识检索超时未能完成。",),
                error="Timed out",
            )

        reg.register(
            AgentSpec(
                agent_name=orig_ka.agent_name,
                display_name=orig_ka.display_name,
                delegation_tool_name=orig_ka.delegation_tool_name,
                description=orig_ka.description,
                capabilities=orig_ka.capabilities,
                input_schema=orig_ka.input_schema,
                output_schema=orig_ka.output_schema,
                allowed_tools=orig_ka.allowed_tools,
                model_config=orig_ka.model_config,
                timeout_sec=orig_ka.timeout_sec,
                execution_budget=orig_ka.execution_budget,
                runner=failing_ka,
            )
        )

        llm = MockChatClient(
            [
                mock_tool_response(
                    ("c1", "delegate_to_data_agent", {"objective": "近7天数据分析", "days": 7}),
                    ("c2", "delegate_to_knowledge_agent", {"objective": "查询平台最新政策"}),
                ),
                # Draft 1 hides the timeout failure -> MUST be blocked by verification!
                mock_tool_response(
                    (
                        "s1",
                        "submit_assistant_answer",
                        {
                            "intent": "data_analysis",
                            "answer_markdown": "2020-07-29 至 2020-08-04 播放量为 280,000 次 [E1]。",
                            "evidence_ids": ["E1"],
                        },
                    )
                ),
                # Draft 2 honestly discloses the timeout limitation -> approved!
                mock_tool_response(
                    (
                        "s2",
                        "submit_assistant_answer",
                        {
                            "intent": "data_analysis",
                            "answer_markdown": "2020-07-29 至 2020-08-04 播放量为 280,000 次 [E1]。平台最新政策检索子任务超时未能完成，请稍后重试。",
                            "evidence_ids": ["E1"],
                        },
                    )
                ),
            ]
        )
        svc = CreatorAssistantService(
            repo, pipe, kuairec_repo=kr_repo, llm_client=llm, agent_registry=reg
        )
        res = await svc.ask("分析近7天数据并查最新政策", creator_id="kr_author_100")
        assert not res.used_fallback
        assert any(b["rule"] == "undisclosed_subtask_failure" for b in res.hook_blocks)
        assert "超时" in res.answer_markdown
        assert len(res.data_evidences) >= 1
    finally:
        kr_conn.close()
        conn.close()


async def test_budget_exhaustion_preserves_partial_verified_specialist_findings(
    tmp_path: Path,
) -> None:
    conn, repo, pipe, kr_conn, kr_repo = _setup_dual_env(tmp_path)
    try:
        llm = MockChatClient(
            [
                mock_tool_response(
                    ("d1", "delegate_to_data_agent", {"objective": "近7天数据分析", "days": 7})
                ),
            ]
        )
        svc = CreatorAssistantService(
            repo, pipe, kuairec_repo=kr_repo, llm_client=llm, max_turns=1
        )
        res = await svc.ask("帮我做全面数据诊断", creator_id="kr_author_100")
        assert res.used_fallback is True
        assert "预算上限" in res.answer_markdown
        assert "data_agent" in res.answer_markdown
        assert "未完成部分" in res.answer_markdown
    finally:
        kr_conn.close()
        conn.close()


# ==============================================================================
# 4. LONG-TERM MEMORY ISOLATION & MULTI-TURN CONTEXT CONTINUITY
# ==============================================================================


def test_long_term_memory_rules_isolation_and_expiry(tmp_path: Path) -> None:
    conn, *_ = _setup_platform_env(tmp_path)
    try:
        store = LongTermMemoryStore(conn)
        # Explicit user statement extracted; hypothetical ignored!
        ex_ok = extract_explicit_user_memories("我主要做家常美食教程，以后请直接用分点表格回答。")
        assert len(ex_ok) >= 1
        ex_hypo = extract_explicit_user_memories("假如我主要做游戏解说，播放会涨吗？")
        assert ex_hypo == []

        # Unverified source rejected
        with pytest.raises(ValueError, match="unverified"):
            store.upsert_memory(
                creator_id="kr_author_100",
                memory_type="preference",
                key="inferred_style",
                value={"style": "short"},
                source="model_inference",  # type: ignore[arg-type]
            )

        # Tenant isolation across creators
        store.upsert_memory(
            creator_id="kr_author_100",
            memory_type="preference",
            key="focus",
            value={"text": "家常美食"},
            source="user_explicit",
        )
        store.upsert_memory(
            creator_id="kr_author_200",
            memory_type="preference",
            key="focus",
            value={"text": "科技测评"},
            source="user_explicit",
        )
        m100 = store.load_active_memories("kr_author_100")
        m200 = store.load_active_memories("kr_author_200")
        assert len(m100) == 1 and m100[0].value["text"] == "家常美食"
        assert len(m200) == 1 and m200[0].value["text"] == "科技测评"

        # Unified evidence store dedup & tenant check
        merged = merge_evidence_store(
            {},
            [
                UnifiedEvidence(
                    evidence_id="E1",
                    source_type="data_query",
                    source_agent="data_agent",
                    source_tool="query_metrics",
                    source_reference="kuairec:q1",
                    content="plays=280000",
                    applicability={"creator_id": "kr_author_100"},
                ),
                UnifiedEvidence(
                    evidence_id="E_foreign",
                    source_type="data_query",
                    source_agent="data_agent",
                    source_tool="query_metrics",
                    source_reference="kuairec:q2",
                    content="plays=1000",
                    applicability={"creator_id": "kr_author_200"},
                ),
            ],
        )
        issues = validate_evidence_store(merged, active_creator_id="kr_author_100")
        assert len(issues) == 1 and issues[0]["evidence_id"] == "E_foreign"
    finally:
        conn.close()


async def test_multi_turn_followup_inherits_context_and_persists_explicit_memory(
    tmp_path: Path,
) -> None:
    conn, repo, pipe, kr_conn, kr_repo = _setup_dual_env(tmp_path)
    try:
        cp = TenantScopedCheckpointer()
        llm = MockChatClient(
            [
                # Turn 1: Data Agent analyzes 7d performance and saves ranked_video_ids + analysis_context
                mock_tool_response(("d1", "delegate_to_data_agent", {"objective": "分析最近7天视频表现", "days": 7})),
                mock_tool_response(
                    (
                        "s1",
                        "submit_assistant_answer",
                        {
                            "intent": "data_analysis",
                            "answer_markdown": "2020-07-29 至 2020-08-04 播放 280,000 次 [E1]。",
                            "evidence_ids": ["E1"],
                        },
                    )
                ),
                # Turn 2: Follow-up inherits ranked_video_ids & time_range in prompt and excludes worst video
                mock_tool_response(
                    (
                        "d2",
                        "delegate_to_data_agent",
                        {"objective": "排除表现最差的视频再看看", "exclude_worst_n": 1},
                    )
                ),
                mock_tool_response(
                    (
                        "s2",
                        "submit_assistant_answer",
                        {
                            "intent": "data_analysis",
                            "answer_markdown": "排除最差视频后的 2020-07-29 至 2020-08-04 重算结果已返回 [E1]。",
                            "evidence_ids": ["E1"],
                        },
                    )
                ),
            ]
        )
        svc = CreatorAssistantService(
            repo, pipe, kuairec_repo=kr_repo, llm_client=llm, checkpointer=cp
        )
        r1 = await svc.ask(
            "我主要做美食教程，帮我分析最近七天的视频表现。",
            creator_id="kr_author_100",
            session_id="multi_s1",
        )
        assert not r1.used_fallback
        assert r1.analysis_context.get("ranked_video_ids")

        r2 = await svc.ask(
            "排除表现最差的视频再看看。",
            creator_id="kr_author_100",
            session_id="multi_s1",
        )
        assert not r2.used_fallback
        # Turn 2 prompt carries both inherited analysis_context (ranked_video_ids) AND explicit long-term memory!
        turn2_user_prompt = llm.requests[2].messages[-1].content
        assert "ranked_video_ids" in turn2_user_prompt
        assert "美食教程" in turn2_user_prompt
    finally:
        kr_conn.close()
        conn.close()


# ==============================================================================
# 5. API OBSERVABILITY ENDPOINTS (/api/assistant/agents & /api/assistant/traces)
# ==============================================================================


def test_api_agents_and_traces_endpoints(tmp_path: Path) -> None:
    db_path = tmp_path / "api_ma.sqlite"
    kr_conn = _build_synthetic_kuairec_db(tmp_path / "kr_api.sqlite")
    kr_repo = KuaiRecRepository(kr_conn)
    cfg = Settings(sqlite_path=db_path)
    llm = MockChatClient(
        [mock_text_response("你好！我是 CreatorOps 创作者智能运营助手，支持运营数据分析、平台规则问答与创作建议。")]
    )
    app = create_app(
        cfg,
        platform_vector_store=_InMemPlatformVectorStore(),
        kuairec_repo=kr_repo,
        embedder=_DeterministicHashEmbedder(),
        reranker=_DeterministicReranker(),
        llm_client=llm,
        enable_dynamic_batching=False,
        enable_semantic_cache=False,
    )
    try:
        with TestClient(app) as client:
            ag_resp = client.get("/api/assistant/agents")
            assert ag_resp.status_code == 200
            ag_data = ag_resp.json()
            assert ag_data["orchestrator"] == "supervisor_agents_as_tools"
            assert {s["agent_name"] for s in ag_data["specialists"]} == {
                "knowledge_agent",
                "data_agent",
            }

            ask_resp = client.post(
                "/api/assistant/ask",
                json={"creator_id": "kr_author_100", "question": "你能帮我做什么？"},
            )
            assert ask_resp.status_code == 200
            ask_data = ask_resp.json()
            assert ask_data["execution_mode"] == "direct_answer"
            assert ask_data["request_id"]

            tr_resp = client.get("/api/assistant/traces?limit=5&creator_id=kr_author_100")
            assert tr_resp.status_code == 200
            traces = tr_resp.json()
            assert len(traces) >= 1
            assert traces[0]["request_id"] == ask_data["request_id"]
            assert traces[0]["execution_mode"] == "direct_answer"
    finally:
        kr_conn.close()


# ==============================================================================
# 6. LIVE-DISCOVERED REGRESSION GUARDS (GENERAL CHAT, NUMERIC ARROWS, V1/V2, COMPACTION)
# ==============================================================================


async def test_general_chat_capability_list_not_blocked_by_domain_tool_guards(tmp_path: Path) -> None:
    """Direct Answer capability overview mentioning diagnosis/trends/eligibility must pass cleanly."""
    conn, repo, pipe, *_ = _setup_platform_env(tmp_path / "cap_chat")
    try:
        llm = MockChatClient(
            [
                mock_tool_response(
                    (
                        "sub_1",
                        "submit_assistant_answer",
                        {
                            "intent": "general_chat",
                            "answer_markdown": (
                                "我可以帮你完成以下创作者运营任务：\n"
                                "1. 运营数据分析与视频播放下降诊断；\n"
                                "2. 涨粉趋势追踪与选题建议；\n"
                                "3. 平台规则检索，以及按需核算创作激励资格是否达标。"
                            ),
                            "citation_ids": [],
                            "evidence_ids": [],
                        },
                    )
                )
            ]
        )
        svc = CreatorAssistantService(repo, pipe, llm_client=llm)
        res = await svc.ask("你能帮我做什么？", creator_id="cr_0001")
        assert not res.used_fallback
        assert res.verification.get("outcome") == "approved"
        assert res.execution_mode == "direct_answer"
        assert not res.hook_blocks
    finally:
        conn.close()


def test_numeric_and_version_arrows_not_treated_as_ui_entry_paths() -> None:
    """Numeric transitions like `372,566,184 → 11,816,021` or `v1 → v2` are not UI nav paths."""
    from creator_ops.guards.citation_claims import check_cited_claims

    sub = {
        "answer_markdown": (
            "近30天播放量变化：`372,566,184 → 11,816,021`，日期区间 `2020-07-05 → 2020-09-05`，"
            "政策演变 `v1 → v2`，且阈值 `播放曝光比 > 1.0`。"
        ),
        "entry_paths": [],
    }
    assert check_cited_claims(sub, {}, check_limits=False) is None
    # Genuine fabricated UI navigation path MUST still be blocked!
    bad = {"answer_markdown": "请前往 `创作中心 > 收益管理 > 隐藏入口` 申请。", "entry_paths": []}
    assert check_cited_claims(bad, {}, check_limits=False) is not None


def test_version_compare_eligibility_allows_kb_grounded_v1_threshold() -> None:
    """Comparing v1 (from KB) vs v2 (from evaluate_eligibility) must not reject grounded v1 numbers."""
    from types import SimpleNamespace

    from creator_ops.guards.eligibility_claims import check_eligibility_claims

    cited = [
        SimpleNamespace(
            title="创作激励计划 v1 规则",
            parent_content="v1 版本门槛：粉丝数不少于 500 人，近 30 天有效播放量不少于 50000 次。",
        ),
        SimpleNamespace(
            title="创作激励计划 v2 规则",
            parent_content="v2 版本门槛：粉丝数不少于 1000 人，近 30 天有效播放量不少于 100000 次。",
        ),
    ]
    v2_assessment = {
        "rule_id": "creator_incentive_v2",
        "program_name": "创作激励计划 v2",
        "passed_count": 1,
        "total_count": 2,
        "expiring_views_next_3d": 1000,
        "views_last_7d": 15000,
        "criteria": [
            {"metric": "follower_count", "unit": "人", "actual": 1200, "threshold": 1000, "gap": 0, "passed": True},
            {"metric": "rolling_30d_valid_views", "unit": "次", "actual": 76432, "threshold": 100000, "gap": 23568, "passed": False, "window_days": 30},
        ],
    }
    good_compare = (
        "v1 版本门槛为 500 人粉丝、50000 次播放 [P1-C1]；v2 版本上调至 1000 人粉丝、100000 次播放 [P2-C1]。"
        "按现行规则，当前账号近 30 天有效播放量为 76,432 次，还差 23,568 次播放。"
    )
    assert (
        check_eligibility_claims(
            "比较不同版本的平台激励政策并告诉我对我有什么影响",
            good_compare,
            {"creator_incentive_v2"},
            [v2_assessment],
            cited=cited,
        )
        is None
    )
    # Fabricated personal shortfall MUST still fail!
    bad_shortfall = "当前账号还差 99,999 次播放。"
    assert (
        check_eligibility_claims(
            "比较不同版本的平台激励政策并告诉我对我有什么影响",
            bad_shortfall,
            {"creator_incentive_v2"},
            [v2_assessment],
            cited=cited,
        )
        is not None
    )
