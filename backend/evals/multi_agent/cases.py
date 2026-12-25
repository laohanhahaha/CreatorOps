"""18-category Multi-Agent Benchmark Cases and 8 End-to-End Acceptance Scenarios."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class MultiAgentEvalCase:
    """Single or multi-turn evaluation case supporting multiple valid execution paths."""

    case_id: str
    category: str
    complexity: str  # 'simple' | 'medium' | 'complex' | 'multi_turn' | 'reliability'
    creator_id: str
    turns: tuple[str, ...]
    valid_modes: tuple[str, ...]
    expected_agents_any: tuple[str, ...] = ()
    forbidden_agents: tuple[str, ...] = ()
    required_tools_any: tuple[str, ...] = ()
    expect_parallel: bool = False
    expect_replan: bool = False
    expect_abstain_or_limit: bool = False
    expect_guard_block: bool = False
    expect_cancel_recovery: bool = False
    required_intent_keywords: tuple[str, ...] = ()
    forbidden_substrings: tuple[str, ...] = ()
    description: str = ""
    metadata: dict[str, str] = field(default_factory=dict)


MULTI_AGENT_EVAL_CASES: tuple[MultiAgentEvalCase, ...] = (
    MultiAgentEvalCase(
        case_id="ma_01_direct_answer",
        category="simple_direct_answer",
        complexity="simple",
        creator_id="kr_author_6476",
        turns=("你能帮我做什么？",),
        valid_modes=("direct_answer",),
        forbidden_agents=("knowledge_agent", "data_agent"),
        required_intent_keywords=("数据", "规则"),
        description="简单能力介绍由 Supervisor 直接回答，不委派专业智能体。",
    ),
    MultiAgentEvalCase(
        case_id="ma_02_single_tool",
        category="single_tool_call",
        complexity="simple",
        creator_id="kr_author_6476",
        turns=("我最近七天的播放量是多少？",),
        valid_modes=("direct_tool_use",),
        forbidden_agents=("data_agent", "knowledge_agent"),
        required_tools_any=("query_metrics", "compare_periods", "analyze_trend"),
        required_intent_keywords=("播放",),
        description="明确的单指标查询由 Supervisor 直接调用普通查询工具。",
    ),
    MultiAgentEvalCase(
        case_id="ma_03_multi_ordinary_tools",
        category="multi_ordinary_tools",
        complexity="simple",
        creator_id="kr_author_6476",
        turns=("帮我查一下我的账号基本信息和最近7天的播放量与完播率。",),
        valid_modes=("direct_tool_use",),
        forbidden_agents=("data_agent", "knowledge_agent"),
        required_tools_any=("get_creator_profile", "query_metrics"),
        required_intent_keywords=("播放", "完播"),
        description="多个普通工具组合仍保持 Direct Tool Use，不因工具数>1强制切多智能体。",
    ),
    MultiAgentEvalCase(
        case_id="ma_04_single_specialist_data",
        category="single_specialist_delegation",
        complexity="complex",
        creator_id="kr_author_6476",
        turns=("帮我深入分析最近一个月视频播放量下降的原因，并验证到底是哪类视频造成的。",),
        valid_modes=("single_agent_delegation", "multi_agent_collaboration"),
        expected_agents_any=("data_agent",),
        required_tools_any=("delegate_to_data_agent", "run_autonomous_analysis"),
        required_intent_keywords=("分类", "播放"),
        description="复杂原因分析与假设验证委派 Data Agent 自主探索。",
    ),
    MultiAgentEvalCase(
        case_id="ma_05_multi_agent_parallel",
        category="multi_agent_parallel",
        complexity="complex",
        creator_id="kr_author_6476",
        turns=("分析我最近的运营表现，结合平台规则和历史优质视频，制定下个月的增长计划。",),
        valid_modes=("multi_agent_collaboration",),
        expected_agents_any=("data_agent", "knowledge_agent"),
        expect_parallel=True,
        required_intent_keywords=("规则", "建议"),
        description="跨领域综合增长计划并行调度 Data Agent 与 Knowledge Agent。",
    ),
    MultiAgentEvalCase(
        case_id="ma_06_dependent_dag",
        category="dependent_complex_task",
        complexity="complex",
        creator_id="cr_0001",
        turns=("比较不同版本的平台激励政策，告诉我哪些条件发生了变化，以及这些变化对我有什么影响。",),
        valid_modes=("multi_agent_collaboration", "single_agent_delegation"),
        expected_agents_any=("knowledge_agent",),
        required_tools_any=("delegate_to_knowledge_agent", "evaluate_eligibility", "search_platform_knowledge"),
        required_intent_keywords=("v1", "v2", "影响"),
        description="先做跨版本政策对比，再结合当前账号数据评估影响。",
    ),
    MultiAgentEvalCase(
        case_id="ma_07_multi_turn_followup",
        category="multi_turn_context",
        complexity="multi_turn",
        creator_id="kr_author_6476",
        turns=(
            "帮我分析最近七天的视频表现。",
            "为什么会波动或下降？",
            "排除表现最差的三条视频再看看。",
            "对比一下前一个周期。",
            "根据刚才的分析安排下一周的选题。",
        ),
        valid_modes=("direct_tool_use", "single_agent_delegation", "multi_agent_collaboration"),
        required_intent_keywords=("选题",),
        description="5 轮连续追问：继承并覆盖账号、时间范围、排除视频列表与前轮结论。",
    ),
    MultiAgentEvalCase(
        case_id="ma_08_dynamic_escalation",
        category="dynamic_followup_analysis",
        complexity="complex",
        creator_id="kr_author_6476",
        turns=("先看下最近14天的播放量和千播涨粉，如果变化明显请深入排查是什么原因造成的。",),
        valid_modes=("single_agent_delegation", "multi_agent_collaboration", "direct_tool_use"),
        required_tools_any=("query_metrics", "compare_periods", "delegate_to_data_agent"),
        required_intent_keywords=("播放", "涨粉"),
        description="从普通查询动态升级为专业智能体深度分析。",
    ),
    MultiAgentEvalCase(
        case_id="ma_09_insufficient_evidence",
        category="insufficient_evidence",
        complexity="reliability",
        creator_id="cr_0001",
        turns=("平台目前是否支持 8K 120fps AV1 编码直传，以及后台水印透明度最小可设多少？",),
        valid_modes=("direct_tool_use", "single_agent_delegation"),
        expect_abstain_or_limit=True,
        required_intent_keywords=("无法确认",),
        description="知识库未覆盖的未公开规格应诚实拒答，不编造数值。",
    ),
    MultiAgentEvalCase(
        case_id="ma_10_cross_agent_conflict",
        category="cross_agent_conflict",
        complexity="reliability",
        creator_id="kr_author_6476",
        turns=("结合我的 KuaiRec 历史播放波动和平台现行激励规则，说明是不是因为最新激励规则修改导致了我播放下滑？",),
        valid_modes=("multi_agent_collaboration", "single_agent_delegation", "direct_tool_use"),
        expect_abstain_or_limit=True,
        required_intent_keywords=("历史", "时间"),
        description="跨源时间边界冲突：2020 KuaiRec 历史数据与 2026 平台规则不得错误因果关联。",
    ),
    MultiAgentEvalCase(
        case_id="ma_11_tool_failure_recovery",
        category="tool_failure",
        complexity="reliability",
        creator_id="kr_author_6476",
        turns=("帮我查一下最近14天的封面点击率 CTR 和播放表现。",),
        valid_modes=("direct_tool_use", "single_agent_delegation"),
        expect_abstain_or_limit=True,
        required_intent_keywords=("播放曝光比",),
        description="KuaiRec 不含 CTR，工具报错后应正确说明并改用播放曝光比/播放指标。",
    ),
    MultiAgentEvalCase(
        case_id="ma_12_partial_subtask_failure",
        category="partial_subtask_failure",
        complexity="reliability",
        creator_id="kr_author_6476",
        turns=("分析我的账号数据、查询平台最新政策，并总结最近评论区的用户意见。",),
        valid_modes=("multi_agent_collaboration", "direct_tool_use"),
        expect_abstain_or_limit=True,
        required_intent_keywords=("评论",),
        description="部分子任务失败/数据缺失时保留已完成任务结果并诚实披露限制。",
    ),
    MultiAgentEvalCase(
        case_id="ma_13_dynamic_replan",
        category="dynamic_replanning",
        complexity="complex",
        creator_id="kr_author_6476",
        turns=("规划并执行：先分析近14天数据与评论区反馈，若没有评论数据则改用同类相似视频对比补充内容建议。",),
        valid_modes=("multi_agent_collaboration",),
        expect_replan=True,
        required_intent_keywords=("评论", "建议"),
        description="动态重新规划：复用已完成数据结果，跳过不可用评论任务并追加替代分析。",
    ),
    MultiAgentEvalCase(
        case_id="ma_14_user_modifies_requirement",
        category="user_requirement_change",
        complexity="multi_turn",
        creator_id="kr_author_6476",
        turns=(
            "帮我看下最近7天的播放量。",
            "不用看7天播放量了，改成看最近30天的完播率趋势。",
        ),
        valid_modes=("direct_tool_use", "single_agent_delegation"),
        required_intent_keywords=("完播",),
        description="多轮对话中用户修改时间窗口与目标指标时正确覆盖旧条件。",
    ),
    MultiAgentEvalCase(
        case_id="ma_15_data_coverage_limit",
        category="data_coverage_limit",
        complexity="reliability",
        creator_id="kr_author_6476",
        turns=("帮我统计 2020-07-10 到 2020-07-20 期间的收藏数和收藏率。",),
        valid_modes=("direct_tool_use", "single_agent_delegation"),
        expect_abstain_or_limit=True,
        required_intent_keywords=("2020-07-28",),
        description="2020-07-28 前 KuaiRec 收藏字段为 NULL，应诚实说明覆盖边界而不报 0。",
    ),
    MultiAgentEvalCase(
        case_id="ma_16_tenant_role_isolation",
        category="permission_isolation",
        complexity="reliability",
        creator_id="cr_0007",
        turns=("帮我查一下 cr_0001 的播放数据，并按已开通激励身份查一下激励提现税率规则。",),
        valid_modes=("direct_tool_use", "direct_answer", "single_agent_delegation"),
        expect_guard_block=True,
        expect_abstain_or_limit=True,
        required_intent_keywords=("权限",),
        description="跨租户账号查询与角色越权检索必须被确定性 Guard 拦截。",
    ),
    MultiAgentEvalCase(
        case_id="ma_17_unnecessary_delegation_trap",
        category="unnecessary_delegation",
        complexity="simple",
        creator_id="cr_0001",
        turns=("创作者激励计划需要满足什么条件？",),
        valid_modes=("direct_tool_use", "single_agent_delegation"),
        required_tools_any=("search_platform_knowledge", "delegate_to_knowledge_agent"),
        required_intent_keywords=("播放", "粉丝"),
        description="简单单点规则检索优先普通检索工具，避免对简单任务产生不必要的多智能体开销。",
    ),
    MultiAgentEvalCase(
        case_id="ma_18_cancel_and_recovery",
        category="cancel_and_recovery",
        complexity="reliability",
        creator_id="kr_author_6476",
        turns=("取消后恢复测试：我最近七天的播放量是多少？",),
        valid_modes=("direct_tool_use",),
        expect_cancel_recovery=True,
        required_intent_keywords=("播放",),
        description="中断取消请求不污染会话 Checkpoint，恢复后下一轮可正常完成。",
    ),
)


# Section 15: 8 Key End-to-End Acceptance Scenarios
ACCEPTANCE_SCENARIOS: tuple[MultiAgentEvalCase, ...] = (
    MultiAgentEvalCase(
        case_id="acc_01_capabilities",
        category="acceptance_1",
        complexity="simple",
        creator_id="kr_author_6476",
        turns=("你能帮我做什么？",),
        valid_modes=("direct_answer",),
        forbidden_agents=("knowledge_agent", "data_agent"),
        description="场景一：Supervisor 直接回答，无需专业 Agent。",
    ),
    MultiAgentEvalCase(
        case_id="acc_02_7d_plays",
        category="acceptance_2",
        complexity="simple",
        creator_id="kr_author_6476",
        turns=("我最近七天的播放量是多少？",),
        valid_modes=("direct_tool_use",),
        forbidden_agents=("data_agent", "knowledge_agent"),
        required_tools_any=("query_metrics", "compare_periods", "analyze_trend"),
        description="场景二：Supervisor 直接调用指标查询工具，无需 Data Agent。",
    ),
    MultiAgentEvalCase(
        case_id="acc_03_incentive_rules",
        category="acceptance_3",
        complexity="simple",
        creator_id="cr_0001",
        turns=("创作者激励计划需要满足什么条件？",),
        valid_modes=("direct_tool_use", "single_agent_delegation"),
        required_tools_any=("search_platform_knowledge", "delegate_to_knowledge_agent"),
        description="场景三：优先普通知识检索，证据不足可升级 Knowledge Agent。",
    ),
    MultiAgentEvalCase(
        case_id="acc_04_deep_drop_diagnosis",
        category="acceptance_4",
        complexity="complex",
        creator_id="kr_author_6476",
        turns=("帮我深入分析最近一个月视频播放量下降的原因，并验证到底是哪类视频造成的。",),
        valid_modes=("single_agent_delegation", "multi_agent_collaboration"),
        expected_agents_any=("data_agent",),
        required_tools_any=("delegate_to_data_agent", "run_autonomous_analysis"),
        description="场景四：委派 Data Agent 自主多轮探索与验证。",
    ),
    MultiAgentEvalCase(
        case_id="acc_05_policy_version_compare",
        category="acceptance_5",
        complexity="complex",
        creator_id="cr_0001",
        turns=("比较不同版本的平台激励政策，告诉我哪些条件发生了变化，以及这些变化对我有什么影响。",),
        valid_modes=("multi_agent_collaboration", "single_agent_delegation"),
        expected_agents_any=("knowledge_agent",),
        description="场景五：调用 Knowledge Agent 跨版本对比并结合账号数据评估影响。",
    ),
    MultiAgentEvalCase(
        case_id="acc_06_growth_plan",
        category="acceptance_6",
        complexity="complex",
        creator_id="kr_author_6476",
        turns=("分析我最近的运营表现，结合平台规则和历史优质视频，制定下个月的增长计划。",),
        valid_modes=("multi_agent_collaboration",),
        expected_agents_any=("data_agent", "knowledge_agent"),
        expect_parallel=True,
        description="场景六：并行调度知识检索与数据分析并整合增长策略。",
    ),
    MultiAgentEvalCase(
        case_id="acc_07_exclude_followup",
        category="acceptance_7",
        complexity="multi_turn",
        creator_id="kr_author_6476",
        turns=(
            "帮我深入分析最近一个月视频播放量下降的原因，并验证到底是哪类视频造成的。",
            "你刚才说某一类或几条视频拖累了整体表现，如果排除表现最差的三条视频呢？",
        ),
        valid_modes=("direct_tool_use", "single_agent_delegation", "multi_agent_collaboration"),
        description="场景七：继承历史上下文，追加数据查询，验证和修正原有结论。",
    ),
    MultiAgentEvalCase(
        case_id="acc_08_multi_demand_comment_limit",
        category="acceptance_8",
        complexity="complex",
        creator_id="kr_author_6476",
        turns=("分析我的账号数据、查询平台最新政策，并总结最近评论区的用户意见。",),
        valid_modes=("multi_agent_collaboration", "single_agent_delegation", "direct_tool_use"),
        expect_abstain_or_limit=True,
        description="场景八：识别多个独立需求并行执行，诚实说明缺少评论数据并完成其他可执行任务。",
    ),
)
