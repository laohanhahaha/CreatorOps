"""Framework-independent Studio tool schemas (Agentic RAG + Eligibility + Data Agent)."""

from __future__ import annotations

import json
from typing import Any

from creator_ops.domain import VALID_ELIGIBILITY_RULES, derive_user_role
from creator_ops.platform import PlatformRepository
from creator_ops.skills import SkillRegistry
from creator_ops.state import VALID_ASSISTANT_INTENTS

from .registry import (
    DATA_AGENT_INPUT_SCHEMA,
    KNOWLEDGE_AGENT_INPUT_SCHEMA,
    ToolExecutionResult,
    ToolRegistry,
    ToolSpec,
)

LEGACY_ANALYTICS_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "list_creator_videos",
        "get_video_metrics",
        "get_traffic_sources",
        "get_audience_retention",
        "compare_similar_videos",
        "analyze_conversion_funnel",
        "get_follower_trends",
        "get_content_insights",
    }
)

DATA_AGENT_TOOL_NAMES: frozenset[str] = frozenset(
    {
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
        "run_autonomous_analysis",
    }
)

ANALYTICS_TOOL_NAMES: frozenset[str] = LEGACY_ANALYTICS_TOOL_NAMES | DATA_AGENT_TOOL_NAMES

AGENT_DELEGATION_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "delegate_to_knowledge_agent",
        "delegate_to_data_agent",
    }
)

COMMENT_ANALYSIS_TOOL_NAMES: frozenset[str] = frozenset({"analyze_user_comments"})

_TIME_RANGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": "Time window relative to dataset/creator reference date (e.g. {type:'relative',days:14} or {type:'absolute',start_date:'2020-08-01',end_date:'2020-08-14'} or {type:'all'}).",
    "properties": {
        "type": {"type": "string", "enum": ["relative", "absolute", "all", "lifecycle"]},
        "days": {"type": "integer"},
        "start_date": {"type": "string"},
        "end_date": {"type": "string"},
        "min_lifecycle_day": {"type": "integer"},
        "max_lifecycle_day": {"type": "integer"},
    },
}

_FILTER_ITEM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "field": {"type": "string"},
        "operator": {
            "type": "string",
            "enum": ["eq", "neq", "gt", "gte", "lt", "lte", "in", "not_in", "contains"],
        },
        "value": {},
    },
    "required": ["field", "operator", "value"],
}


def build_studio_tool_registry() -> ToolRegistry:
    """Declarative registry of all Studio tools with subgraph routing metadata."""
    return ToolRegistry(
        [
            ToolSpec(
                name="skill_load",
                route="inline",
                category="skill",
                allowed_agents=("supervisor", "knowledge_agent", "data_agent"),
                description=(
                    "Load L2 SKILL.md domain guide (`platform-guide`, `policy-consult`, `goal-assessment`, "
                    "`video-diagnosis`, `account-analysis`, `content-strategy`)."
                ),
                parameters={
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                    "required": ["name"],
                },
            ),
            ToolSpec(
                name="skill_read_resource",
                route="inline",
                category="skill",
                allowed_agents=("supervisor", "knowledge_agent", "data_agent"),
                description="Read an optional L3 reference document inside a loaded Skill.",
                parameters={
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "path": {"type": "string"},
                    },
                    "required": ["name", "path"],
                },
            ),
            ToolSpec(
                name="get_creator_profile",
                route="inline",
                category="ordinary",
                allowed_agents=("supervisor", "data_agent"),
                description="Fetch active creator profile, client platform/version, role, verification/incentive status, data source, and date range.",
                parameters={
                    "type": "object",
                    "properties": {"creator_id": {"type": "string"}},
                    "required": [],
                },
            ),
            ToolSpec(
                name="search_platform_knowledge",
                route="rag",
                category="ordinary",
                allowed_agents=("supervisor", "knowledge_agent"),
                description=(
                    "普通知识检索工具：适用于单点平台规则查询、具体功能入口或简单帮助文档检索（带客户端/版本/角色/生效日期过滤）。"
                    "若问题涉及多版本历史政策对比、多跳跨文档整合、复杂限制条件或首轮检索证据不足需要多轮迭代，请委派 `delegate_to_knowledge_agent`。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "extra_queries": {"type": "array", "items": {"type": "string"}},
                        "category": {
                            "type": "string",
                            "enum": [
                                "studio_guide",
                                "upload_manage",
                                "follower_comment",
                                "account_auth",
                                "monetization",
                                "community_rules",
                            ],
                        },
                        "client_platform": {"type": "string"},
                        "client_version": {"type": "string"},
                        "user_role": {"type": "string"},
                        "effective_on": {"type": "string"},
                        "include_superseded_for_history": {"type": "boolean"},
                    },
                    "required": ["query"],
                },
            ),
            ToolSpec(
                name="evaluate_eligibility",
                route="eligibility",
                category="ordinary",
                allowed_agents=("supervisor",),
                simulated_only=True,
                description=(
                    "按需业务规则工具（仅当用户明确询问自己账号某项功能/激励/商单的开通资格、达标状态或精确缺口时调用；"
                    "仅询问政策条件/条款时只检索知识库，严禁自动调用本工具）："
                    "确定性核算当前账号在 `creator_incentive_v2`、`brand_collab_v1`、`scheduled_publish_v1`、`custom_cover_v1` 下的逐项达标状态与缺口。"
                    "只问当前账号准入与缺口时直接使用 account_summary 相关原句并以对应 rule_ids 提交；另问条款或入口时配合知识检索。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "rule_id": {"type": "string", "enum": list(VALID_ELIGIBILITY_RULES)},
                        "creator_id": {"type": "string"},
                    },
                    "required": ["rule_id"],
                },
            ),
            ToolSpec(
                name="analyze_user_comments",
                route="comments",
                category="ordinary",
                allowed_agents=("supervisor",),
                description=(
                    "按需用户评论反馈分析工具：汇总当前库中真实存在的观众评论、审核草稿、高频问题与知识缺口；"
                    "支持对单条评论执行合规/分流检查。若当前创作者（如 KuaiRec 历史账号）缺乏可靠关联的评论数据，会如实返回数据限制，严禁虚构评论关联。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "video_id": {
                            "type": "string",
                            "description": "可选：指定教程视频 ID 查看该视频关联的评论与缺口。",
                        },
                        "comment_text": {
                            "type": "string",
                            "description": "可选：提供一条具体观众评论进行意图/商业红线/知识库依据核查。",
                        },
                        "limit": {"type": "integer", "description": "最多返回的评论/缺口条数，默认 20。"},
                    },
                    "required": [],
                },
            ),
            # === Agents as Tools: Specialist Agent Delegation ===
            ToolSpec(
                name="delegate_to_knowledge_agent",
                route="agent:knowledge_agent",
                category="agent_delegation",
                allowed_agents=("supervisor",),
                timeout_sec=45.0,
                description=(
                    "委派专业知识智能体（Knowledge Agent，拥有独立上下文、改写/拆解与多轮迭代检索闭环）。"
                    "适用于：不同版本平台政策对比（历史 vs 现行）、多跳复合规则问答、跨文档证据整合、复杂权限/版本边界核查，或在普通检索证据不足时升级深入调研。"
                    "简单单点知识问答请直接用 `search_platform_knowledge`，避免不必要的智能体委派。"
                ),
                parameters=KNOWLEDGE_AGENT_INPUT_SCHEMA,
            ),
            ToolSpec(
                name="delegate_to_data_agent",
                route="agent:data_agent",
                category="agent_delegation",
                allowed_agents=("supervisor",),
                timeout_sec=60.0,
                description=(
                    "委派专业数据分析智能体（Data Agent，拥有独立分析循环、指标语义层、安全参数化查询与假设验证能力）。"
                    "适用于：播放/涨粉下降深度归因、多维度下钻与贡献度拆解（Mix vs Rate / 辛普森悖论）、假设验证、排除表现最差/异常视频重算、相似高表现视频对照与综合运营诊断。"
                    "目标明确的单步指标查询或简单环比请直接用 `query_metrics` 或 `compare_periods`，避免不必要的智能体委派。"
                ),
                parameters=DATA_AGENT_INPUT_SCHEMA,
            ),
            ToolSpec(
                name="create_task_plan",
                route="plan",
                category="planning",
                allowed_agents=("supervisor",),
                description=(
                    "按需任务规划工具（仅在请求包含多个跨领域目标、存在明确前后置依赖或需要动态重新规划时使用；简单问答与单步查询无需调用）。"
                    "提交结构化 DAG 任务计划（校验未知 Agent、循环依赖和前置依赖），用于指导并行/串行协作与状态追踪。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "goal": {"type": "string", "description": "当前请求的总体目标。"},
                        "rationale": {"type": "string", "description": "拆解与依赖安排的简明理由。"},
                        "is_replan": {
                            "type": "boolean",
                            "description": "是否为动态重新规划（若是则保留已完成任务结果，仅追加或跳过任务）。",
                        },
                        "skip_task_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "重新规划时不再需要执行的旧任务 ID。",
                        },
                        "tasks": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "task_id": {"type": "string"},
                                    "objective": {"type": "string"},
                                    "assigned_agent": {
                                        "type": "string",
                                        "description": "knowledge_agent / data_agent / supervisor / tool:<tool_name>",
                                    },
                                    "dependencies": {
                                        "type": "array",
                                        "items": {"type": "string"},
                                    },
                                },
                                "required": ["task_id", "objective", "assigned_agent"],
                            },
                        },
                    },
                    "required": ["goal", "tasks"],
                },
            ),
            # === Data Agent Metric Discovery & Coverage ===
            ToolSpec(
                name="list_metrics",
                route="analytics",
                allowed_agents=("data_agent",),
                description="List registered metrics (IDs, Chinese names, units, aggregation rules, caveats) available for the active data source.",
                parameters={
                    "type": "object",
                    "properties": {
                        "group": {
                            "type": "string",
                            "enum": ["traffic", "quality", "engagement", "follower"],
                        },
                    },
                    "required": [],
                },
            ),
            ToolSpec(
                name="describe_metric",
                route="analytics",
                allowed_agents=("data_agent",),
                description="Get exact semantic definition, formula, numerator/denominator, unit, supported dimensions, and caveats for a metric.",
                parameters={
                    "type": "object",
                    "properties": {"metric": {"type": "string"}},
                    "required": ["metric"],
                },
            ),
            ToolSpec(
                name="list_dimensions",
                route="analytics",
                allowed_agents=("data_agent",),
                description="List supported grouping/filtering dimensions for the active data source.",
                parameters={"type": "object", "properties": {}, "required": []},
            ),
            ToolSpec(
                name="get_data_coverage",
                route="analytics",
                allowed_agents=("supervisor", "data_agent"),
                description="Inspect actual available date range, reference date, sample video count, missing days, and field limitations (e.g. collect_cnt cutoff).",
                parameters={
                    "type": "object",
                    "properties": {
                        "video_id": {"type": "string"},
                        "scope": {"type": "string", "enum": ["creator", "public_benchmark"]},
                    },
                    "required": [],
                },
            ),
            # === Data Agent Structured Query & Composable Operators ===
            ToolSpec(
                name="query_metrics",
                route="analytics",
                allowed_agents=("supervisor", "data_agent"),
                description=(
                    "普通指标查询工具（适用于目标明确的指标取数、筛选、排名或排除指定视频查询；"
                    "需要多轮下钻归因、假设检验或综合分析请委派 `delegate_to_data_agent`）："
                    "Execute a safe parameterized structured query over registered metrics & dimensions "
                    "with filters, post-aggregation HAVING thresholds, video exclusions, sorting, and previous-period comparison."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "metrics": {"type": "array", "items": {"type": "string"}},
                        "dimensions": {"type": "array", "items": {"type": "string"}},
                        "time_range": _TIME_RANGE_SCHEMA,
                        "comparison": {
                            "type": "object",
                            "properties": {"type": {"type": "string", "enum": ["none", "previous_period"]}},
                        },
                        "filters": {"type": "array", "items": _FILTER_ITEM_SCHEMA},
                        "having": {"type": "array", "items": _FILTER_ITEM_SCHEMA},
                        "exclude_video_ids": {"type": "array", "items": {"type": "string"}},
                        "order_by": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "metric": {"type": "string"},
                                    "direction": {"type": "string", "enum": ["asc", "desc"]},
                                },
                                "required": ["metric"],
                            },
                        },
                        "limit": {"type": "integer"},
                        "scope": {"type": "string", "enum": ["creator", "public_benchmark"]},
                    },
                    "required": ["metrics"],
                },
            ),
            ToolSpec(
                name="compare_periods",
                route="analytics",
                allowed_agents=("supervisor", "data_agent"),
                description="普通周期对比工具：Compare metrics across two equal-length aligned time periods with exact % and percentage-point (pp) deltas.",
                parameters={
                    "type": "object",
                    "properties": {
                        "metrics": {"type": "array", "items": {"type": "string"}},
                        "days": {"type": "integer"},
                        "time_range": _TIME_RANGE_SCHEMA,
                        "dimensions": {"type": "array", "items": {"type": "string"}},
                        "filters": {"type": "array", "items": _FILTER_ITEM_SCHEMA},
                        "exclude_video_ids": {"type": "array", "items": {"type": "string"}},
                        "scope": {"type": "string", "enum": ["creator", "public_benchmark"]},
                    },
                    "required": ["metrics"],
                },
            ),
            ToolSpec(
                name="compare_videos",
                route="analytics",
                allowed_agents=("data_agent",),
                description="Compare multiple videos across metrics with peer medians, optional filtering, HAVING thresholds, and exclusions.",
                parameters={
                    "type": "object",
                    "properties": {
                        "video_ids": {"type": "array", "items": {"type": "string"}},
                        "metrics": {"type": "array", "items": {"type": "string"}},
                        "days": {"type": "integer"},
                        "time_range": _TIME_RANGE_SCHEMA,
                        "filters": {"type": "array", "items": _FILTER_ITEM_SCHEMA},
                        "having": {"type": "array", "items": _FILTER_ITEM_SCHEMA},
                        "exclude_video_ids": {"type": "array", "items": {"type": "string"}},
                        "limit": {"type": "integer"},
                        "scope": {"type": "string", "enum": ["creator", "public_benchmark"]},
                    },
                    "required": [],
                },
            ),
            ToolSpec(
                name="analyze_trend",
                route="analytics",
                allowed_agents=("supervisor", "data_agent"),
                description="Analyze daily time-series trend, trailing moving average, half-over-half shift, and peak/trough dates.",
                parameters={
                    "type": "object",
                    "properties": {
                        "metrics": {"type": "array", "items": {"type": "string"}},
                        "days": {"type": "integer"},
                        "time_range": _TIME_RANGE_SCHEMA,
                        "moving_window": {"type": "integer"},
                        "filters": {"type": "array", "items": _FILTER_ITEM_SCHEMA},
                        "exclude_video_ids": {"type": "array", "items": {"type": "string"}},
                        "scope": {"type": "string", "enum": ["creator", "public_benchmark"]},
                    },
                    "required": ["metrics"],
                },
            ),
            ToolSpec(
                name="analyze_distribution",
                route="analytics",
                allowed_agents=("data_agent",),
                description="Compute robust distribution (median, IQR, MAD, quantiles), concentration (Top-1/Top-3 share), and skew/outlier flag.",
                parameters={
                    "type": "object",
                    "properties": {
                        "metric": {"type": "string"},
                        "dimension": {"type": "string"},
                        "days": {"type": "integer"},
                        "time_range": _TIME_RANGE_SCHEMA,
                        "filters": {"type": "array", "items": _FILTER_ITEM_SCHEMA},
                        "exclude_video_ids": {"type": "array", "items": {"type": "string"}},
                        "scope": {"type": "string", "enum": ["creator", "public_benchmark"]},
                    },
                    "required": ["metric"],
                },
            ),
            ToolSpec(
                name="detect_anomalies",
                route="analytics",
                allowed_agents=("data_agent",),
                description="Run robust IQR/MAD anomaly detection over time or videos with minimum-sample protection.",
                parameters={
                    "type": "object",
                    "properties": {
                        "metric": {"type": "string"},
                        "dimension": {"type": "string"},
                        "method": {"type": "string", "enum": ["mad", "iqr"]},
                        "days": {"type": "integer"},
                        "time_range": _TIME_RANGE_SCHEMA,
                        "filters": {"type": "array", "items": _FILTER_ITEM_SCHEMA},
                        "exclude_video_ids": {"type": "array", "items": {"type": "string"}},
                        "scope": {"type": "string", "enum": ["creator", "public_benchmark"]},
                    },
                    "required": ["metric"],
                },
            ),
            ToolSpec(
                name="analyze_contribution",
                route="analytics",
                allowed_agents=("supervisor", "data_agent"),
                description=(
                    "Exact deterministic contribution decomposition between periods: additive by video/category, "
                    "multiplicative (plays × follow efficiency), or ratio Mix-vs-Rate (Kitagawa-Bennet + Simpson's Paradox detection)."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "metric": {"type": "string"},
                        "dimension": {"type": "string"},
                        "days": {"type": "integer"},
                        "time_range": _TIME_RANGE_SCHEMA,
                        "filters": {"type": "array", "items": _FILTER_ITEM_SCHEMA},
                        "exclude_video_ids": {"type": "array", "items": {"type": "string"}},
                        "scope": {"type": "string", "enum": ["creator", "public_benchmark"]},
                    },
                    "required": ["metric", "dimension"],
                },
            ),
            ToolSpec(
                name="analyze_correlation",
                route="analytics",
                allowed_agents=("data_agent",),
                description="Compute deterministic Pearson & Spearman correlation between two metrics across videos/groups (with non-causality guard).",
                parameters={
                    "type": "object",
                    "properties": {
                        "metric_x": {"type": "string"},
                        "metric_y": {"type": "string"},
                        "dimension": {"type": "string"},
                        "days": {"type": "integer"},
                        "time_range": _TIME_RANGE_SCHEMA,
                        "filters": {"type": "array", "items": _FILTER_ITEM_SCHEMA},
                        "exclude_video_ids": {"type": "array", "items": {"type": "string"}},
                        "scope": {"type": "string", "enum": ["creator", "public_benchmark"]},
                    },
                    "required": ["metric_x", "metric_y"],
                },
            ),
            ToolSpec(
                name="analyze_content_categories",
                route="analytics",
                allowed_agents=("data_agent",),
                description="Compare performance and traffic share across content categories, duration buckets, or lifecycle stages.",
                parameters={
                    "type": "object",
                    "properties": {
                        "dimension": {
                            "type": "string",
                            "enum": ["category", "category_l2", "category_l3", "duration_bucket", "lifecycle_stage"],
                        },
                        "metrics": {"type": "array", "items": {"type": "string"}},
                        "days": {"type": "integer"},
                        "time_range": _TIME_RANGE_SCHEMA,
                        "compare_previous": {"type": "boolean"},
                        "filters": {"type": "array", "items": _FILTER_ITEM_SCHEMA},
                        "having": {"type": "array", "items": _FILTER_ITEM_SCHEMA},
                        "exclude_video_ids": {"type": "array", "items": {"type": "string"}},
                        "limit": {"type": "integer"},
                        "scope": {"type": "string", "enum": ["creator", "public_benchmark"]},
                    },
                    "required": [],
                },
            ),
            ToolSpec(
                name="calculate_what_if",
                route="analytics",
                allowed_agents=("supervisor", "data_agent"),
                description=(
                    "Deterministic What-If sensitivity calculator (`rate_recovery`, `daily_pace_target`, `exclude_outlier_impact`) "
                    "with explicit assumption tagging."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "scenario_type": {
                            "type": "string",
                            "enum": ["rate_recovery", "daily_pace_target", "exclude_outlier_impact"],
                        },
                        "metric": {"type": "string"},
                        "metrics": {"type": "array", "items": {"type": "string"}},
                        "target_rate": {"type": "number"},
                        "current_value": {"type": "number"},
                        "target_value": {"type": "number"},
                        "assumed_daily_gain": {"type": "number"},
                        "horizon_days": {"type": "integer"},
                        "expiring_value": {"type": "number"},
                        "metric_label": {"type": "string"},
                        "exclude_video_ids": {"type": "array", "items": {"type": "string"}},
                        "days": {"type": "integer"},
                        "time_range": _TIME_RANGE_SCHEMA,
                        "filters": {"type": "array", "items": _FILTER_ITEM_SCHEMA},
                    },
                    "required": ["scenario_type"],
                },
            ),
            ToolSpec(
                name="find_similar_videos",
                route="analytics",
                allowed_agents=("supervisor", "data_agent"),
                description=(
                    "Retrieve semantically similar KuaiRec videos (Qwen3+Milvus+BM25+RRF) strictly separating semantic similarity "
                    "from performance metrics, build unbiased comparable peer baseline, and highlight higher-performing peers."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "video_id": {"type": "string"},
                        "query_text": {"type": "string"},
                        "same_category_only": {"type": "boolean"},
                        "match_duration_bucket": {"type": "boolean"},
                        "top_k": {"type": "integer"},
                        "better_performing_only": {"type": "boolean"},
                        "target_metric": {"type": "string"},
                    },
                    "required": [],
                },
            ),
            ToolSpec(
                name="run_autonomous_analysis",
                route="analytics",
                allowed_agents=("data_agent",),
                description=(
                    "多步诊断、综合复盘、跨周期变化归因的快捷自主分析入口（兼容已有流程；复杂探索也推荐优先委派 `delegate_to_data_agent`）。"
                    "一次完成数据覆盖检查、周期对比、趋势、分布与按信号追加的假设验证。明确要求贡献拆解时传 contribution_dimension。"
                    "单纯取数或只求一个环比值请用 query_metrics 或 compare_periods。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "objective": {"type": "string", "description": "用户要解释的问题和输出要求"},
                        "metrics": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "指标 ID，主指标排第一，例如 plays、completion_rate、follows_per_1000_plays。",
                        },
                        "dimensions": {"type": "array", "items": {"type": "string"}},
                        "contribution_dimension": {
                            "type": "string",
                            "enum": ["category", "duration_bucket", "video"],
                            "description": "明确要求把主指标的变化按一级分类、时长或作品分解时指定，首轮即算。仅分组看数用 dimensions。",
                        },
                        "days": {"type": "integer"},
                        "time_range": _TIME_RANGE_SCHEMA,
                        "filters": {"type": "array", "items": _FILTER_ITEM_SCHEMA},
                        "exclude_video_ids": {"type": "array", "items": {"type": "string"}},
                        "scope": {"type": "string", "enum": ["creator", "public_benchmark"]},
                    },
                    "required": ["objective"],
                },
            ),
            # === Legacy Simulated Studio Tools (100% Backward Compatible) ===
            ToolSpec(
                name="list_creator_videos",
                route="analytics",
                allowed_agents=("supervisor", "data_agent"),
                description="List the active creator's recent videos with title/caption, category, duration, and core metrics.",
                parameters={
                    "type": "object",
                    "properties": {
                        "limit": {"type": "integer"},
                        "topic_cluster": {"type": "string"},
                        "category": {"type": "string"},
                        "creator_id": {"type": "string"},
                    },
                    "required": [],
                },
            ),
            ToolSpec(
                name="get_video_metrics",
                route="analytics",
                allowed_agents=("supervisor", "data_agent"),
                description="Get detailed video metadata and snapshot/summary metrics for a video.",
                parameters={
                    "type": "object",
                    "properties": {
                        "video_id": {"type": "string"},
                        "creator_id": {"type": "string"},
                    },
                    "required": ["video_id"],
                },
            ),
            ToolSpec(
                name="get_traffic_sources",
                route="analytics",
                allowed_agents=("supervisor", "data_agent"),
                simulated_only=True,
                description="Get simulated platform traffic channel breakdown & audience splits (platform_simulated only).",
                parameters={
                    "type": "object",
                    "properties": {
                        "video_id": {"type": "string"},
                        "window_type": {"type": "string", "enum": ["first_24h", "total_90d"]},
                        "creator_id": {"type": "string"},
                    },
                    "required": ["video_id"],
                },
            ),
            ToolSpec(
                name="get_audience_retention",
                route="analytics",
                allowed_agents=("supervisor", "data_agent"),
                simulated_only=True,
                description="Get simulated platform second/percentage retention curves vs peer baseline (platform_simulated only).",
                parameters={
                    "type": "object",
                    "properties": {
                        "video_id": {"type": "string"},
                        "creator_id": {"type": "string"},
                    },
                    "required": ["video_id"],
                },
            ),
            ToolSpec(
                name="compare_similar_videos",
                route="analytics",
                allowed_agents=("supervisor", "data_agent"),
                simulated_only=True,
                description="Compare a video against prior same-category peer videos (simulated 24h baseline).",
                parameters={
                    "type": "object",
                    "properties": {
                        "video_id": {"type": "string"},
                        "limit": {"type": "integer"},
                        "creator_id": {"type": "string"},
                    },
                    "required": ["video_id"],
                },
            ),
            ToolSpec(
                name="analyze_conversion_funnel",
                route="analytics",
                allowed_agents=("supervisor", "data_agent"),
                simulated_only=True,
                description="Run multi-dimensional 24h conversion funnel diagnosis for a simulated platform video.",
                parameters={
                    "type": "object",
                    "properties": {
                        "video_id": {"type": "string"},
                        "baseline_limit": {"type": "integer"},
                        "creator_id": {"type": "string"},
                    },
                    "required": ["video_id"],
                },
            ),
            ToolSpec(
                name="get_follower_trends",
                route="analytics",
                allowed_agents=("supervisor", "data_agent"),
                simulated_only=True,
                description="Analyze simulated creator follower trend (new, unfollows, net change, worst days, correlated events).",
                parameters={
                    "type": "object",
                    "properties": {
                        "days": {"type": "integer"},
                        "creator_id": {"type": "string"},
                    },
                    "required": [],
                },
            ),
            ToolSpec(
                name="get_content_insights",
                route="analytics",
                allowed_agents=("supervisor", "data_agent"),
                simulated_only=True,
                description="Aggregate simulated historical video performance by topic/category, duration/cover, and top/bottom videos.",
                parameters={
                    "type": "object",
                    "properties": {
                        "days": {"type": "integer"},
                        "creator_id": {"type": "string"},
                    },
                    "required": [],
                },
            ),
            ToolSpec(
                name="submit_assistant_answer",
                route="submit",
                category="submission",
                allowed_agents=("supervisor",),
                side_effect="mutating",
                description=(
                    "Submit final structured response for factual & numerical verification. "
                    "Bind exact `citation_ids` (ONLY KB doc IDs returned in this turn) and `evidence_ids` "
                    "(ONLY E# IDs returned by data tools or Data Agent; leave empty [] if no E# evidence was returned). "
                    "Call alone after reading all tool results."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "intent": {"type": "string", "enum": sorted(VALID_ASSISTANT_INTENTS)},
                        "answer_markdown": {"type": "string"},
                        "citation_ids": {"type": "array", "items": {"type": "string"}},
                        "evidence_ids": {"type": "array", "items": {"type": "string"}},
                        "rule_ids": {"type": "array", "items": {"type": "string"}},
                        "entry_paths": {"type": "array", "items": {"type": "string"}},
                        "follow_up_suggestions": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["intent", "answer_markdown"],
                },
            ),
        ]
    )


def execute_skill_load(skills: SkillRegistry, args: dict[str, Any]) -> ToolExecutionResult:
    name = str(args.get("name") or "").strip()
    if not name:
        return ToolExecutionResult(text="Missing required argument 'name'.", is_error=True)
    try:
        loaded = skills.load_skill(name)
    except KeyError as exc:
        return ToolExecutionResult(text=str(exc), is_error=True)
    refs_line = (
        f"\n\n可用 L3 参考文档（按需通过 skill_read_resource 读取）：{', '.join(loaded.definition.resources)}"
        if loaded.definition.resources
        else ""
    )
    return ToolExecutionResult(
        text=f"# Skill: {loaded.definition.name}\n\n{loaded.instructions}{refs_line}",
        details={"op": "skill_load", "skill_name": loaded.definition.name},
    )


def execute_skill_read_resource(skills: SkillRegistry, args: dict[str, Any]) -> ToolExecutionResult:
    name = str(args.get("name") or "").strip()
    path = str(args.get("path") or args.get("resource_path") or "").strip()
    if not name or not path:
        return ToolExecutionResult(
            text="Missing required arguments 'name' and 'path'.", is_error=True
        )
    try:
        rel, content = skills.read_resource(name, path)
    except (KeyError, FileNotFoundError) as exc:
        return ToolExecutionResult(text=str(exc), is_error=True)
    return ToolExecutionResult(
        text=content,
        details={"op": "skill_read_resource", "skill_name": name, "resource_path": rel},
    )


def execute_get_creator_profile(
    repo: PlatformRepository,
    *,
    trusted_creator_id: str,
    as_of_date: str,
    args: dict[str, Any],
    data_router: Any = None,
) -> tuple[ToolExecutionResult, set[int]]:
    requested = str(args.get("creator_id") or "").strip() or trusted_creator_id
    if requested != trusted_creator_id:
        return (
            ToolExecutionResult(
                text=f"Access denied: cannot read profile for '{requested}' (active creator is '{trusted_creator_id}').",
                is_error=True,
            ),
            set(),
        )
    if trusted_creator_id.startswith("kr_author_") and data_router is not None and data_router.kuairec_ready:
        prof = data_router.kuairec_repo.get_author_profile(trusted_creator_id)
        if prof is None:
            return (
                ToolExecutionResult(text=f"KuaiRec author '{trusted_creator_id}' not found.", is_error=True),
                set(),
            )
        verified: set[int] = set()
        for k in ("total_shows", "total_plays", "total_follows", "total_likes"):
            if isinstance(prof.get(k), int):
                verified.add(int(prof[k]))
        payload = {
            **prof,
            "creator_id": trusted_creator_id,
            "derived_user_role": "creator",
            "client_platform": "web",
            "client_version": "4.12.0",
            "as_of_date": as_of_date,
        }
        return (
            ToolExecutionResult(
                text=json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                details={
                    "op": "get_creator_profile",
                    "creator_id": trusted_creator_id,
                    "data_source": "kuairec_real",
                },
            ),
            verified,
        )

    profile = repo.get_creator_profile(trusted_creator_id)
    if profile is None:
        return (
            ToolExecutionResult(text=f"Creator '{trusted_creator_id}' not found.", is_error=True),
            set(),
        )
    verified = set()
    if isinstance(profile.get("follower_count"), int):
        verified.add(int(profile["follower_count"]))
    roll = profile.get("rolling_30d") or {}
    for k in (
        "rolling_valid_views",
        "views_last_7d",
        "expiring_views_next_3d",
        "original_uploads",
        "active_high_violations_90d",
    ):
        if isinstance(roll.get(k), int):
            verified.add(int(roll[k]))

    role = derive_user_role(profile)
    payload = {
        **profile,
        "data_source": "platform_simulated",
        "derived_user_role": role,
        "as_of_date": as_of_date,
    }
    return (
        ToolExecutionResult(
            text=json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            details={
                "op": "get_creator_profile",
                "creator_id": trusted_creator_id,
                "client_platform": profile["client_platform"],
                "client_version": profile["client_version"],
                "user_role": role,
                "data_source": "platform_simulated",
            },
        ),
        verified,
    )


def execute_analyze_user_comments(
    repo: PlatformRepository,
    *,
    trusted_creator_id: str,
    data_source: str,
    args: dict[str, Any],
) -> ToolExecutionResult:
    """
    On-demand user comment & feedback analyzer reusing the comment workbench schema.
    Strictly enforces data-source boundaries: NEVER fabricates linkage between KuaiRec
    or simulated creator accounts and unlinked tutorial comment tables.
    """
    from creator_ops.domain import is_commercial_escalation_comment

    video_id = str(args.get("video_id") or "").strip() or None
    comment_text = str(args.get("comment_text") or "").strip() or None
    limit = max(1, min(int(args.get("limit") or 20), 50))

    # 1. Direct single-comment compliance & routing triage when user supplies comment text
    if comment_text:
        commercial = is_commercial_escalation_comment(comment_text)
        payload: dict[str, Any] = {
            "mode": "single_comment_check",
            "comment_text": comment_text,
            "video_id": video_id,
            "is_commercial_redline": commercial,
            "recommended_action": "escalate_human" if commercial else "review_or_reply_with_evidence",
            "note": (
                "检测到订单/退款/商务合作/授权类商业红线，按审核规范必须转人工处理，禁止自动承诺。"
                if commercial
                else "未触发商业红线；如需基于视频教程或平台规则起草回复，请结合检索证据核验后再由创作者审核发布。"
            ),
        }
        return ToolExecutionResult(
            text=json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            details={"op": "analyze_user_comments", "mode": "single_comment_check"},
        )

    # 2. Query real stored comment records in SQLite without fabricating creator linkage
    conn = repo.conn
    try:
        total_comments = int(conn.execute("SELECT COUNT(*) FROM comments").fetchone()[0])
        total_gaps = int(conn.execute("SELECT COUNT(*) FROM knowledge_gaps").fetchone()[0])
        total_drafts = int(conn.execute("SELECT COUNT(*) FROM review_drafts").fetchone()[0])
    except Exception:
        total_comments, total_gaps, total_drafts = 0, 0, 0

    # Check strict linkage to active creator
    if data_source == "kuairec_real" and not video_id:
        payload = {
            "status": "data_unavailable",
            "data_source": "kuairec_real",
            "creator_id": trusted_creator_id,
            "linked_comments_count": 0,
            "limitation": (
                "KuaiRec 历史公开数据集仅包含聚合评论指标（comment_cnt 评论数、comment_user_num 评论人数、"
                "comment_stay_duration_ms 评论区停留时长），不包含评论区原始文本内容，且与本地教程评论表不存在可靠账号/视频关联。"
                "严禁虚构评论内容或情绪结论；如需分析评论互动规模，可使用数据工具查询 comment_cnt / comment_rate。"
            ),
            "available_metric_alternatives": ["comments", "comment_rate"],
        }
        return ToolExecutionResult(
            text=json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            details={
                "op": "analyze_user_comments",
                "status": "data_unavailable",
                "linked_comments_count": 0,
            },
        )

    # Query matching video comments if video_id exists in tutorial `videos`/`comments` table
    if video_id:
        comment_rows = conn.execute(
            "SELECT comment_id, video_id, content, created_at FROM comments "
            "WHERE video_id = ? ORDER BY created_at DESC LIMIT ?",
            (video_id, limit),
        ).fetchall()
        gap_rows = conn.execute(
            "SELECT gap_id, video_id, question, category, status, created_at FROM knowledge_gaps "
            "WHERE video_id = ? ORDER BY created_at DESC LIMIT ?",
            (video_id, limit),
        ).fetchall()
        draft_rows = conn.execute(
            "SELECT action, review_status, COUNT(*) AS cnt FROM review_drafts "
            "WHERE video_id = ? GROUP BY action, review_status",
            (video_id,),
        ).fetchall()
        if not comment_rows and not gap_rows and not draft_rows:
            payload = {
                "status": "data_unavailable",
                "data_source": data_source,
                "creator_id": trusted_creator_id,
                "video_id": video_id,
                "linked_comments_count": 0,
                "limitation": (
                    f"当前评论库中未查到与视频 '{video_id}' 关联的真实观众评论文本或知识缺口记录，无法总结评论区意见。"
                ),
            }
            return ToolExecutionResult(
                text=json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                details={"op": "analyze_user_comments", "status": "data_unavailable", "video_id": video_id},
            )
    else:
        if total_comments == 0 and total_gaps == 0 and total_drafts == 0:
            payload = {
                "status": "data_unavailable",
                "data_source": data_source,
                "creator_id": trusted_creator_id,
                "linked_comments_count": 0,
                "limitation": (
                    f"当前创作者（{trusted_creator_id}，数据源={data_source}）暂无已入库的真实评论区文本数据或审核记录，"
                    "无法总结近期评论区用户意见。可告知用户该限制，并基于已有运营数据或平台规则完成其他可执行需求。"
                ),
            }
            return ToolExecutionResult(
                text=json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                details={"op": "analyze_user_comments", "status": "data_unavailable", "linked_comments_count": 0},
            )
        # Note: comment workbench videos do not carry creator_id column; check whether any video_id matches platform_videos
        owned_vids = {
            str(r["video_id"])
            for r in conn.execute(
                "SELECT video_id FROM platform_videos WHERE creator_id = ?",
                (trusted_creator_id,),
            ).fetchall()
        }
        comment_rows = [
            r
            for r in conn.execute(
                "SELECT comment_id, video_id, content, created_at FROM comments ORDER BY created_at DESC LIMIT ?",
                (limit * 3,),
            ).fetchall()
            if str(r["video_id"]) in owned_vids
        ][:limit]
        gap_rows = [
            r
            for r in conn.execute(
                "SELECT gap_id, video_id, question, category, status, created_at FROM knowledge_gaps ORDER BY created_at DESC LIMIT ?",
                (limit * 3,),
            ).fetchall()
            if str(r["video_id"]) in owned_vids
        ][:limit]
        if not comment_rows and not gap_rows:
            payload = {
                "status": "data_unavailable",
                "data_source": data_source,
                "creator_id": trusted_creator_id,
                "linked_comments_count": 0,
                "unlinked_workbench_comments": total_comments,
                "limitation": (
                    f"本地评论审核台虽有 {total_comments} 条教程测试评论，但与当前账号 '{trusted_creator_id}' 的视频不存在可靠关联，"
                    "按数据真实性原则不能将其归属为当前账号的评论区意见。"
                ),
            }
            return ToolExecutionResult(
                text=json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                details={"op": "analyze_user_comments", "status": "data_unavailable", "linked_comments_count": 0},
            )
        draft_rows = conn.execute(
            "SELECT action, review_status, COUNT(*) AS cnt FROM review_drafts "
            "WHERE video_id IN (SELECT video_id FROM platform_videos WHERE creator_id = ?) "
            "GROUP BY action, review_status",
            (trusted_creator_id,),
        ).fetchall()

    action_breakdown: dict[str, int] = {}
    for dr in draft_rows:
        key = f"{dr['action']}:{dr['review_status']}"
        action_breakdown[key] = int(dr["cnt"])

    gap_categories: dict[str, int] = {}
    for gr in gap_rows:
        cat = str(gr["category"] or "other")
        gap_categories[cat] = gap_categories.get(cat, 0) + 1

    payload = {
        "status": "ok",
        "data_source": "comment_workbench",
        "creator_id": trusted_creator_id,
        "video_id": video_id,
        "linked_comments_count": len(comment_rows),
        "open_gaps_count": sum(1 for g in gap_rows if str(g["status"]) == "open"),
        "gap_categories": gap_categories,
        "review_action_breakdown": action_breakdown,
        "sample_comments": [
            {
                "comment_id": str(r["comment_id"]),
                "video_id": str(r["video_id"]),
                "content": str(r["content"])[:200],
            }
            for r in comment_rows[:10]
        ],
        "sample_gaps": [
            {
                "gap_id": str(g["gap_id"]),
                "video_id": str(g["video_id"]),
                "question": str(g["question"])[:200],
                "category": str(g["category"]),
                "status": str(g["status"]),
            }
            for g in gap_rows[:10]
        ],
    }
    return ToolExecutionResult(
        text=json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        details={
            "op": "analyze_user_comments",
            "status": "ok",
            "linked_comments_count": len(comment_rows),
        },
    )
