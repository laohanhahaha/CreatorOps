"""Unified Agent Registry managing specialist agent metadata, budgets, tool scopes, and runners."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from creator_ops.agents.protocol import (
    DATA_AGENT_INPUT_SCHEMA,
    KNOWLEDGE_AGENT_INPUT_SCHEMA,
    AgentBudget,
    AgentResult,
    AgentTask,
)
from creator_ops.tools.registry import ToolSpec

SpecialistRunner = Callable[[AgentTask, Any, dict[str, Any]], Awaitable[AgentResult]]


@dataclass(frozen=True, slots=True)
class AgentSpec:
    """Declarative specification of a registered Specialist Agent."""

    agent_name: str
    display_name: str
    delegation_tool_name: str
    description: str
    capabilities: tuple[str, ...]
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    allowed_tools: tuple[str, ...]
    model_config: dict[str, Any] = field(default_factory=dict)
    timeout_sec: float = 45.0
    execution_budget: AgentBudget = field(default_factory=AgentBudget)
    runner: SpecialistRunner | None = None

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "agent_name": self.agent_name,
            "display_name": self.display_name,
            "delegation_tool_name": self.delegation_tool_name,
            "description": self.description,
            "capabilities": list(self.capabilities),
            "input_schema": self.input_schema,
            "output_schema": self.output_schema,
            "allowed_tools": list(self.allowed_tools),
            "model_config": dict(self.model_config),
            "timeout_sec": self.timeout_sec,
            "execution_budget": self.execution_budget.to_dict(),
        }

    def to_delegation_tool_spec(self) -> ToolSpec:
        """Expose this Specialist Agent to Supervisor as an Agents-as-Tools ToolSpec."""
        return ToolSpec(
            name=self.delegation_tool_name,
            description=self.description,
            parameters=self.input_schema,
            side_effect="read_only",
            route=f"agent:{self.agent_name}",
            category="agent_delegation",
            allowed_agents=("supervisor",),
            timeout_sec=self.timeout_sec,
        )


class AgentRegistry:
    """Extensible registry for all Specialist Agents callable by Supervisor."""

    def __init__(self, specs: list[AgentSpec] | tuple[AgentSpec, ...] = ()) -> None:
        self._by_name: dict[str, AgentSpec] = {}
        self._by_tool: dict[str, AgentSpec] = {}
        for spec in specs:
            self.register(spec)

    def register(self, spec: AgentSpec) -> None:
        self._by_name[spec.agent_name] = spec
        self._by_tool[spec.delegation_tool_name] = spec

    def get(self, agent_name: str) -> AgentSpec | None:
        return self._by_name.get(agent_name)

    def get_by_tool(self, tool_name: str) -> AgentSpec | None:
        return self._by_tool.get(tool_name)

    def names(self) -> tuple[str, ...]:
        return tuple(self._by_name.keys())

    def delegation_tool_names(self) -> frozenset[str]:
        return frozenset(self._by_tool.keys())

    def list_specs(self) -> tuple[AgentSpec, ...]:
        return tuple(self._by_name.values())

    def delegation_tool_specs(self) -> tuple[ToolSpec, ...]:
        return tuple(spec.to_delegation_tool_spec() for spec in self._by_name.values())

    def render_summary(self) -> str:
        lines = ["## 可委派专业智能体（按需通过对应委派工具调用）"]
        for spec in self._by_name.values():
            caps = "、".join(spec.capabilities)
            lines.append(
                f"- `{spec.delegation_tool_name}` -> **{spec.display_name}** (`{spec.agent_name}`): {caps}"
            )
        return "\n".join(lines)


_AGENT_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "task_id": {"type": "string"},
        "agent_name": {"type": "string"},
        "status": {"type": "string"},
        "summary": {"type": "string"},
        "findings": {"type": "array", "items": {"type": "object"}},
        "evidence_ids": {"type": "array", "items": {"type": "string"}},
        "limitations": {"type": "array", "items": {"type": "string"}},
        "followup_requests": {"type": "array", "items": {"type": "object"}},
        "error": {"type": ["string", "null"]},
    },
    "required": ["task_id", "agent_name", "status", "summary"],
}


def build_default_agent_registry() -> AgentRegistry:
    """Build the default CreatorOps Specialist Agent registry (Knowledge Agent + Data Agent)."""
    from creator_ops.agents.data_agent import run_data_agent_task
    from creator_ops.agents.knowledge_agent import run_knowledge_agent_task

    return AgentRegistry(
        [
            AgentSpec(
                agent_name="knowledge_agent",
                display_name="Knowledge Agent",
                delegation_tool_name="delegate_to_knowledge_agent",
                description=(
                    "委派给独立专业知识智能体（Knowledge Agent）。适用于复杂平台规则比较（如历史与现行版本变化）、"
                    "多跳复合问答、跨文档证据整合、复杂限制条件与角色/客户端版本边界排查、以及需要多轮改写与补检的知识任务。"
                    "简单单点知识查询请直接使用普通工具 `search_platform_knowledge`。"
                ),
                capabilities=(
                    "多跳知识问答与子问拆解",
                    "历史与现行政策版本对比",
                    "跨文档证据整合与冲突排查",
                    "客户端/版本/角色权限边界核验",
                    "迭代改写检索与上下文压缩",
                ),
                input_schema=KNOWLEDGE_AGENT_INPUT_SCHEMA,
                output_schema=_AGENT_OUTPUT_SCHEMA,
                allowed_tools=(
                    "search_platform_knowledge",
                    "kb_policy_history_search",
                ),
                model_config={"temperature": 0.0, "max_output_tokens": 1024},
                timeout_sec=45.0,
                execution_budget=AgentBudget(
                    max_turns=4,
                    max_tool_calls=6,
                    max_tokens=20_000,
                    timeout_sec=45.0,
                    max_delegation_depth=2,
                ),
                runner=run_knowledge_agent_task,
            ),
            AgentSpec(
                agent_name="data_agent",
                display_name="Data Agent",
                delegation_tool_name="delegate_to_data_agent",
                description=(
                    "委派给独立专业数据分析智能体（Data Agent）。适用于需要自主多轮探索、多维下钻、异常检测、"
                    "贡献度归因（Mix vs Rate / 辛普森悖论）、假设提出与数据验证、剔除异常/低效视频反事实重算、"
                    "相似高表现视频对照及综合运营诊断的任务。"
                    "目标明确的单步指标取数或单次环比请直接使用普通工具 `query_metrics` 或 `compare_periods`。"
                ),
                capabilities=(
                    "数据覆盖范围与口径检查",
                    "自主多轮趋势/分布/异常探索",
                    "多维度贡献度归因与辛普森悖论检测",
                    "假设生成与反事实/剔除视频验证",
                    "相似视频无偏基线对比与动态可视化",
                ),
                input_schema=DATA_AGENT_INPUT_SCHEMA,
                output_schema=_AGENT_OUTPUT_SCHEMA,
                allowed_tools=(
                    "get_data_coverage",
                    "list_metrics",
                    "describe_metric",
                    "list_dimensions",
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
                    "list_creator_videos",
                    "get_video_metrics",
                    "analyze_conversion_funnel",
                    "get_traffic_sources",
                    "get_audience_retention",
                    "compare_similar_videos",
                    "get_follower_trends",
                    "get_content_insights",
                ),
                model_config={"temperature": 0.0, "max_output_tokens": 1200},
                timeout_sec=60.0,
                execution_budget=AgentBudget(
                    max_turns=6,
                    max_tool_calls=10,
                    max_tokens=28_000,
                    timeout_sec=60.0,
                    max_delegation_depth=2,
                ),
                runner=run_data_agent_task,
            ),
        ]
    )
