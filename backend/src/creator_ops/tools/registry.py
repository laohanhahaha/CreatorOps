"""Framework-independent tool specification and registry producing scoped OpenAI function schemas."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

ToolSideEffect = Literal["read_only", "mutating"]
ToolCategory = Literal["ordinary", "agent_delegation", "planning", "skill", "submission"]


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """Declarative tool definition independent of any LLM or orchestration SDK."""

    name: str
    description: str
    parameters: dict[str, Any]
    side_effect: ToolSideEffect = "read_only"
    route: str = "inline"  # 'inline' | 'rag' | 'eligibility' | 'analytics' | 'comments' | 'plan' | 'agent:<name>' | 'submit'
    category: ToolCategory = "ordinary"
    allowed_agents: tuple[str, ...] = ("supervisor",)
    timeout_sec: float = 25.0
    max_retries: int = 0
    simulated_only: bool = False

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass(frozen=True, slots=True)
class ToolExecutionResult:
    """Normalized tool execution return payload."""

    text: str
    is_error: bool = False
    details: dict[str, Any] = field(default_factory=dict)


class ToolRegistry:
    """Collection of ToolSpecs providing schema lookup, per-agent scoping, and routing metadata."""

    def __init__(self, specs: list[ToolSpec] | tuple[ToolSpec, ...]) -> None:
        self._specs: dict[str, ToolSpec] = {}
        for spec in specs:
            if spec.name in self._specs:
                raise ValueError(f"Duplicate tool registration: '{spec.name}'.")
            self._specs[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._specs.get(name)

    def names(self) -> tuple[str, ...]:
        return tuple(self._specs.keys())

    def specs(self) -> tuple[ToolSpec, ...]:
        return tuple(self._specs.values())

    def for_agent(
        self,
        agent_name: str,
        *,
        data_source: str | None = None,
        exclude: frozenset[str] = frozenset(),
    ) -> ToolRegistry:
        """Return a scoped ToolRegistry containing only tools authorized for `agent_name`."""
        filtered = [
            s
            for s in self._specs.values()
            if agent_name in s.allowed_agents
            and s.name not in exclude
            and not (s.simulated_only and data_source == "kuairec_real")
        ]
        return ToolRegistry(filtered)

    def by_category(self, category: ToolCategory) -> tuple[ToolSpec, ...]:
        return tuple(s for s in self._specs.values() if s.category == category)

    def openai_schemas(self) -> tuple[dict[str, Any], ...]:
        return tuple(s.to_openai_schema() for s in self._specs.values())


KNOWLEDGE_AGENT_INPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "objective": {
            "type": "string",
            "description": "明确的知识调研目标（如比较不同版本激励政策变化、拆解多跳复合规则、排查适用条件与限制）。",
        },
        "sub_questions": {
            "type": "array",
            "items": {"type": "string"},
            "description": "可选：已识别的子问题列表。",
        },
        "compare_versions": {
            "type": "boolean",
            "description": "是否需要跨版本/历史生效日期对比（如对比 v1 与 v2 激励政策变化）。",
        },
        "effective_dates": {
            "type": "array",
            "items": {"type": "string"},
            "description": "可选：需要对比的历史与现行生效日期列表（如 ['2026-03-15', '2026-12-18']）。",
        },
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
        "constraints": {"type": "object"},
        "task_id": {"type": "string"},
    },
    "required": ["objective"],
}

DATA_AGENT_INPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "objective": {
            "type": "string",
            "description": "明确的深度数据分析目标（如定位播放下滑原因并验证哪类视频拖累、分析涨粉背离与辛普森悖论、剔除异常视频重算敏感性、结合历史优质视频制定数据洞察）。",
        },
        "metrics": {
            "type": "array",
            "items": {"type": "string"},
            "description": "重点关注指标 ID（主指标排第一），如 ['plays', 'completion_rate', 'follows_per_1000_plays']。",
        },
        "dimensions": {
            "type": "array",
            "items": {"type": "string"},
            "description": "分析维度，如 ['category', 'duration_bucket', 'video']。",
        },
        "contribution_dimension": {
            "type": "string",
            "enum": ["category", "duration_bucket", "video"],
            "description": "若需要按分类、时长或视频拆解主指标变化贡献度时指定。",
        },
        "days": {"type": "integer"},
        "time_range": {
            "type": "object",
            "properties": {
                "type": {"type": "string", "enum": ["relative", "absolute", "all", "lifecycle"]},
                "days": {"type": "integer"},
                "start_date": {"type": "string"},
                "end_date": {"type": "string"},
            },
        },
        "filters": {"type": "array", "items": {"type": "object"}},
        "exclude_video_ids": {"type": "array", "items": {"type": "string"}},
        "exclude_worst_n": {
            "type": "integer",
            "description": "可选：自动排除按主指标表现最差的 N 条视频并重新对比聚合结果。",
        },
        "include_similar_videos": {
            "type": "boolean",
            "description": "可选：是否补充语义相似视频与无偏同类高表现基线对比。",
        },
        "scope": {"type": "string", "enum": ["creator", "public_benchmark"]},
        "task_id": {"type": "string"},
    },
    "required": ["objective"],
}
