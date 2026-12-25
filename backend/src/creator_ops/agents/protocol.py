"""Standardized multi-agent task, result, DAG plan, handoff, and unified evidence protocols."""

from __future__ import annotations

import uuid
from collections import deque
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

from creator_ops.tools.registry import (
    DATA_AGENT_INPUT_SCHEMA as DATA_AGENT_INPUT_SCHEMA,
)
from creator_ops.tools.registry import (
    KNOWLEDGE_AGENT_INPUT_SCHEMA as KNOWLEDGE_AGENT_INPUT_SCHEMA,
)

ExecutionMode = Literal[
    "direct_answer",
    "direct_tool_use",
    "single_agent_delegation",
    "multi_agent_collaboration",
]

AgentTaskStatus = Literal[
    "pending",
    "running",
    "completed",
    "partial",
    "needs_handoff",
    "failed",
    "timeout",
    "cancelled",
    "skipped",
]

EvidenceSourceType = Literal[
    "kb_citation",
    "data_query",
    "video_retrieval",
    "rule_evaluation",
    "comment_analysis",
    "chart",
]


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass(frozen=True, slots=True)
class AgentBudget:
    """Bounded execution budget enforced on every specialist agent invocation."""

    max_turns: int = 5
    max_tool_calls: int = 8
    max_tokens: int = 24_000
    timeout_sec: float = 45.0
    max_delegation_depth: int = 2

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> AgentBudget:
        if not raw:
            return cls()
        return cls(
            max_turns=max(1, int(raw.get("max_turns", 5))),
            max_tool_calls=max(1, int(raw.get("max_tool_calls", 8))),
            max_tokens=max(1000, int(raw.get("max_tokens", 24_000))),
            timeout_sec=max(1.0, float(raw.get("timeout_sec", 45.0))),
            max_delegation_depth=max(1, int(raw.get("max_delegation_depth", 2))),
        )


@dataclass(frozen=True, slots=True)
class AgentTask:
    """Structured task contract passed from Supervisor to a Specialist Agent."""

    task_id: str
    objective: str
    assigned_agent: str
    parent_task_id: str | None = None
    context: dict[str, Any] = field(default_factory=dict)
    dependencies: tuple[str, ...] = ()
    constraints: dict[str, Any] = field(default_factory=dict)
    required_evidence: tuple[str, ...] = ()
    completion_criteria: str = ""
    budget: AgentBudget = field(default_factory=AgentBudget)
    delegation_depth: int = 1

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["dependencies"] = list(self.dependencies)
        data["required_evidence"] = list(self.required_evidence)
        data["budget"] = self.budget.to_dict()
        return data

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> AgentTask:
        return cls(
            task_id=str(raw.get("task_id") or f"task_{uuid.uuid4().hex[:8]}"),
            parent_task_id=str(raw["parent_task_id"]) if raw.get("parent_task_id") else None,
            objective=str(raw.get("objective") or "").strip(),
            assigned_agent=str(raw.get("assigned_agent") or "").strip(),
            context=dict(raw.get("context") or {}),
            dependencies=tuple(str(d) for d in (raw.get("dependencies") or []) if str(d).strip()),
            constraints=dict(raw.get("constraints") or {}),
            required_evidence=tuple(
                str(e) for e in (raw.get("required_evidence") or []) if str(e).strip()
            ),
            completion_criteria=str(raw.get("completion_criteria") or ""),
            budget=AgentBudget.from_dict(raw.get("budget")),
            delegation_depth=max(1, int(raw.get("delegation_depth", 1))),
        )


@dataclass(frozen=True, slots=True)
class HandoffRequest:
    """Controlled handoff / collaboration request emitted by a Specialist Agent to Supervisor."""

    request_id: str
    from_agent: str
    kind: Literal[
        "need_knowledge",
        "need_data",
        "need_context",
        "need_collaboration",
        "evidence_conflict",
        "cannot_complete",
    ]
    reason: str
    objective: str = ""
    recommended_agent: str | None = None
    context: dict[str, Any] = field(default_factory=dict)
    blocking: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> HandoffRequest:
        return cls(
            request_id=str(raw.get("request_id") or f"ho_{uuid.uuid4().hex[:8]}"),
            from_agent=str(raw.get("from_agent") or ""),
            kind=raw.get("kind", "need_context"),
            reason=str(raw.get("reason") or ""),
            objective=str(raw.get("objective") or ""),
            recommended_agent=str(raw["recommended_agent"])
            if raw.get("recommended_agent")
            else None,
            context=dict(raw.get("context") or {}),
            blocking=bool(raw.get("blocking", False)),
        )


@dataclass(frozen=True, slots=True)
class AgentResult:
    """Compact structured output returned by a Specialist Agent to Supervisor (no raw chat history)."""

    task_id: str
    agent_name: str
    status: AgentTaskStatus
    summary: str
    findings: tuple[dict[str, Any], ...] = ()
    evidence_ids: tuple[str, ...] = ()
    artifacts: dict[str, Any] = field(default_factory=dict)
    limitations: tuple[str, ...] = ()
    followup_requests: tuple[HandoffRequest, ...] = ()
    error: str | None = None
    latency_ms: float = 0.0
    steps_executed: int = 0
    tokens_used: int = 0
    tools_used: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "agent_name": self.agent_name,
            "status": self.status,
            "summary": self.summary,
            "findings": list(self.findings),
            "evidence_ids": list(self.evidence_ids),
            "artifacts": self.artifacts,
            "limitations": list(self.limitations),
            "followup_requests": [r.to_dict() for r in self.followup_requests],
            "error": self.error,
            "latency_ms": round(self.latency_ms, 2),
            "steps_executed": self.steps_executed,
            "tokens_used": self.tokens_used,
            "tools_used": list(self.tools_used),
        }

    def compact_for_supervisor(self) -> dict[str, Any]:
        """Token-efficient structured message passed back to Supervisor's tool response."""
        payload: dict[str, Any] = {
            "task_id": self.task_id,
            "agent_name": self.agent_name,
            "status": self.status,
            "summary": self.summary,
            "findings": list(self.findings[:10]),
            "evidence_ids": list(self.evidence_ids),
            "limitations": list(self.limitations),
            "steps_executed": self.steps_executed,
            "tools_used": list(self.tools_used),
        }
        if self.followup_requests:
            payload["followup_requests"] = [r.to_dict() for r in self.followup_requests]
        if self.error:
            payload["error"] = self.error
        # Expose compact artifact references without duplicating raw bulk blobs
        art = self.artifacts or {}
        if art.get("chart_ids"):
            payload["chart_ids"] = list(art["chart_ids"])
        if art.get("citation_ids"):
            payload["citation_ids"] = list(art["citation_ids"])
        if art.get("hypotheses"):
            payload["hypotheses"] = list(art["hypotheses"])
        if art.get("coverage_summary"):
            payload["coverage_summary"] = art["coverage_summary"]
        if art.get("subquestion_coverage"):
            payload["subquestion_coverage"] = art["subquestion_coverage"]
        return payload


@dataclass(frozen=True, slots=True)
class UnifiedEvidence:
    """Unified cross-agent evidence record shared in global `evidence_store`."""

    evidence_id: str
    source_type: EvidenceSourceType
    source_agent: str
    source_tool: str
    source_reference: str
    content: str
    query_parameters: dict[str, Any] = field(default_factory=dict)
    time_range: dict[str, Any] = field(default_factory=dict)
    applicability: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=_utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> UnifiedEvidence:
        return cls(
            evidence_id=str(raw.get("evidence_id") or ""),
            source_type=raw.get("source_type", "data_query"),
            source_agent=str(raw.get("source_agent") or "supervisor"),
            source_tool=str(raw.get("source_tool") or ""),
            source_reference=str(raw.get("source_reference") or ""),
            content=str(raw.get("content") or ""),
            query_parameters=dict(raw.get("query_parameters") or {}),
            time_range=dict(raw.get("time_range") or {}),
            applicability=dict(raw.get("applicability") or {}),
            created_at=str(raw.get("created_at") or _utc_now_iso()),
        )

    def dedup_key(self) -> tuple[str, str, str]:
        tr = self.time_range or {}
        tr_sig = f"{tr.get('start_date') or tr.get('effective_from') or ''}:{tr.get('end_date') or tr.get('effective_to') or ''}"
        return (self.source_type, self.source_reference, tr_sig)


def merge_evidence_store(
    existing: dict[str, dict[str, Any]] | None,
    incoming: Sequence[dict[str, Any] | UnifiedEvidence],
) -> dict[str, dict[str, Any]]:
    """Merge unified evidences with deterministic deduplication and validity checks."""
    merged: dict[str, dict[str, Any]] = dict(existing or {})
    seen_keys: dict[tuple[str, str, str], str] = {}
    for eid, item in merged.items():
        ev = UnifiedEvidence.from_dict(item)
        seen_keys[ev.dedup_key()] = eid

    for raw in incoming:
        ev = raw if isinstance(raw, UnifiedEvidence) else UnifiedEvidence.from_dict(raw)
        if not ev.evidence_id or not ev.content.strip():
            continue
        if ev.evidence_id in merged:
            # Update richer metadata while preserving stable ID
            merged[ev.evidence_id] = ev.to_dict()
            seen_keys[ev.dedup_key()] = ev.evidence_id
            continue
        dkey = ev.dedup_key()
        if dkey in seen_keys and dkey[1]:
            # Already stored equivalent source reference + time range under another ID;
            # keep explicit ID reference if it's an authoritative KB/Data ID (e.g. P1-C1 / E1)
            if ev.evidence_id.startswith(("P", "E", "R", "C")):
                merged[ev.evidence_id] = ev.to_dict()
            continue
        merged[ev.evidence_id] = ev.to_dict()
        seen_keys[dkey] = ev.evidence_id
    return merged


def validate_evidence_store(
    evidence_store: dict[str, dict[str, Any]],
    *,
    active_creator_id: str | None = None,
) -> list[dict[str, str]]:
    """Check shared evidence items for validity and tenant consistency."""
    issues: list[dict[str, str]] = []
    for eid, raw in evidence_store.items():
        if not raw.get("content"):
            issues.append({"evidence_id": eid, "issue": "empty_content"})
        app = raw.get("applicability") or {}
        ev_creator = str(app.get("creator_id") or "").strip()
        if active_creator_id and ev_creator and ev_creator != active_creator_id:
            issues.append(
                {
                    "evidence_id": eid,
                    "issue": f"tenant_mismatch:{ev_creator}!={active_creator_id}",
                }
            )
    return issues


@dataclass(slots=True)
class PlanTaskItem:
    """Single task node inside an on-demand Supervisor TaskPlan DAG."""

    task_id: str
    objective: str
    assigned_agent: str  # 'supervisor' | 'knowledge_agent' | 'data_agent' | 'tool:<name>'
    dependencies: list[str] = field(default_factory=list)
    status: AgentTaskStatus = "pending"
    result_summary: str = ""
    evidence_ids: list[str] = field(default_factory=list)
    skip_reason: str = ""
    tool_hint: str = ""
    parameters: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> PlanTaskItem:
        return cls(
            task_id=str(raw.get("task_id") or "").strip(),
            objective=str(raw.get("objective") or "").strip(),
            assigned_agent=str(raw.get("assigned_agent") or "").strip(),
            dependencies=[str(d).strip() for d in (raw.get("dependencies") or []) if str(d).strip()],
            status=raw.get("status", "pending"),
            result_summary=str(raw.get("result_summary") or ""),
            evidence_ids=[str(e) for e in (raw.get("evidence_ids") or [])],
            skip_reason=str(raw.get("skip_reason") or ""),
            tool_hint=str(raw.get("tool_hint") or ""),
            parameters=dict(raw.get("parameters") or {}),
        )


@dataclass(slots=True)
class TaskPlan:
    """On-demand structured DAG plan for multi-goal / multi-stage / dependent requests."""

    plan_id: str
    goal: str
    tasks: list[PlanTaskItem]
    revision: int = 1
    rationale: str = ""
    created_at: str = field(default_factory=_utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "goal": self.goal,
            "revision": self.revision,
            "rationale": self.rationale,
            "created_at": self.created_at,
            "tasks": [t.to_dict() for t in self.tasks],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> TaskPlan:
        return cls(
            plan_id=str(raw.get("plan_id") or f"plan_{uuid.uuid4().hex[:8]}"),
            goal=str(raw.get("goal") or ""),
            revision=max(1, int(raw.get("revision", 1))),
            rationale=str(raw.get("rationale") or ""),
            created_at=str(raw.get("created_at") or _utc_now_iso()),
            tasks=[PlanTaskItem.from_dict(t) for t in (raw.get("tasks") or [])],
        )


@dataclass(frozen=True, slots=True)
class PlanValidationResult:
    """Result of validating a TaskPlan DAG before execution."""

    valid: bool
    errors: tuple[str, ...] = ()
    waves: tuple[tuple[str, ...], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "errors": list(self.errors),
            "waves": [list(w) for w in self.waves],
        }


def validate_task_plan(
    plan: TaskPlan,
    *,
    known_agents: set[str] | frozenset[str],
    known_tools: set[str] | frozenset[str] | None = None,
) -> PlanValidationResult:
    """
    Validate TaskPlan integrity before execution:
      1. Non-empty tasks with unique non-empty task_ids
      2. Known assigned_agent (registered agent, 'supervisor', or 'tool:<known_tool>')
      3. Every dependency references an existing task_id (no missing predecessor, no self-loop)
      4. Acyclic DAG verified via Kahn's topological sort yielding parallel execution waves
    """
    errors: list[str] = []
    if not plan.tasks:
        return PlanValidationResult(valid=False, errors=("TaskPlan must contain at least one task.",))

    task_map: dict[str, PlanTaskItem] = {}
    for item in plan.tasks:
        if not item.task_id:
            errors.append("Task missing non-empty task_id.")
            continue
        if item.task_id in task_map:
            errors.append(f"Duplicate task_id '{item.task_id}'.")
            continue
        task_map[item.task_id] = item

        if not item.objective:
            errors.append(f"Task '{item.task_id}' missing objective.")

        agent = item.assigned_agent
        if agent.startswith("tool:"):
            tname = agent.split(":", 1)[1].strip()
            if known_tools is not None and tname not in known_tools:
                errors.append(f"Task '{item.task_id}' references unknown tool '{tname}'.")
        elif agent not in known_agents and agent != "supervisor":
            errors.append(f"Task '{item.task_id}' assigned to unknown agent '{agent}'.")

    for tid, item in task_map.items():
        for dep in item.dependencies:
            if dep == tid:
                errors.append(f"Task '{tid}' has a self-dependency.")
            elif dep not in task_map:
                errors.append(f"Task '{tid}' depends on non-existent task '{dep}'.")

    if errors:
        return PlanValidationResult(valid=False, errors=tuple(errors))

    # Kahn's topological sort by waves (independent tasks grouped into parallel waves)
    in_degree: dict[str, int] = {tid: len(set(item.dependencies)) for tid, item in task_map.items()}
    children: dict[str, list[str]] = {tid: [] for tid in task_map}
    for tid, item in task_map.items():
        for dep in set(item.dependencies):
            children[dep].append(tid)

    queue: deque[str] = deque(tid for tid, deg in in_degree.items() if deg == 0)
    waves: list[tuple[str, ...]] = []
    visited = 0
    while queue:
        wave = tuple(queue)
        queue.clear()
        waves.append(wave)
        visited += len(wave)
        next_ready: list[str] = []
        for tid in wave:
            for ch in children[tid]:
                in_degree[ch] -= 1
                if in_degree[ch] == 0:
                    next_ready.append(ch)
        queue.extend(next_ready)

    if visited != len(task_map):
        cycle_nodes = sorted(tid for tid, deg in in_degree.items() if deg > 0)
        return PlanValidationResult(
            valid=False,
            errors=(f"Circular dependency detected among tasks: {cycle_nodes}.",),
        )

    return PlanValidationResult(valid=True, waves=tuple(waves))


def update_plan_with_replan(
    existing_plan: TaskPlan | None,
    *,
    goal: str,
    new_tasks: list[PlanTaskItem],
    skip_task_ids: list[str] | None = None,
    rationale: str = "",
) -> TaskPlan:
    """
    Dynamically revise an existing TaskPlan while preserving already-completed tasks
    and avoiding re-execution of succeeded work.
    """
    skip_set = set(skip_task_ids or [])
    if existing_plan is None:
        return TaskPlan(
            plan_id=f"plan_{uuid.uuid4().hex[:8]}",
            goal=goal,
            tasks=list(new_tasks),
            revision=1,
            rationale=rationale,
        )

    merged: dict[str, PlanTaskItem] = {}
    for prev in existing_plan.tasks:
        item = PlanTaskItem.from_dict(prev.to_dict())
        if item.task_id in skip_set and item.status in {"pending", "failed"}:
            item.status = "skipped"
            item.skip_reason = rationale or "Skipped during replanning."
        merged[item.task_id] = item

    for incoming in new_tasks:
        prev = merged.get(incoming.task_id)
        if prev is not None and prev.status == "completed":
            # Reuse succeeded task results; never discard completed work!
            continue
        merged[incoming.task_id] = PlanTaskItem.from_dict(incoming.to_dict())

    return TaskPlan(
        plan_id=existing_plan.plan_id,
        goal=goal or existing_plan.goal,
        tasks=list(merged.values()),
        revision=existing_plan.revision + 1,
        rationale=rationale or existing_plan.rationale,
        created_at=existing_plan.created_at,
    )
