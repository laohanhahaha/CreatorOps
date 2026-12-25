"""LangGraph-native multi-agent trace recorder, replay summary, and sanitized public timing views."""

from __future__ import annotations

import asyncio
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from creator_ops.models import ChatClient, LLMRequest, LLMResponse, TokenUsage

_PUBLIC_ATTR_FIELDS: tuple[str, ...] = (
    "request_id",
    "session_id",
    "plan_id",
    "task_id",
    "parent_task_id",
    "agent_name",
    "tool_name",
    "execution_mode",
    "model",
    "ttft_ms",
    "provider_first_event_ms",
    "prompt_tokens",
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "reasoning_tokens",
    "cost_usd",
    "stop_reason",
    "attempt",
    "retry_count",
    "delay_sec",
    "tool_call_count",
    "node",
    "round",
    "strategy",
    "verdict",
    "verification_status",
    "cached",
    "sample_size",
    "plan_revisions",
    "steps_executed",
    "hypotheses",
    "steps",
    "evidence_ids",
    "parallel_batch_id",
    "parallel_size",
)


def _sanitize_error_reason(error: str | None) -> str:
    text = (error or "").lower()
    status = re.search(r"\b(?:4\d\d|5\d\d)\b", text)
    if status:
        return "http_" + status.group(0)
    if "timeout" in text or "timed out" in text:
        return "timeout"
    return "connection" if "connect" in text else "provider_error"


@dataclass(slots=True)
class TraceSpan:
    """Single recorded execution span (node, llm_call, tool_exec, agent_exec, rag_round, verification, compaction)."""

    span_id: str
    kind: str
    name: str
    status: str
    start_ms: int
    duration_ms: float
    turn: int | None = None
    error_reason: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict)


class GraphTraceRecorder:
    """Thread-safe per-run multi-agent trace collector never leaking credentials, PII, or raw CoT."""

    def __init__(
        self,
        trace_id: str | None = None,
        *,
        request_id: str | None = None,
        session_id: str | None = None,
    ) -> None:
        self.trace_id = trace_id or f"lg_{uuid.uuid4().hex[:12]}"
        self.request_id = request_id or f"req_{uuid.uuid4().hex[:12]}"
        self.session_id = session_id or ""
        self.started_ms = time.time_ns() // 1_000_000
        self.spans: list[TraceSpan] = []
        self.usage = TokenUsage()
        self.model_calls = 0
        self.retry_count = 0
        self.execution_mode: str = "direct_answer"
        self.plan_id: str | None = None
        self.verification_status: str = "pending"
        self.parallel_batches: list[dict[str, Any]] = []
        self.replan_count: int = 0
        self.handoff_count: int = 0
        self._lock = threading.RLock()

    async def complete(
        self,
        llm: ChatClient,
        request: LLMRequest,
        *,
        node: str,
        agent_name: str = "supervisor",
        task_id: str | None = None,
        cancel_event: asyncio.Event | None = None,
        turn: int | None = None,
    ) -> LLMResponse:
        """One span per actual provider request, including failed attempts and specialist calls."""
        start_ms = time.time_ns() // 1_000_000
        start = time.perf_counter()
        with self._lock:
            self.model_calls += 1
        attrs: dict[str, Any] = {
            "request_id": self.request_id,
            "session_id": self.session_id or None,
            "node": node,
            "agent_name": agent_name,
            "task_id": task_id,
            "model": llm.model.key,
        }
        try:
            response = await llm.complete(request, cancel_event=cancel_event)
        except (Exception, asyncio.CancelledError) as exc:
            self.record(
                kind="llm_call",
                name=llm.model.key,
                turn=turn,
                status="error",
                start_ms=start_ms,
                duration_ms=(time.perf_counter() - start) * 1000,
                error=str(exc),
                attributes=attrs,
            )
            raise
        with self._lock:
            self.usage = self.usage.add(response.usage)
        attrs.update(response.usage.to_dict())
        attrs.update(
            model=response.model or llm.model.key,
            ttft_ms=response.ttft_ms,
            provider_first_event_ms=response.provider_first_event_ms,
            stop_reason=response.stop_reason,
            tool_call_count=len(response.tool_calls),
        )
        self.record(
            kind="llm_call",
            name=llm.model.key,
            turn=turn,
            start_ms=start_ms,
            duration_ms=(time.perf_counter() - start) * 1000,
            attributes=attrs,
        )
        return response

    def record_attempt(self, node: str, turn: int, attempt: int) -> None:
        if attempt > 1:
            with self._lock:
                self.retry_count += 1
                previous = next(
                    (s for s in reversed(self.spans) if s.kind == "llm_call" and s.status == "error"),
                    None,
                )
            span = self.record(
                kind="retry_attempt",
                name=node,
                turn=turn,
                attributes={"attempt": attempt, "retry_count": self.retry_count},
            )
            if previous:
                span.error_reason = previous.error_reason

    def record_parallel_batch(
        self,
        *,
        batch_id: str,
        turn: int,
        items: list[dict[str, Any]],
        wall_ms: float,
        sum_worker_ms: float,
    ) -> None:
        with self._lock:
            self.parallel_batches.append(
                {
                    "batch_id": batch_id,
                    "turn": turn,
                    "size": len(items),
                    "items": items,
                    "wall_ms": round(wall_ms, 2),
                    "sum_worker_ms": round(sum_worker_ms, 2),
                    "saved_ms": round(max(0.0, sum_worker_ms - wall_ms), 2),
                }
            )

    def record(
        self,
        *,
        kind: str,
        name: str,
        status: str = "ok",
        start_ms: int | None = None,
        duration_ms: float = 0.0,
        turn: int | None = None,
        error: str | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> TraceSpan:
        clean_attrs = dict(attributes or {})
        clean_attrs.setdefault("request_id", self.request_id)
        if self.session_id:
            clean_attrs.setdefault("session_id", self.session_id)
        if self.plan_id:
            clean_attrs.setdefault("plan_id", self.plan_id)
        span = TraceSpan(
            span_id=uuid.uuid4().hex[:10],
            kind=kind,
            name=name,
            status=status,
            start_ms=start_ms if start_ms is not None else (time.time_ns() // 1_000_000),
            duration_ms=round(max(0.0, duration_ms), 2),
            turn=turn,
            error_reason=_sanitize_error_reason(error) if error else None,
            attributes=clean_attrs,
        )
        with self._lock:
            self.spans.append(span)
        return span

    def execution_summary(
        self,
        *,
        cited_evidence_ids: list[str] | tuple[str, ...] = (),
        task_results: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Structured postmortem summary for multi-agent observability & replay."""
        with self._lock:
            spans = list(self.spans)
            p_batches = list(self.parallel_batches)

        agents_invoked: list[str] = ["supervisor"]
        tools_called: list[str] = []
        failed_tasks: list[dict[str, Any]] = []
        stage_latency_ms: dict[str, float] = {}
        stage_tokens: dict[str, int] = {}

        for sp in spans:
            ag = str(sp.attributes.get("agent_name") or "")
            if ag and ag not in agents_invoked:
                agents_invoked.append(ag)
            if sp.kind == "agent_exec" and sp.name not in agents_invoked:
                agents_invoked.append(sp.name)
            if sp.kind == "tool_exec":
                tname = str(sp.attributes.get("tool_name") or sp.name)
                tools_called.append(tname)
                if sp.status not in {"ok"}:
                    failed_tasks.append(
                        {"kind": "tool", "name": tname, "status": sp.status, "error": sp.error_reason}
                    )
            if sp.kind == "agent_exec" and sp.status not in {"ok"}:
                failed_tasks.append(
                    {
                        "kind": "agent",
                        "name": sp.name,
                        "task_id": sp.attributes.get("task_id"),
                        "status": sp.status,
                        "error": sp.error_reason,
                    }
                )
            stage_key = ag or sp.kind
            stage_latency_ms[stage_key] = round(stage_latency_ms.get(stage_key, 0.0) + sp.duration_ms, 2)
            if sp.kind == "llm_call":
                tok = int(sp.attributes.get("input_tokens") or 0) + int(
                    sp.attributes.get("output_tokens") or 0
                )
                stage_tokens[stage_key] = stage_tokens.get(stage_key, 0) + tok

        if task_results:
            for tr in task_results:
                if tr.get("status") in {"failed", "timeout", "cancelled"}:
                    failed_tasks.append(
                        {
                            "kind": "agent_task",
                            "task_id": tr.get("task_id"),
                            "agent_name": tr.get("agent_name"),
                            "status": tr.get("status"),
                            "error": _sanitize_error_reason(str(tr.get("error") or "")),
                        }
                    )

        return {
            "request_id": self.request_id,
            "trace_id": self.trace_id,
            "session_id": self.session_id or None,
            "plan_id": self.plan_id,
            "execution_mode": self.execution_mode,
            "agents_invoked": agents_invoked,
            "specialist_agents_invoked": [a for a in agents_invoked if a != "supervisor"],
            "tools_called": tools_called,
            "parallel_batches": p_batches,
            "parallel_execution_used": any(b["size"] > 1 for b in p_batches),
            "failed_tasks": failed_tasks,
            "replan_count": self.replan_count,
            "handoff_count": self.handoff_count,
            "retry_count": self.retry_count,
            "model_calls": self.model_calls,
            "verification_status": self.verification_status,
            "evidence_ids_cited": list(cited_evidence_ids),
            "stage_latency_ms": stage_latency_ms,
            "stage_tokens": stage_tokens,
            "usage": self.usage.to_dict(),
        }

    def timing_view(self) -> dict[str, Any]:
        with self._lock:
            spans = sorted(self.spans, key=lambda item: item.start_ms)
            p_batches = list(self.parallel_batches)

        events: list[dict[str, Any]] = []
        node_timings_ms: dict[str, float] = {}
        first_model_event_ms: float | None = None
        submitted_ms: float | None = None
        model_calls = 0

        for span in spans:
            offset = max(0, span.start_ms - self.started_ms)
            if span.kind == "node_exec":
                node_timings_ms[span.name] = round(
                    node_timings_ms.get(span.name, 0.0) + span.duration_ms, 2
                )
            if span.kind == "llm_call":
                model_calls += 1

            row: dict[str, Any] = {
                "kind": span.kind,
                "name": span.name,
                "status": span.status,
                "turn": span.turn,
                "offset_ms": offset,
                "duration_ms": span.duration_ms,
            }
            for key in _PUBLIC_ATTR_FIELDS:
                if key in span.attributes and span.attributes[key] is not None:
                    row[key] = span.attributes[key]
            if span.kind == "retry_attempt" and span.error_reason:
                row["reason"] = span.error_reason
            if (
                span.kind == "llm_call"
                and first_model_event_ms is None
                and isinstance(row.get("ttft_ms"), (int, float))
            ):
                first_model_event_ms = round(offset + float(row["ttft_ms"]), 2)
            if (
                span.kind == "tool_exec"
                and span.name == "submit_assistant_answer"
                and span.status == "ok"
            ):
                submitted_ms = round(offset + span.duration_ms, 2)
            events.append(row)

        return {
            "trace_id": self.trace_id,
            "request_id": self.request_id,
            "session_id": self.session_id or None,
            "plan_id": self.plan_id,
            "execution_mode": self.execution_mode,
            "verification_status": self.verification_status,
            "model_calls": model_calls,
            "retry_count": self.retry_count,
            "parallel_batches": p_batches,
            "first_model_event_ms": first_model_event_ms,
            "submitted_ms": submitted_ms,
            "node_timings_ms": node_timings_ms,
            "events": events,
        }
