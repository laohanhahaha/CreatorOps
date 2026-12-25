"""Context projection, token estimation, oversized preview guard, deduplication, and compaction."""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, replace
from typing import Any

from creator_ops.models import ChatClient, ChatMessage, LLMRequest, TokenUsage
from creator_ops.observability import GraphTraceRecorder

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")

_DEDUP_ELIGIBLE_TOOLS: frozenset[str] = frozenset(
    {
        "get_creator_profile",
        "evaluate_eligibility",
        "list_creator_videos",
        "get_video_metrics",
        "get_traffic_sources",
        "get_audience_retention",
        "compare_similar_videos",
        "analyze_conversion_funnel",
        "get_follower_trends",
        "get_content_insights",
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
    }
)


def estimate_text_tokens(text: str) -> int:
    """Fast, zero-dependency token estimate calibrated for mixed Chinese/English JSON & prose."""
    if not text:
        return 0
    cjk_count = len(_CJK_RE.findall(text))
    other_count = len(text) - cjk_count
    return max(1, int(cjk_count * 1.15 + other_count / 3.6))


def estimate_message_tokens(msg: ChatMessage) -> int:
    total = 6 + estimate_text_tokens(msg.content)
    for tc in msg.tool_calls:
        total += 8 + estimate_text_tokens(tc.name)
        total += estimate_text_tokens(json.dumps(tc.arguments, ensure_ascii=False))
    return total


def estimate_context_tokens(
    messages: list[ChatMessage],
    *,
    system_prompt: str = "",
    tools: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
) -> int:
    total = estimate_text_tokens(system_prompt)
    if tools:
        total += estimate_text_tokens(json.dumps(list(tools), ensure_ascii=False))
    for msg in messages:
        total += estimate_message_tokens(msg)
    return total


def truncate_tool_preview(text: str, *, max_tokens: int = 8_192) -> tuple[str, bool]:
    """Keep head and tail of oversized tool outputs within a token ceiling."""
    est = estimate_text_tokens(text)
    if est <= max_tokens:
        return text, False
    # Mixed Chinese and JSON text can be very unevenly distributed. Verify the
    # actual preview, even when there is too little room for the normal banner.
    if max_tokens <= 0:
        return "", True
    low, high = 0, len(text)
    best = "…"
    while low <= high:
        keep = (low + high) // 2
        head = (keep * 3 + 4) // 5
        tail = keep - head
        banner = f"\n… [已省略中间 {len(text) - keep} 字符] …\n" if max_tokens >= 48 else "…"
        preview = text[:head] + banner + (text[-tail:] if tail else "")
        if estimate_text_tokens(preview) <= max_tokens:
            best = preview
            low = keep + 1
        else:
            high = keep - 1
    return best, True


def project_deduplicated_messages(
    messages: list[ChatMessage],
    *,
    dedup_tools: frozenset[str] = _DEDUP_ELIGIBLE_TOOLS,
    tool_preview_max_tokens: int = 8_192,
) -> list[ChatMessage]:
    """Read-only LLM view applying tool-preview bounds and identical-result deduplication."""
    first_seen: dict[tuple[str, str], str] = {}
    projected: list[ChatMessage] = []

    for msg in messages:
        if msg.role != "tool" or msg.is_error:
            projected.append(msg)
            continue

        content = msg.content
        meta = dict(msg.metadata)
        if not meta.get("truncated"):
            preview, was_truncated = truncate_tool_preview(
                content, max_tokens=tool_preview_max_tokens
            )
            if was_truncated:
                content = preview
                meta["truncated"] = True

        if msg.tool_name in dedup_tools and not meta.get("truncated") and msg.tool_call_id:
            key = (msg.tool_name, content)
            if key in first_seen:
                ref = f"结果与上文 {msg.tool_name} 调用 {first_seen[key]} 完全相同。"
                if len(ref) < len(content):
                    projected.append(
                        ChatMessage(
                            role="tool",
                            content=ref,
                            tool_call_id=msg.tool_call_id,
                            tool_name=msg.tool_name,
                            is_error=False,
                            metadata={**meta, "deduplicated_ref": first_seen[key]},
                        )
                    )
                    continue
            else:
                first_seen[key] = msg.tool_call_id

        projected.append(
            ChatMessage(
                role="tool",
                content=content,
                tool_call_id=msg.tool_call_id,
                tool_name=msg.tool_name,
                is_error=msg.is_error,
                metadata=meta,
            )
        )
    return projected


@dataclass(frozen=True, slots=True)
class ContextProjectionResult:
    """Projected messages ready for LLM plus optional compaction metadata."""

    projected_messages: tuple[ChatMessage, ...]
    compacted_history: list[dict[str, Any]] | None
    compacted: bool
    estimated_tokens: int
    compaction_usage: TokenUsage


class ContextBudgetError(ValueError):
    """User text and the required protocol envelope alone exceed the input budget."""


def _fit_recent(messages: list[ChatMessage], available: int) -> list[ChatMessage]:
    """Keep messages paired. Only shorten tool payloads and the optional summary."""
    fixed = sum(estimate_message_tokens(m) for m in messages)
    flexible = [
        i for i, m in enumerate(messages) if m.role == "tool" or m.metadata.get("compacted_summary")
    ]
    room = available - fixed + sum(estimate_text_tokens(messages[i].content) for i in flexible)
    if room < 0:
        raise ContextBudgetError("当前问题和工具协议本身超出上下文预算。")
    result = list(messages)
    for count, i in enumerate(sorted(flexible, key=lambda i: len(messages[i].content))):
        m = messages[i]
        cap = room // (len(flexible) - count)
        preview, shortened = truncate_tool_preview(m.content, max_tokens=cap)
        if shortened:
            result[i] = replace(m, content=preview, metadata={**m.metadata, "truncated": True})
        room -= estimate_text_tokens(preview)
    return result


class ContextManager:
    """Manages LLM context budget: preview guarding, deduplication, and threshold compaction."""

    def __init__(
        self,
        *,
        context_token_budget: int = 96_000,
        tool_preview_max_tokens: int = 8_192,
        compaction_trigger_ratio: float = 0.78,
        keep_recent_messages: int = 4,
    ) -> None:
        self.context_token_budget = max(1, context_token_budget)
        self.tool_preview_max_tokens = max(512, tool_preview_max_tokens)
        self.compaction_threshold = min(
            self.context_token_budget, int(self.context_token_budget * compaction_trigger_ratio)
        )
        self.keep_recent_messages = max(2, keep_recent_messages)

    def trim_delivered_history(self, history: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Retain complete finalized pairs, bounded independently of working tool history."""
        remaining = self.context_token_budget
        start = len(history)
        while start >= 2:
            pair = [ChatMessage.from_dict(m) for m in history[start - 2 : start]]
            remaining -= estimate_context_tokens(pair)
            if remaining < 0:
                break
            start -= 2
        return history[start:]

    async def prepare_for_llm(
        self,
        raw_messages: list[dict[str, Any]],
        *,
        system_prompt: str,
        tools: tuple[dict[str, Any], ...],
        llm: ChatClient,
        tracer: GraphTraceRecorder | None = None,
        turn: int | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> ContextProjectionResult:
        parsed = [ChatMessage.from_dict(m) for m in raw_messages]
        projected = project_deduplicated_messages(
            parsed, tool_preview_max_tokens=self.tool_preview_max_tokens
        )
        fixed = estimate_context_tokens([], system_prompt=system_prompt, tools=tools)
        available = self.context_token_budget - fixed
        est = fixed + estimate_context_tokens(projected)
        if est <= self.compaction_threshold:
            return ContextProjectionResult(tuple(projected), None, False, est, TokenUsage())

        # Summarize whole older turns, never the current question. Within a long
        # turn the split must be before the assistant, not inside its tool results.
        last_user = next(
            (
                i
                for i in range(len(parsed) - 1, -1, -1)
                if parsed[i].role == "user" and not parsed[i].metadata.get("compacted_summary")
            ),
            None,
        )
        if last_user is None:
            fitted = _fit_recent(projected, available)
            return ContextProjectionResult(
                tuple(fitted), None, False, fixed + estimate_context_tokens(fitted), TokenUsage()
            )
        split = max(last_user + 1, len(parsed) - self.keep_recent_messages)
        while split > last_user + 1 and split < len(parsed) and parsed[split].role == "tool":
            split -= 1
        older = projected[:last_user] + projected[last_user + 1 : split]
        # Redo deduplication within the retained window so no reference points to a removed call.
        recent = project_deduplicated_messages(
            [parsed[last_user], *parsed[split:]],
            tool_preview_max_tokens=self.tool_preview_max_tokens,
        )
        fitted = _fit_recent(recent, available)
        if not older or (len(older) == 1 and older[0].metadata.get("compacted_summary")):
            if older and fixed + estimate_context_tokens(fitted) + 6 < self.context_token_budget:
                fitted = _fit_recent([*older, *recent], available)
            compacted = fitted != projected
            return ContextProjectionResult(
                tuple(fitted),
                [m.to_dict() for m in fitted] if compacted else None,
                compacted,
                fixed + estimate_context_tokens(fitted),
                TokenUsage(),
            )
        transcript_lines = [
            f"[{m.role}{':' + m.tool_name if m.tool_name else ''}] {m.content}"
            for m in older
            if m.content.strip()
        ]
        summary_prompt = (
            "请将以下历史对话和已核实的工具数据压缩为简明中文状态摘要，保留全部已验证的数字、"
            "引用编号、规则结论和待办事项，按以下结构输出：\n"
            "## Goal\n## Progress\n## Next Steps\n\n" + "\n".join(transcript_lines)
        )
        t0 = time.perf_counter()
        start_ms = time.time_ns() // 1_000_000
        summary_system = "你是上下文压缩助手，只保留可核实的事实与进度，严禁编造新数据。"
        summary_budget = self.context_token_budget - estimate_text_tokens(summary_system) - 6
        if summary_budget <= 0:
            return ContextProjectionResult(
                tuple(fitted),
                [m.to_dict() for m in fitted],
                True,
                fixed + estimate_context_tokens(fitted),
                TokenUsage(),
            )
        summary_prompt, _ = truncate_tool_preview(summary_prompt, max_tokens=summary_budget)
        compaction_req = LLMRequest(
            model=llm.model,
            system_prompt=summary_system,
            messages=(ChatMessage(role="user", content=summary_prompt),),
            tools=(),
            max_output_tokens=1024,
            temperature=0.0,
        )
        recorder = tracer or GraphTraceRecorder()
        resp = await recorder.complete(
            llm, compaction_req, node="memory.compact_history", turn=turn, cancel_event=cancel_event
        )
        dur_ms = (time.perf_counter() - t0) * 1000.0
        if tracer is not None:
            tracer.record(
                kind="context_compaction",
                name="compact_history",
                status="ok",
                start_ms=start_ms,
                duration_ms=dur_ms,
                turn=turn,
                attributes={
                    "input_tokens": resp.usage.input_tokens,
                    "output_tokens": resp.usage.output_tokens,
                    "cost_usd": resp.usage.cost_usd,
                },
            )

        summary_text = (
            resp.content.strip()
            or "## Goal\n继续处理当前创作者请求。\n## Progress\n已压缩早期对话。\n## Next Steps\n继续核验并作答。"
        )
        summary_msg = ChatMessage(
            role="user",
            content=f"【历史会话压缩摘要】\n{summary_text}",
            metadata={"compacted_summary": True},
        )
        try:
            new_projected = _fit_recent([summary_msg, *recent], available)
        except ContextBudgetError:
            new_projected = fitted
        new_est = estimate_context_tokens(new_projected, system_prompt=system_prompt, tools=tools)
        if new_est > self.context_token_budget:
            raise ContextBudgetError("压缩后的请求超出上下文预算。")
        return ContextProjectionResult(
            projected_messages=tuple(new_projected),
            compacted_history=[m.to_dict() for m in new_projected],
            compacted=True,
            estimated_tokens=new_est,
            compaction_usage=resp.usage,
        )
