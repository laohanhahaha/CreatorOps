"""Deterministic mock ChatClient for offline unit and integration tests."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from typing import Any

from .types import (
    LLMRequest,
    LLMResponse,
    ModelSpec,
    TokenUsage,
    ToolCall,
    resolve_model_spec,
)


def mock_tool_response(
    *calls: tuple[str, str, dict[str, Any]],
    input_tokens: int = 150,
    output_tokens: int = 50,
    model: str = "mock/studio",
) -> LLMResponse:
    """Helper constructing a deterministic tool-calling LLMResponse."""
    return LLMResponse(
        content="",
        tool_calls=tuple(
            ToolCall(id=cid, name=name, arguments=dict(args)) for cid, name, args in calls
        ),
        usage=TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens),
        stop_reason="tool_use",
        model=model,
        ttft_ms=1.0,
        provider_first_event_ms=1.0,
    )


def mock_text_response(
    text: str,
    *,
    input_tokens: int = 60,
    output_tokens: int = 20,
    model: str = "mock/studio",
) -> LLMResponse:
    """Helper constructing a deterministic text-only LLMResponse."""
    return LLMResponse(
        content=text,
        tool_calls=(),
        usage=TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens),
        stop_reason="stop",
        model=model,
        ttft_ms=1.0,
        provider_first_event_ms=1.0,
    )


class MockChatClient:
    """Scripted ChatClient capturing every LLMRequest for assertions."""

    def __init__(
        self,
        responses: Sequence[LLMResponse | Exception],
        *,
        model: str | ModelSpec = "mock/studio",
        context_window: int = 128_000,
    ) -> None:
        base_spec = resolve_model_spec(model)
        self.model = ModelSpec(
            provider=base_spec.provider,
            model_id=base_spec.model_id,
            base_url=base_spec.base_url,
            api_key_env=base_spec.api_key_env,
            context_window=context_window,
            max_output_tokens=base_spec.max_output_tokens,
        )
        self._responses: list[LLMResponse | Exception] = list(responses)
        self._cursor = 0
        self.requests: list[LLMRequest] = []

    async def complete(
        self,
        request: LLMRequest,
        *,
        cancel_event: asyncio.Event | None = None,
        on_text_delta: Callable[[str], None] | None = None,
    ) -> LLMResponse:
        if cancel_event is not None and cancel_event.is_set():
            raise asyncio.CancelledError("Mock LLM call cancelled.")
        self.requests.append(request)
        if self._cursor >= len(self._responses):
            return mock_text_response("（已结束）", model=self.model.key)
        item = self._responses[self._cursor]
        self._cursor += 1
        if isinstance(item, Exception):
            raise item
        if item.content and on_text_delta is not None:
            on_text_delta(item.content)
        return item
