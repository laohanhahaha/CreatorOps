"""Async OpenAI-compatible HTTP chat client (DeepSeek / OpenAI endpoints) over httpx."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from typing import Any

import httpx

from creator_ops.config import get_settings

from .types import (
    ChatMessage,
    LLMProviderError,
    LLMRequest,
    LLMResponse,
    ModelSpec,
    TokenUsage,
    ToolCall,
    TransientLLMError,
    estimate_cost_usd,
    resolve_model_spec,
)


def _serialize_message(msg: ChatMessage) -> dict[str, Any]:
    if msg.role == "tool":
        return {
            "role": "tool",
            "tool_call_id": msg.tool_call_id or "call_unknown",
            "content": msg.content,
        }
    if msg.role == "assistant":
        payload: dict[str, Any] = {"role": "assistant", "content": msg.content or None}
        if msg.tool_calls:
            payload["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                    },
                }
                for tc in msg.tool_calls
            ]
        return payload
    return {"role": msg.role, "content": msg.content}


def _parse_tool_arguments(raw_args: str) -> dict[str, Any]:
    text = raw_args.strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except json.JSONDecodeError:
        return {}


def _extract_usage(model_id: str, raw: dict[str, Any] | None) -> TokenUsage:
    if not raw:
        return TokenUsage()
    input_tokens = int(raw.get("prompt_tokens") or 0)
    output_tokens = int(raw.get("completion_tokens") or 0)
    total_tokens = int(raw.get("total_tokens") or (input_tokens + output_tokens))
    cache_read = int(raw.get("prompt_cache_hit_tokens") or 0)
    if not cache_read:
        details = raw.get("prompt_tokens_details") or {}
        if isinstance(details, dict):
            cache_read = int(details.get("cached_tokens") or 0)
    cache_write = int(raw.get("prompt_cache_miss_tokens") or 0)
    comp_details = raw.get("completion_tokens_details") or {}
    reasoning = int(comp_details.get("reasoning_tokens") or 0) if isinstance(comp_details, dict) else 0
    cost = estimate_cost_usd(
        model_id,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read,
    )
    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        reasoning_tokens=reasoning,
        total_tokens=total_tokens,
        cost_usd=cost,
    )


class OpenAICompatibleChatClient:
    """Streaming async OpenAI-compatible Chat Completions client (DeepSeek-ready)."""

    def __init__(
        self,
        model: str | ModelSpec = "deepseek/deepseek-chat",
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_sec: float = 90.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.model = resolve_model_spec(model, base_url=base_url)
        self._explicit_api_key = api_key
        self._timeout_sec = timeout_sec
        self._http_client = http_client

    def _resolve_api_key(self) -> str:
        key = self._explicit_api_key or get_settings().provider_key(self.model.api_key_env)
        if not key:
            raise LLMProviderError(
                f"API key not configured for provider '{self.model.provider}' "
                f"(expected environment variable '{self.model.api_key_env}')."
            )
        return key

    def _endpoint(self) -> str:
        base = (self.model.base_url or "https://api.deepseek.com/v1").rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return f"{base}/chat/completions"

    async def complete(
        self,
        request: LLMRequest,
        *,
        cancel_event: asyncio.Event | None = None,
        on_text_delta: Callable[[str], None] | None = None,
    ) -> LLMResponse:
        if cancel_event is not None and cancel_event.is_set():
            raise asyncio.CancelledError("LLM call cancelled before dispatch.")

        api_key = self._resolve_api_key()
        messages_payload: list[dict[str, Any]] = []
        if request.system_prompt.strip():
            messages_payload.append({"role": "system", "content": request.system_prompt})
        messages_payload.extend(_serialize_message(m) for m in request.messages)

        body: dict[str, Any] = {
            "model": request.model.model_id,
            "messages": messages_payload,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": request.max_output_tokens or request.model.max_output_tokens,
        }
        if request.temperature is not None:
            body["temperature"] = request.temperature
        if request.tools:
            body["tools"] = list(request.tools)
            body["tool_choice"] = "auto"

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }

        own_client = self._http_client is None
        client = self._http_client or httpx.AsyncClient(timeout=self._timeout_sec)
        t0 = time.perf_counter()
        first_event_ms: float | None = None
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_buffers: dict[int, dict[str, str]] = {}
        finish_reason = "stop"
        raw_usage: dict[str, Any] | None = None

        try:
            async with client.stream("POST", self._endpoint(), headers=headers, json=body) as resp:
                if resp.status_code in (408, 409, 429) or resp.status_code >= 500:
                    err_body = (await resp.aread()).decode("utf-8", errors="replace")[:400]
                    raise TransientLLMError(
                        f"Upstream HTTP {resp.status_code}: {err_body}",
                        status_code=resp.status_code,
                    )
                if resp.status_code >= 400:
                    err_body = (await resp.aread()).decode("utf-8", errors="replace")[:400]
                    raise LLMProviderError(
                        f"LLM HTTP {resp.status_code}: {err_body}",
                        status_code=resp.status_code,
                    )

                async for line in resp.aiter_lines():
                    if cancel_event is not None and cancel_event.is_set():
                        raise asyncio.CancelledError("LLM stream cancelled by caller.")
                    if not line or not line.startswith("data:"):
                        continue
                    payload_str = line[5:].strip()
                    if payload_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(payload_str)
                    except json.JSONDecodeError:
                        continue

                    if isinstance(chunk.get("usage"), dict):
                        raw_usage = chunk["usage"]

                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0]
                    if choice.get("finish_reason"):
                        finish_reason = str(choice["finish_reason"])
                    delta = choice.get("delta") or {}
                    if not isinstance(delta, dict):
                        continue

                    text_delta = delta.get("content")
                    if isinstance(text_delta, str) and text_delta:
                        if first_event_ms is None:
                            first_event_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        content_parts.append(text_delta)
                        if on_text_delta is not None:
                            on_text_delta(text_delta)

                    reason_delta = delta.get("reasoning_content")
                    if isinstance(reason_delta, str) and reason_delta:
                        if first_event_ms is None:
                            first_event_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        reasoning_parts.append(reason_delta)

                    raw_tcs = delta.get("tool_calls") or []
                    for tc_delta in raw_tcs:
                        if first_event_ms is None:
                            first_event_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        idx = int(tc_delta.get("index", 0))
                        buf = tool_buffers.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                        if tc_delta.get("id"):
                            buf["id"] = str(tc_delta["id"])
                        fn = tc_delta.get("function") or {}
                        if fn.get("name"):
                            buf["name"] += str(fn["name"])
                        if fn.get("arguments"):
                            buf["arguments"] += str(fn["arguments"])
        except (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError) as exc:
            raise TransientLLMError(f"Upstream connection error: {exc}") from exc
        finally:
            if own_client:
                await client.aclose()

        tool_calls = tuple(
            ToolCall(
                id=buf["id"] or f"call_{idx}",
                name=buf["name"].strip(),
                arguments=_parse_tool_arguments(buf["arguments"]),
            )
            for idx, buf in sorted(tool_buffers.items())
            if buf["name"].strip()
        )
        normalized_stop = "tool_use" if tool_calls else finish_reason
        usage = _extract_usage(request.model.model_id, raw_usage)
        return LLMResponse(
            content="".join(content_parts),
            tool_calls=tool_calls,
            usage=usage,
            stop_reason=normalized_stop,
            model=request.model.key,
            ttft_ms=first_event_ms,
            provider_first_event_ms=first_event_ms,
            reasoning_content="".join(reasoning_parts),
        )
