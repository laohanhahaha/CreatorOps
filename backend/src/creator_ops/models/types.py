"""Core LLM request/response models, pricing, and client protocol."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Protocol

MessageRole = Literal["system", "user", "assistant", "tool"]

# Per-1M token USD pricing table (input, cache_hit_input, output)
_MODEL_PRICING_PER_1M: dict[str, tuple[float, float, float]] = {
    "deepseek-chat": (0.27, 0.07, 1.10),
    "deepseek-reasoner": (0.55, 0.14, 2.19),
    "deepseek-flash": (0.14, 0.035, 0.55),
}

_PROVIDER_DEFAULT_BASE_URLS: dict[str, str] = {
    "deepseek": "https://api.deepseek.com/v1",
    "openai": "https://api.openai.com/v1",
}

_PROVIDER_API_KEY_ENVS: dict[str, str] = {
    "deepseek": "DEEPSEEK_API_KEY",
    "openai": "OPENAI_API_KEY",
}


class TransientLLMError(RuntimeError):
    """Retryable upstream LLM error (HTTP 429/5xx, network timeout, transient disconnect)."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class LLMProviderError(RuntimeError):
    """Non-retryable LLM client/configuration error (e.g., invalid key or HTTP 400)."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Resolved model configuration decoupled from any third-party agent SDK."""

    provider: str
    model_id: str
    base_url: str | None = None
    api_key_env: str = "DEEPSEEK_API_KEY"
    context_window: int = 128_000
    max_output_tokens: int = 4096

    @property
    def key(self) -> str:
        return f"{self.provider}/{self.model_id}"


def resolve_model_spec(model: str | ModelSpec, *, base_url: str | None = None) -> ModelSpec:
    """Parse `<provider>/<model_id>` strings into a typed ModelSpec."""
    if isinstance(model, ModelSpec):
        if base_url and base_url != model.base_url:
            return ModelSpec(
                provider=model.provider,
                model_id=model.model_id,
                base_url=base_url,
                api_key_env=model.api_key_env,
                context_window=model.context_window,
                max_output_tokens=model.max_output_tokens,
            )
        return model

    raw = model.strip()
    if "/" in raw:
        provider, model_id = raw.split("/", 1)
    else:
        provider, model_id = "deepseek", raw
    provider = provider.strip().lower()
    model_id = model_id.strip()
    resolved_url = (base_url or "").strip() or _PROVIDER_DEFAULT_BASE_URLS.get(provider)
    env_var = _PROVIDER_API_KEY_ENVS.get(provider, f"{provider.upper()}_API_KEY")
    return ModelSpec(
        provider=provider,
        model_id=model_id,
        base_url=resolved_url,
        api_key_env=env_var,
    )


def estimate_cost_usd(
    model_id: str,
    *,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
) -> float:
    """Compute approximate USD cost respecting DeepSeek prompt cache hits."""
    rates = _MODEL_PRICING_PER_1M.get(model_id)
    if rates is None:
        return 0.0
    in_rate, hit_rate, out_rate = rates
    billable_miss = max(0, input_tokens - cache_read_tokens)
    cost = (
        (billable_miss * in_rate)
        + (cache_read_tokens * hit_rate)
        + (output_tokens * out_rate)
    ) / 1_000_000.0
    return round(cost, 6)


@dataclass(frozen=True, slots=True)
class ToolCall:
    """Normalized model tool invocation."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "arguments": dict(self.arguments)}


@dataclass(frozen=True, slots=True)
class ChatMessage:
    """Provider-agnostic chat turn message."""

    role: MessageRole
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    tool_name: str | None = None
    is_error: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            data["tool_calls"] = [tc.to_dict() for tc in self.tool_calls]
        if self.tool_call_id is not None:
            data["tool_call_id"] = self.tool_call_id
        if self.tool_name is not None:
            data["tool_name"] = self.tool_name
        if self.is_error:
            data["is_error"] = True
        if self.metadata:
            data["metadata"] = dict(self.metadata)
        return data

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ChatMessage:
        calls = tuple(
            ToolCall(
                id=str(tc.get("id") or ""),
                name=str(tc.get("name") or ""),
                arguments=dict(tc.get("arguments") or {}),
            )
            for tc in (raw.get("tool_calls") or [])
        )
        return cls(
            role=raw["role"],
            content=str(raw.get("content") or ""),
            tool_calls=calls,
            tool_call_id=raw.get("tool_call_id"),
            tool_name=raw.get("tool_name"),
            is_error=bool(raw.get("is_error", False)),
            metadata=dict(raw.get("metadata") or {}),
        )


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Normalized LLM token usage & cost accounting."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0

    def __post_init__(self) -> None:
        if self.total_tokens == 0 and (self.input_tokens or self.output_tokens):
            object.__setattr__(self, "total_tokens", self.input_tokens + self.output_tokens)

    def add(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            cost_usd=round(self.cost_usd + other.cost_usd, 6),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class LLMRequest:
    """Structured chat-completion request passed to a ChatClient."""

    model: ModelSpec
    system_prompt: str
    messages: tuple[ChatMessage, ...]
    tools: tuple[dict[str, Any], ...] = ()
    max_output_tokens: int | None = None
    temperature: float | None = 0.0


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Structured chat-completion result returned by a ChatClient."""

    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    usage: TokenUsage = field(default_factory=TokenUsage)
    stop_reason: str = "stop"
    model: str = ""
    ttft_ms: float | None = None
    provider_first_event_ms: float | None = None
    reasoning_content: str = ""


class ChatClient(Protocol):
    """Protocol implemented by OpenAICompatibleChatClient and MockChatClient."""

    model: ModelSpec

    async def complete(
        self,
        request: LLMRequest,
        *,
        cancel_event: asyncio.Event | None = None,
        on_text_delta: Callable[[str], None] | None = None,
    ) -> LLMResponse: ...
