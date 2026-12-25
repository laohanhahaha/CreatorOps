"""Model provider abstractions, OpenAI-compatible async client, and test doubles."""

from .client import OpenAICompatibleChatClient
from .mock import MockChatClient, mock_text_response, mock_tool_response
from .types import (
    ChatClient,
    ChatMessage,
    LLMProviderError,
    LLMRequest,
    LLMResponse,
    MessageRole,
    ModelSpec,
    TokenUsage,
    ToolCall,
    TransientLLMError,
    estimate_cost_usd,
    resolve_model_spec,
)

__all__ = [
    "ChatClient",
    "ChatMessage",
    "LLMProviderError",
    "LLMRequest",
    "LLMResponse",
    "MessageRole",
    "MockChatClient",
    "ModelSpec",
    "OpenAICompatibleChatClient",
    "TokenUsage",
    "ToolCall",
    "TransientLLMError",
    "estimate_cost_usd",
    "mock_text_response",
    "mock_tool_response",
    "resolve_model_spec",
]
