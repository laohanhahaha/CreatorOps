"""Typed custom stream event emitter bridging LangGraph StreamWriter to SSE."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


def emit_stream_event(
    writer: Callable[[Any], None] | None,
    event: str,
    data: dict[str, Any],
) -> None:
    """Safely emit a structured SSE-compatible payload via LangGraph StreamWriter."""
    if writer is None:
        return
    try:
        writer({"event": event, "data": data})
    except Exception:
        # Never break graph execution when invoked outside streaming mode.
        return
