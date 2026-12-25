"""Text and subtitle cleaning preserving technical identifiers, flags, and numbers."""

from __future__ import annotations

import re

_ASS_TAG_RE = re.compile(r"\{\\[^}]+\}")
_HTML_TAG_RE = re.compile(r"</?(?:i|b|u|font|c|v|ruby|rt)[^>]*>", re.IGNORECASE)
_MULTI_SPACE_RE = re.compile(r"[ \t\u3000]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def clean_subtitle_text(text: str) -> str:
    """Strip subtitle formatting markup while preserving code, flags, and numbers."""
    cleaned = _ASS_TAG_RE.sub("", text)
    cleaned = _HTML_TAG_RE.sub("", cleaned)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in cleaned.split("\n")]
    return " ".join(line for line in lines if line)


def clean_document_text(text: str) -> str:
    """Normalize line endings and excessive blank lines without altering code blocks."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    return _MULTI_NEWLINE_RE.sub("\n\n", normalized)


def estimate_tokens(text: str) -> int:
    """Fast token estimate calibrated for mixed Chinese/English technical text."""
    cjk_chars = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other_chars = len(text) - cjk_chars
    return max(1, int(cjk_chars * 0.9 + other_chars * 0.3))
