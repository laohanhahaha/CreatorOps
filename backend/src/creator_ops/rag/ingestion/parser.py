"""Parsers for SRT/VTT timestamped subtitles and structured Markdown documents."""

from __future__ import annotations

import re
from dataclasses import dataclass

from creator_ops.rag.types import SubtitleSegment

from .cleaner import clean_document_text, clean_subtitle_text

_TIMESTAMP_LINE_RE = re.compile(
    r"^(?:(?P<h1>\d{1,2}):)?(?P<m1>\d{2}):(?P<s1>\d{2})[,.](?P<ms1>\d{3})"
    r"\s*-->\s*"
    r"(?:(?P<h2>\d{1,2}):)?(?P<m2>\d{2}):(?P<s2>\d{2})[,.](?P<ms2>\d{3})"
)
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


@dataclass(frozen=True, slots=True)
class MarkdownSection:
    """Markdown section with breadcrumb heading hierarchy."""

    heading_path: str
    content: str


def format_timestamp(seconds: float | None) -> str:
    """Format seconds into `MM:SS` or `H:MM:SS` video location labels."""
    if seconds is None or seconds < 0:
        return ""
    total = round(seconds)
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _parse_ts_parts(h: str | None, m: str, s: str, ms: str) -> float:
    return int(h or 0) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def looks_like_subtitles(raw_text: str) -> bool:
    """Detect whether text contains SRT or WebVTT timestamp cues."""
    sample = raw_text.lstrip("\ufeff").strip()
    if sample.startswith("WEBVTT"):
        return True
    return any(_TIMESTAMP_LINE_RE.match(line.strip()) for line in sample.splitlines()[:40])


def parse_subtitles(raw_text: str) -> list[SubtitleSegment]:
    """Parse SRT or WebVTT subtitle content into ordered timestamped segments."""
    text = raw_text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n\s*\n", text.strip())
    segments: list[SubtitleSegment] = []

    for block in blocks:
        lines = [line.strip() for line in block.split("\n") if line.strip()]
        if not lines or lines[0].upper().startswith(("WEBVTT", "NOTE", "STYLE")):
            continue

        ts_idx = -1
        ts_match: re.Match[str] | None = None
        for idx, line in enumerate(lines[:3]):
            match = _TIMESTAMP_LINE_RE.match(line)
            if match:
                ts_idx = idx
                ts_match = match
                break
        if ts_match is None or ts_idx < 0:
            continue

        body_lines = lines[ts_idx + 1 :]
        body = clean_subtitle_text("\n".join(body_lines))
        if not body:
            continue

        start_sec = _parse_ts_parts(
            ts_match.group("h1"),
            ts_match.group("m1"),
            ts_match.group("s1"),
            ts_match.group("ms1"),
        )
        end_sec = _parse_ts_parts(
            ts_match.group("h2"),
            ts_match.group("m2"),
            ts_match.group("s2"),
            ts_match.group("ms2"),
        )
        segments.append(
            SubtitleSegment(
                index=len(segments),
                start_sec=start_sec,
                end_sec=max(start_sec, end_sec),
                text=body,
            )
        )

    return segments


def parse_markdown_sections(raw_text: str, *, default_title: str = "") -> list[MarkdownSection]:
    """Split Markdown into heading-scoped sections while preserving fenced code blocks."""
    cleaned = clean_document_text(raw_text)
    if not cleaned:
        return []

    sections: list[MarkdownSection] = []
    heading_stack: list[tuple[int, str]] = []
    buf: list[str] = []
    in_fence = False

    def flush() -> None:
        body = "\n".join(buf).strip()
        buf.clear()
        if not body:
            return
        path = " > ".join(title for _, title in heading_stack) or default_title
        sections.append(MarkdownSection(heading_path=path, content=body))

    for line in cleaned.split("\n"):
        stripped = line.strip()
        if stripped.startswith(("```", "~~~")):
            in_fence = not in_fence
            buf.append(line)
            continue

        if not in_fence:
            match = _HEADING_RE.match(line)
            if match:
                flush()
                level = len(match.group(1))
                title = match.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                continue

        buf.append(line)

    flush()
    return sections
