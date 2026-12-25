"""Parent-child chunking for timestamped subtitles, tutorials, errata, and approved Q&As."""

from __future__ import annotations

import re
from collections.abc import Sequence

from creator_ops.rag.types import (
    ChildChunkData,
    DocumentInput,
    ParentChunkData,
    SubtitleSegment,
)

from .cleaner import clean_document_text, estimate_tokens
from .parser import format_timestamp, looks_like_subtitles, parse_markdown_sections, parse_subtitles

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？.!?\n])\s*")


def chunk_subtitle_document(
    doc: DocumentInput,
    segments: Sequence[SubtitleSegment],
    *,
    child_max_chars: int = 240,
    child_max_duration_sec: float = 35.0,
    parent_max_chars: int = 720,
    parent_max_duration_sec: float = 120.0,
    child_overlap_segments: int = 1,
) -> tuple[list[ParentChunkData], list[ChildChunkData]]:
    """Build timestamp-aligned parent-child chunks from subtitle cues."""
    if not segments:
        return [], []

    authority = doc.resolved_authority_weight()
    parent_groups: list[list[SubtitleSegment]] = []
    cur_group: list[SubtitleSegment] = []
    cur_chars = 0

    for seg in segments:
        seg_len = len(seg.text)
        if cur_group:
            span = seg.end_sec - cur_group[0].start_sec
            if cur_chars + seg_len > parent_max_chars or span > parent_max_duration_sec:
                parent_groups.append(cur_group)
                cur_group = []
                cur_chars = 0
        cur_group.append(seg)
        cur_chars += seg_len + 1
    if cur_group:
        parent_groups.append(cur_group)

    parents: list[ParentChunkData] = []
    children: list[ChildChunkData] = []
    child_seq = 0

    for p_idx, group in enumerate(parent_groups):
        p_start = group[0].start_sec
        p_end = group[-1].end_sec
        p_label = f"{format_timestamp(p_start)}-{format_timestamp(p_end)}"
        p_lines = [f"[{format_timestamp(s.start_sec)}] {s.text}" for s in group]
        p_content = "\n".join(p_lines)
        parent_id = f"{doc.doc_id}::p{p_idx:04d}"

        parents.append(
            ParentChunkData(
                parent_id=parent_id,
                doc_id=doc.doc_id,
                video_id=doc.video_id,
                chunk_index=p_idx,
                location_label=p_label,
                time_start_sec=p_start,
                time_end_sec=p_end,
                content=p_content,
                token_estimate=estimate_tokens(p_content),
            )
        )

        # Slide fine-grained child windows inside this parent group
        start_i = 0
        while start_i < len(group):
            win: list[SubtitleSegment] = []
            win_chars = 0
            idx = start_i
            while idx < len(group):
                seg = group[idx]
                span = seg.end_sec - group[start_i].start_sec
                if win and (
                    win_chars + len(seg.text) > child_max_chars or span > child_max_duration_sec
                ):
                    break
                win.append(seg)
                win_chars += len(seg.text) + 1
                idx += 1

            c_start = win[0].start_sec
            c_end = win[-1].end_sec
            c_label = format_timestamp(c_start)
            c_text = " ".join(s.text for s in win)
            if doc.title:
                c_text = f"[{doc.title} | {c_label}] {c_text}"

            children.append(
                ChildChunkData(
                    child_id=f"{doc.doc_id}::c{child_seq:04d}",
                    parent_id=parent_id,
                    doc_id=doc.doc_id,
                    video_id=doc.video_id,
                    chunk_index=child_seq,
                    source_type=doc.source_type,
                    status=doc.status,
                    software_version=doc.software_version,
                    location_label=c_label,
                    time_start_sec=c_start,
                    time_end_sec=c_end,
                    authority_weight=authority,
                    text=c_text,
                )
            )
            child_seq += 1

            if idx >= len(group):
                break
            step = max(1, len(win) - child_overlap_segments)
            start_i += step

    return parents, children


def _split_long_block(text: str, *, max_chars: int, overlap_chars: int) -> list[str]:
    cleaned = clean_document_text(text)
    if len(cleaned) <= max_chars:
        return [cleaned] if cleaned else []

    pieces = [p.strip() for p in _SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]
    if not pieces:
        return [cleaned]

    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0

    for piece in pieces:
        if len(piece) > max_chars:
            if cur:
                chunks.append(" ".join(cur))
                cur = []
                cur_len = 0
            step = max(1, max_chars - overlap_chars)
            for pos in range(0, len(piece), step):
                part = piece[pos : pos + max_chars].strip()
                if part:
                    chunks.append(part)
            continue

        if cur and cur_len + len(piece) + 1 > max_chars:
            chunks.append(" ".join(cur))
            # Retain trailing overlap sentences
            retained: list[str] = []
            retained_len = 0
            for prev in reversed(cur):
                if retained_len + len(prev) > overlap_chars:
                    break
                retained.append(prev)
                retained_len += len(prev) + 1
            cur = list(reversed(retained))
            cur_len = sum(len(x) + 1 for x in cur)

        cur.append(piece)
        cur_len += len(piece) + 1

    if cur:
        chunks.append(" ".join(cur))
    return chunks


def chunk_text_document(
    doc: DocumentInput,
    *,
    parent_max_chars: int = 750,
    child_max_chars: int = 260,
    child_overlap_chars: int = 40,
) -> tuple[list[ParentChunkData], list[ChildChunkData]]:
    """Build parent-child chunks for errata, resource links, approved Q&As, and tutorial notes."""
    cleaned = clean_document_text(doc.content)
    if not cleaned:
        return [], []

    authority = doc.resolved_authority_weight()
    default_label = doc.resolved_location_label()

    # Keep short authoritative notes intact as 1 Parent + 1 Child
    if (
        doc.source_type in ("pinned_errata", "resource_link", "approved_qa")
        and len(cleaned) <= parent_max_chars
    ):
        parent_id = f"{doc.doc_id}::p0000"
        child_id = f"{doc.doc_id}::c0000"
        header = f"[{default_label}] " if default_label else ""
        if doc.title and doc.title != default_label:
            header = f"[{default_label} | {doc.title}] "
        parent = ParentChunkData(
            parent_id=parent_id,
            doc_id=doc.doc_id,
            video_id=doc.video_id,
            chunk_index=0,
            location_label=default_label,
            time_start_sec=None,
            time_end_sec=None,
            content=cleaned,
            token_estimate=estimate_tokens(cleaned),
        )
        child = ChildChunkData(
            child_id=child_id,
            parent_id=parent_id,
            doc_id=doc.doc_id,
            video_id=doc.video_id,
            chunk_index=0,
            source_type=doc.source_type,
            status=doc.status,
            software_version=doc.software_version,
            location_label=default_label,
            time_start_sec=None,
            time_end_sec=None,
            authority_weight=authority,
            text=f"{header}{cleaned}",
        )
        return [parent], [child]

    sections = parse_markdown_sections(cleaned, default_title=doc.title or default_label)
    if not sections:
        return [], []

    parents: list[ParentChunkData] = []
    children: list[ChildChunkData] = []
    p_seq = 0
    c_seq = 0

    for sec in sections:
        label = sec.heading_path or default_label
        parent_blocks = _split_long_block(sec.content, max_chars=parent_max_chars, overlap_chars=60)
        for p_block in parent_blocks:
            parent_id = f"{doc.doc_id}::p{p_seq:04d}"
            parents.append(
                ParentChunkData(
                    parent_id=parent_id,
                    doc_id=doc.doc_id,
                    video_id=doc.video_id,
                    chunk_index=p_seq,
                    location_label=label,
                    time_start_sec=None,
                    time_end_sec=None,
                    content=p_block,
                    token_estimate=estimate_tokens(p_block),
                )
            )
            p_seq += 1

            child_blocks = _split_long_block(
                p_block, max_chars=child_max_chars, overlap_chars=child_overlap_chars
            )
            for c_block in child_blocks:
                prefix = f"[{label}] " if label else ""
                children.append(
                    ChildChunkData(
                        child_id=f"{doc.doc_id}::c{c_seq:04d}",
                        parent_id=parent_id,
                        doc_id=doc.doc_id,
                        video_id=doc.video_id,
                        chunk_index=c_seq,
                        source_type=doc.source_type,
                        status=doc.status,
                        software_version=doc.software_version,
                        location_label=label,
                        time_start_sec=None,
                        time_end_sec=None,
                        authority_weight=authority,
                        text=f"{prefix}{c_block}",
                    )
                )
                c_seq += 1

    return parents, children


def chunk_document(doc: DocumentInput) -> tuple[list[ParentChunkData], list[ChildChunkData]]:
    """Dispatch document chunking based on format and source type."""
    fmt = doc.content_format
    is_sub = fmt in ("srt", "vtt") or (
        fmt == "auto" and (doc.source_type == "subtitle" or looks_like_subtitles(doc.content))
    )
    if is_sub:
        segments = parse_subtitles(doc.content)
        if segments:
            return chunk_subtitle_document(doc, segments)
    return chunk_text_document(doc)
