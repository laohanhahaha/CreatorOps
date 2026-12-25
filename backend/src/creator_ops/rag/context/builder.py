"""Parent-chunk hydration, deduplication, and structured citation packaging."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence

from creator_ops.rag.types import Citation, RankedCandidate


def build_citations_and_context(
    conn: sqlite3.Connection,
    ranked_candidates: Sequence[RankedCandidate],
    *,
    top_k: int = 5,
    max_context_chars: int = 6000,
) -> tuple[tuple[Citation, ...], str]:
    """
    Hydrate parent chunks and video titles from SQLite, deduplicate sibling child hits
    sharing the same `parent_id`, and assemble verifiable Citation objects + LLM context text.
    """
    if not ranked_candidates or top_k <= 0:
        return (), ""

    selected: list[RankedCandidate] = []
    seen_parents: set[str] = set()
    for rc in ranked_candidates:
        pid = rc.candidate.parent_id
        if pid in seen_parents:
            continue
        seen_parents.add(pid)
        selected.append(rc)
        if len(selected) >= top_k:
            break

    parent_ids = [rc.candidate.parent_id for rc in selected]
    video_ids = list(dict.fromkeys(rc.candidate.video_id for rc in selected))

    p_placeholders = ",".join("?" for _ in parent_ids)
    parent_rows = {
        str(r["parent_id"]): r
        for r in conn.execute(
            f"SELECT parent_id, content, location_label, time_start_sec, time_end_sec "
            f"FROM parent_chunks WHERE parent_id IN ({p_placeholders})",
            parent_ids,
        ).fetchall()
    }

    v_placeholders = ",".join("?" for _ in video_ids)
    video_titles = {
        str(r["video_id"]): str(r["title"])
        for r in conn.execute(
            f"SELECT video_id, title FROM videos WHERE video_id IN ({v_placeholders})",
            video_ids,
        ).fetchall()
    }

    citations: list[Citation] = []
    context_blocks: list[str] = []
    used_chars = 0

    for idx, rc in enumerate(selected, start=1):
        cand = rc.candidate
        p_row = parent_rows.get(cand.parent_id)
        parent_content = str(p_row["content"]) if p_row is not None else cand.text
        v_title = video_titles.get(cand.video_id, cand.video_id)
        cid_label = f"C{idx}"

        citation = Citation(
            citation_id=cid_label,
            child_id=cand.child_id,
            parent_id=cand.parent_id,
            doc_id=cand.doc_id,
            video_id=cand.video_id,
            video_title=v_title,
            source_type=cand.source_type,
            location_label=cand.location_label,
            time_start_sec=cand.time_start_sec,
            time_end_sec=cand.time_end_sec,
            quote=cand.text,
            parent_content=parent_content,
            authority_weight=cand.authority_weight,
            dense_rank=cand.dense_rank,
            bm25_rank=cand.bm25_rank,
            rrf_score=cand.rrf_score,
            rerank_score=rc.rerank_score,
            final_score=rc.final_score,
            governance_notes=rc.governance_notes,
        )
        citations.append(citation)

        loc = cand.location_label or "未知位置"
        block = (
            f"[{cid_label}] 视频: {v_title} ({cand.video_id}) | 来源: {cand.source_type} | 位置: {loc}\n"
            f"命中摘录: {cand.text}\n"
            f"上下文原文:\n{parent_content}"
        )
        if used_chars + len(block) <= max_context_chars or not context_blocks:
            context_blocks.append(block)
            used_chars += len(block) + 2

    return tuple(citations), "\n\n---\n\n".join(context_blocks)
