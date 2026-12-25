"""Framework-independent Comment Triage tool schemas and executors."""

from __future__ import annotations

import json
import sqlite3
import uuid
from typing import Any

from .registry import ToolExecutionResult, ToolRegistry, ToolSpec

VALID_COMMENT_SOURCE_TYPES: frozenset[str] = frozenset(
    {"subtitle", "pinned_errata", "resource_link", "approved_qa", "doc_note"}
)


def build_comment_tool_registry() -> ToolRegistry:
    """Declarative registry of Comment Triage tools."""
    return ToolRegistry(
        [
            ToolSpec(
                name="skill_load",
                route="inline",
                description=(
                    "Load detailed instructions (L2 SKILL.md) for a comment triage Skill "
                    "(`comment-reply`, `technical-support`, `resource-guide`, `knowledge-gap`)."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "Exact Skill name to load."}
                    },
                    "required": ["name"],
                },
            ),
            ToolSpec(
                name="skill_read_resource",
                route="inline",
                description="Read an L3 reference document inside a loaded comment Skill.",
                parameters={
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "Skill name."},
                        "path": {"type": "string", "description": "Relative resource path."},
                    },
                    "required": ["name", "path"],
                },
            ),
            ToolSpec(
                name="get_video_info",
                route="inline",
                description=(
                    "Fetch metadata (title, series, software name/version, summary, and available errata count) "
                    "for a specific video_id, or list all indexed videos when video_id is omitted. "
                    "Call this before rag_search when a comment refers to '这期'/'本期' or lacks explicit tool names."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "video_id": {
                            "type": "string",
                            "description": "Target video_id (e.g. 'ep01'). Omit to list all indexed videos.",
                        }
                    },
                    "required": [],
                },
            ),
            ToolSpec(
                name="rag_search",
                route="inline",
                description=(
                    "Search the creator knowledge base using Hybrid RAG (Milvus dense + SQLite FTS5 BM25 + "
                    "RRF + Qwen3 Reranker + authority governance). Supports query rewrite and multi-query "
                    "decomposition via `extra_queries`. Defaults to the comment's video_id unless `cross_video=true`."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Primary search query (rewrite pronouns like '这期' into explicit entities).",
                        },
                        "extra_queries": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional 1-2 decomposed sub-queries for multi-part/compound questions.",
                        },
                        "video_id": {
                            "type": "string",
                            "description": "Explicit target video_id. Defaults to current comment's video_id.",
                        },
                        "cross_video": {
                            "type": "boolean",
                            "description": "Set true to search across all videos instead of restricting to one video_id.",
                        },
                        "source_types": {
                            "type": "array",
                            "items": {
                                "type": "string",
                                "enum": [
                                    "subtitle",
                                    "pinned_errata",
                                    "resource_link",
                                    "approved_qa",
                                    "doc_note",
                                ],
                            },
                            "description": "Optional filter to restrict to specific source types.",
                        },
                    },
                    "required": ["query"],
                },
            ),
            ToolSpec(
                name="record_knowledge_gap",
                route="inline",
                side_effect="mutating",
                description=(
                    "Log a knowledge gap when the knowledge base lacks evidence or does not cover the viewer's "
                    "hardware/OS/topic premise. Call this before submit_review_draft(action='knowledge_gap')."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "question": {
                            "type": "string",
                            "description": "Concise summary of the unanswered user question or missing topic.",
                        },
                        "category": {
                            "type": "string",
                            "enum": [
                                "missing_fact",
                                "unsupported_platform",
                                "out_of_scope",
                                "potential_new_topic",
                            ],
                            "description": "Knowledge gap category.",
                        },
                        "video_id": {
                            "type": "string",
                            "description": "Associated video_id (defaults to current comment's video_id or 'global').",
                        },
                    },
                    "required": ["question", "category"],
                },
            ),
            ToolSpec(
                name="submit_review_draft",
                route="submit",
                side_effect="mutating",
                description=(
                    "Submit the final structured decision and reply draft for human creator review. "
                    "NEVER auto-publishes. When action='reply_with_citation', `citation_ids` MUST list one or "
                    "more exact citation IDs returned by rag_search in this session (e.g. ['R1-C1'])."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": [
                                "reply_with_citation",
                                "ask_clarification",
                                "check_resource",
                                "escalate_human",
                                "knowledge_gap",
                            ],
                            "description": "Business routing decision.",
                        },
                        "draft_text": {
                            "type": "string",
                            "description": "Proposed reply draft or internal note for the creator.",
                        },
                        "citation_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Verified citation IDs from rag_search (required for reply_with_citation).",
                        },
                        "intent": {
                            "type": "string",
                            "description": "Short classified intent label.",
                        },
                        "reasoning": {
                            "type": "string",
                            "description": "Brief evidence sufficiency & premise-check justification for the creator.",
                        },
                    },
                    "required": ["action", "draft_text", "intent", "reasoning"],
                },
            ),
        ]
    )


def execute_get_video_info(conn: sqlite3.Connection, args: dict[str, Any]) -> ToolExecutionResult:
    video_id = str(args.get("video_id") or "").strip()
    if not video_id:
        rows = conn.execute(
            "SELECT video_id, title, software_name, software_version FROM videos ORDER BY video_id ASC"
        ).fetchall()
        if not rows:
            return ToolExecutionResult(text="No videos indexed yet.")
        lines = [
            f"- {r['video_id']}: {r['title']} ({r['software_name']} {r['software_version']})"
            for r in rows
        ]
        return ToolExecutionResult(
            text="Indexed videos:\n" + "\n".join(lines),
            details={"op": "get_video_info", "count": len(rows)},
        )

    row = conn.execute(
        "SELECT video_id, title, series, published_at, software_name, software_version, summary "
        "FROM videos WHERE video_id = ?",
        (video_id,),
    ).fetchone()
    if row is None:
        return ToolExecutionResult(text=f"Video '{video_id}' not found.", is_error=True)

    doc_stats = conn.execute(
        "SELECT source_type, COUNT(*) AS cnt FROM knowledge_documents "
        "WHERE video_id = ? AND status = 'current' GROUP BY source_type",
        (video_id,),
    ).fetchall()
    counts = {str(r["source_type"]): int(r["cnt"]) for r in doc_stats}
    payload = {
        "video_id": str(row["video_id"]),
        "title": str(row["title"]),
        "series": str(row["series"]),
        "published_at": str(row["published_at"]),
        "software_name": str(row["software_name"]),
        "software_version": str(row["software_version"]),
        "summary": str(row["summary"]),
        "current_documents": counts,
    }
    return ToolExecutionResult(
        text=json.dumps(payload, ensure_ascii=False, indent=2),
        details={"op": "get_video_info", "video_id": video_id},
    )


def execute_record_knowledge_gap(
    conn: sqlite3.Connection,
    *,
    comment_id: str,
    default_video_id: str | None,
    persist: bool,
    args: dict[str, Any],
) -> tuple[ToolExecutionResult, dict[str, Any] | None]:
    question = str(args.get("question") or "").strip()
    category = str(args.get("category") or "missing_fact").strip()
    video_id = str(args.get("video_id") or default_video_id or "global").strip()
    if not question:
        return ToolExecutionResult(text="Missing required argument 'question'.", is_error=True), None

    gap_id = f"gap_{uuid.uuid4().hex[:10]}"
    record = {
        "gap_id": gap_id,
        "video_id": video_id,
        "comment_id": comment_id,
        "question": question,
        "category": category,
    }
    if persist:
        with conn:
            conn.execute(
                """
                INSERT INTO knowledge_gaps (gap_id, video_id, comment_id, question, category, status)
                VALUES (?, ?, ?, ?, ?, 'open')
                """,
                (gap_id, video_id, comment_id, question, category),
            )
    return (
        ToolExecutionResult(
            text=f"Recorded knowledge gap {gap_id} ({category}) for {video_id}.",
            details={"op": "record_knowledge_gap", **record},
        ),
        record,
    )
