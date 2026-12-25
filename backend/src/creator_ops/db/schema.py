"""SQLite schema for videos, parent/child chunks, FTS5 sparse search, reviews, and knowledge gaps."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS videos (
    video_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    series TEXT NOT NULL DEFAULT '',
    published_at TEXT NOT NULL DEFAULT '',
    software_name TEXT NOT NULL DEFAULT '',
    software_version TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS knowledge_documents (
    doc_id TEXT PRIMARY KEY,
    video_id TEXT NOT NULL,
    source_type TEXT NOT NULL CHECK (
        source_type IN ('subtitle', 'pinned_errata', 'resource_link', 'approved_qa', 'doc_note')
    ),
    title TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'current' CHECK (
        status IN ('current', 'superseded', 'archived')
    ),
    supersedes_doc_id TEXT,
    authority_weight REAL NOT NULL DEFAULT 1.0,
    software_version TEXT NOT NULL DEFAULT '',
    content_sha256 TEXT NOT NULL DEFAULT '',
    raw_content TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (video_id) REFERENCES videos(video_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_kdocs_video_status
    ON knowledge_documents(video_id, status, source_type);

CREATE TABLE IF NOT EXISTS parent_chunks (
    parent_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    video_id TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    location_label TEXT NOT NULL DEFAULT '',
    time_start_sec REAL,
    time_end_sec REAL,
    content TEXT NOT NULL,
    token_estimate INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (doc_id) REFERENCES knowledge_documents(doc_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_parents_doc_order
    ON parent_chunks(doc_id, chunk_index);

CREATE TABLE IF NOT EXISTS child_chunks (
    child_id TEXT PRIMARY KEY,
    parent_id TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    video_id TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    source_type TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'current',
    software_version TEXT NOT NULL DEFAULT '',
    location_label TEXT NOT NULL DEFAULT '',
    time_start_sec REAL,
    time_end_sec REAL,
    authority_weight REAL NOT NULL DEFAULT 1.0,
    text TEXT NOT NULL,
    FOREIGN KEY (parent_id) REFERENCES parent_chunks(parent_id) ON DELETE CASCADE,
    FOREIGN KEY (doc_id) REFERENCES knowledge_documents(doc_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_children_filter
    ON child_chunks(video_id, status, source_type);

CREATE VIRTUAL TABLE IF NOT EXISTS child_chunks_fts USING fts5(
    child_id UNINDEXED,
    video_id UNINDEXED,
    location_label,
    text,
    tokenize = "unicode61 tokenchars '_-.'"
);

CREATE TABLE IF NOT EXISTS comments (
    comment_id TEXT PRIMARY KEY,
    video_id TEXT NOT NULL,
    author_name TEXT NOT NULL DEFAULT 'viewer',
    content TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (video_id) REFERENCES videos(video_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS review_drafts (
    draft_id TEXT PRIMARY KEY,
    comment_id TEXT NOT NULL,
    video_id TEXT NOT NULL,
    action TEXT NOT NULL CHECK (
        action IN ('reply_with_citation', 'ask_clarification', 'check_resource', 'escalate_human', 'knowledge_gap')
    ),
    draft_text TEXT NOT NULL,
    citations_json TEXT NOT NULL DEFAULT '[]',
    retrieval_trace_json TEXT NOT NULL DEFAULT '{}',
    review_status TEXT NOT NULL DEFAULT 'pending' CHECK (
        review_status IN ('pending', 'approved', 'edited_approved', 'rejected')
    ),
    final_text TEXT,
    promoted_doc_id TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (comment_id) REFERENCES comments(comment_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_reviews_status
    ON review_drafts(review_status, video_id);

CREATE TABLE IF NOT EXISTS knowledge_gaps (
    gap_id TEXT PRIMARY KEY,
    video_id TEXT NOT NULL,
    comment_id TEXT,
    question TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'missing_answer',
    status TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'resolved', 'ignored')),
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS video_kb_versions (
    video_id TEXT PRIMARY KEY,
    kb_version INTEGER NOT NULL DEFAULT 1,
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


def normalize_for_fts(text: str) -> str:
    """Keep ASCII technical identifiers verbatim while expanding CJK runs into bigrams."""

    def _expand(match: re.Match[str]) -> str:
        run = match.group(0)
        if len(run) == 1:
            return f" {run} "
        bigrams = " ".join(run[i : i + 2] for i in range(len(run) - 1))
        return f" {bigrams} "

    return CJK_RUN_RE.sub(_expand, text)


def open_db(db_path: Path) -> sqlite3.Connection:
    """Open SQLite connection with row_factory and WAL mode."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path) -> sqlite3.Connection:
    """Initialize all tables and FTS5 indexes idempotently."""
    from .platform_kb_schema import PLATFORM_KB_SCHEMA_SQL
    from .platform_schema import PLATFORM_SCHEMA_SQL

    conn = open_db(db_path)
    conn.executescript(SCHEMA_SQL)
    conn.executescript(PLATFORM_SCHEMA_SQL)
    conn.executescript(PLATFORM_KB_SCHEMA_SQL)
    conn.commit()
    return conn
