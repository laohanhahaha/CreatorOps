"""SQLite schema for the CreatorOps platform help & policy knowledge base (M8)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

PLATFORM_KB_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS platform_kb_documents (
    doc_id TEXT PRIMARY KEY,
    category TEXT NOT NULL CHECK (
        category IN (
            'studio_guide',
            'upload_manage',
            'follower_comment',
            'account_auth',
            'monetization',
            'community_rules'
        )
    ),
    source_type TEXT NOT NULL CHECK (
        source_type IN ('policy_amendment', 'platform_policy', 'platform_guide', 'platform_faq')
    ),
    title TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'current' CHECK (
        status IN ('current', 'superseded', 'archived')
    ),
    supersedes_doc_id TEXT,
    authority_weight REAL NOT NULL DEFAULT 1.0,
    client_platform TEXT NOT NULL DEFAULT 'all' CHECK (
        client_platform IN ('all', 'web', 'ios', 'android', 'desktop_win', 'desktop_mac')
    ),
    min_client_version TEXT NOT NULL DEFAULT '',
    max_client_version TEXT NOT NULL DEFAULT '',
    min_version_code INTEGER NOT NULL DEFAULT 0,
    max_version_code INTEGER NOT NULL DEFAULT 999999999,
    user_role TEXT NOT NULL DEFAULT 'all' CHECK (
        user_role IN ('all', 'creator', 'verified_creator', 'incentive_enabled', 'partner')
    ),
    effective_from TEXT NOT NULL DEFAULT '2025-01-01',
    effective_to TEXT NOT NULL DEFAULT '',
    effective_from_int INTEGER NOT NULL DEFAULT 20250101,
    effective_to_int INTEGER NOT NULL DEFAULT 99991231,
    entry_path TEXT NOT NULL DEFAULT '',
    deep_link TEXT NOT NULL DEFAULT '',
    rule_ref TEXT NOT NULL DEFAULT '',
    content_sha256 TEXT NOT NULL DEFAULT '',
    raw_content TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_pkb_docs_filter
    ON platform_kb_documents(category, status, client_platform, user_role);

CREATE INDEX IF NOT EXISTS idx_pkb_docs_effective
    ON platform_kb_documents(effective_from_int, effective_to_int, status);

CREATE TABLE IF NOT EXISTS platform_kb_parents (
    parent_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    category TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    location_label TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL,
    token_estimate INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (doc_id) REFERENCES platform_kb_documents(doc_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_pkb_parents_doc
    ON platform_kb_parents(doc_id, chunk_index);

CREATE TABLE IF NOT EXISTS platform_kb_children (
    child_id TEXT PRIMARY KEY,
    parent_id TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    category TEXT NOT NULL,
    source_type TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'current',
    chunk_index INTEGER NOT NULL,
    authority_weight REAL NOT NULL DEFAULT 1.0,
    client_platform TEXT NOT NULL DEFAULT 'all',
    min_version_code INTEGER NOT NULL DEFAULT 0,
    max_version_code INTEGER NOT NULL DEFAULT 999999999,
    user_role TEXT NOT NULL DEFAULT 'all',
    effective_from_int INTEGER NOT NULL DEFAULT 20250101,
    effective_to_int INTEGER NOT NULL DEFAULT 99991231,
    location_label TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL,
    FOREIGN KEY (parent_id) REFERENCES platform_kb_parents(parent_id) ON DELETE CASCADE,
    FOREIGN KEY (doc_id) REFERENCES platform_kb_documents(doc_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_pkb_children_filter
    ON platform_kb_children(category, status, client_platform, user_role);

CREATE INDEX IF NOT EXISTS idx_pkb_children_ranges
    ON platform_kb_children(min_version_code, max_version_code, effective_from_int, effective_to_int);

CREATE VIRTUAL TABLE IF NOT EXISTS platform_kb_fts USING fts5(
    child_id UNINDEXED,
    category UNINDEXED,
    location_label,
    text,
    tokenize = "unicode61 tokenchars '_-.'"
);

CREATE TABLE IF NOT EXISTS platform_kb_versions (
    category TEXT PRIMARY KEY,
    kb_version INTEGER NOT NULL DEFAULT 1,
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""

PLATFORM_KB_TABLES: tuple[str, ...] = (
    "platform_kb_versions",
    "platform_kb_fts",
    "platform_kb_children",
    "platform_kb_parents",
    "platform_kb_documents",
)


def ensure_platform_kb_schema(conn: sqlite3.Connection) -> None:
    """Create all platform help/policy KB tables and FTS5 index idempotently."""
    conn.executescript(PLATFORM_KB_SCHEMA_SQL)
    conn.commit()


def init_platform_kb_db(db_path: Path) -> sqlite3.Connection:
    from .schema import open_db

    conn = open_db(db_path)
    ensure_platform_kb_schema(conn)
    return conn
