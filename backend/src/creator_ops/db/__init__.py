"""SQLite metadata, CreatorOps platform tables, business workflow, and FTS5 sparse index layer."""

from .platform_kb_schema import (
    PLATFORM_KB_SCHEMA_SQL,
    PLATFORM_KB_TABLES,
    ensure_platform_kb_schema,
    init_platform_kb_db,
)
from .platform_schema import (
    PLATFORM_SCHEMA_SQL,
    PLATFORM_TABLES,
    ensure_platform_schema,
    init_platform_db,
)
from .schema import init_db, normalize_for_fts, open_db

__all__ = [
    "PLATFORM_KB_SCHEMA_SQL",
    "PLATFORM_KB_TABLES",
    "PLATFORM_SCHEMA_SQL",
    "PLATFORM_TABLES",
    "ensure_platform_kb_schema",
    "ensure_platform_schema",
    "init_db",
    "init_platform_db",
    "init_platform_kb_db",
    "normalize_for_fts",
    "open_db",
]
