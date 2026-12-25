"""CLI and library seeding helper for the CreatorOps platform help & policy KB (M8)."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from creator_ops.config import get_settings
from creator_ops.db.platform_kb_schema import PLATFORM_KB_TABLES, ensure_platform_kb_schema
from creator_ops.db.schema import open_db
from creator_ops.rag.models import Embedder, Qwen3Embedder

from .corpus import PLATFORM_KB_CORPUS
from .indexer import PlatformKBIndexer
from .vector_store import PlatformMilvusStore, PlatformVectorStore


@dataclass(frozen=True, slots=True)
class PlatformKBSeedResult:
    total_docs: int
    indexed_docs: int
    skipped_docs: int
    total_parents: int
    total_children: int
    vector_enabled: bool
    elapsed_ms: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def seed_platform_kb(
    conn: sqlite3.Connection,
    *,
    vector_store: PlatformVectorStore | None = None,
    embedder: Embedder | None = None,
    reset: bool = False,
    force: bool = False,
) -> PlatformKBSeedResult:
    """Index the built-in 32-doc platform help & policy corpus incrementally."""
    t0 = time.perf_counter()
    ensure_platform_kb_schema(conn)

    if reset:
        with conn:
            for tbl in PLATFORM_KB_TABLES:
                conn.execute(f"DELETE FROM {tbl}")
        if isinstance(vector_store, PlatformMilvusStore):
            vector_store.drop_collection()

    indexer = PlatformKBIndexer(conn, vector_store=vector_store, embedder=embedder)
    indexed = 0
    skipped = 0
    parents = 0
    children = 0
    # Index superseded older docs first, then current docs that supersede them
    ordered = sorted(PLATFORM_KB_CORPUS, key=lambda d: (0 if d.status != "current" else 1, d.doc_id))
    for doc in ordered:
        res = indexer.index_document(doc, force=(force or reset))
        if res.indexed:
            indexed += 1
        else:
            skipped += 1
        parents += res.parent_count
        children += res.child_count

    return PlatformKBSeedResult(
        total_docs=len(PLATFORM_KB_CORPUS),
        indexed_docs=indexed,
        skipped_docs=skipped,
        total_parents=parents,
        total_children=children,
        vector_enabled=(vector_store is not None and embedder is not None),
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Index the CreatorOps platform help & policy KB into SQLite FTS5 + Milvus (M8)."
    )
    parser.add_argument("--db", type=Path, default=None)
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-vector", action="store_true", help="Index SQLite FTS5 only.")
    args = parser.parse_args()

    cfg = get_settings()
    db_path = args.db or cfg.resolved_sqlite_path()
    conn = open_db(db_path)
    store: PlatformMilvusStore | None = None
    emb: Qwen3Embedder | None = None
    try:
        if not args.no_vector:
            store = PlatformMilvusStore(
                uri=cfg.milvus_uri,
                collection_name=cfg.platform_milvus_collection,
                dim=cfg.embedding_dim,
                token=cfg.milvus_token,
            )
            hf_endpoint = cfg.hf_endpoint or os.environ.get("HF_ENDPOINT") or "https://hf-mirror.com"
            emb = Qwen3Embedder(
                cfg.embedding_model,
                dim=cfg.embedding_dim,
                device=cfg.model_device,
                dtype=cfg.model_dtype,
                max_length=cfg.embedding_max_length,
                hf_endpoint=hf_endpoint,
            )
        res = seed_platform_kb(
            conn,
            vector_store=store,
            embedder=emb,
            reset=args.reset,
            force=args.force,
        )
        print(
            json.dumps(
                {
                    "db_path": str(db_path),
                    "milvus_collection": cfg.platform_milvus_collection if store else None,
                    "seed": res.to_dict(),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    finally:
        if store is not None:
            store.close()
        conn.close()


if __name__ == "__main__":
    main()
