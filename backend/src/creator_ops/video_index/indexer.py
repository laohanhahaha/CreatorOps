"""Batch indexer populating Milvus `creator_ops_video_content` with Qwen3-Embedding-0.6B."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from creator_ops.config import get_settings
from creator_ops.data_sources import KuaiRecRepository, open_kuairec_db
from creator_ops.rag.models.base import Embedder
from creator_ops.rag.models.qwen_embedder import Qwen3Embedder

from .retriever import build_video_document_text
from .vector_store import VideoContentRecord, VideoMilvusStore, VideoVectorStore


def index_kuairec_videos(
    repo: KuaiRecRepository,
    store: VideoVectorStore,
    embedder: Embedder,
    *,
    batch_size: int = 128,
    limit: int | None = None,
) -> dict[str, Any]:
    """Embed KuaiRec video text metadata (caption/cover/tags/taxonomy) into dedicated video index."""
    t0 = time.perf_counter()
    sql = """
        SELECT video_id, author_id, first_level_category_name, second_level_category_name,
               third_level_category_name, duration_bucket, upload_dt, manual_cover_text,
               caption, topic_tags_json, video_tag_name
        FROM kr_videos
        ORDER BY video_id ASC
    """
    params: list[Any] = []
    if limit is not None:
        sql += " LIMIT ?"
        params.append(int(limit))
    rows = [dict(r) for r in repo.conn.execute(sql, params).fetchall()]

    docs: list[tuple[dict[str, Any], str]] = []
    for r in rows:
        r["topic_tags"] = json.loads(r.pop("topic_tags_json") or "[]")
        text = build_video_document_text(r)
        if text.strip():
            docs.append((r, text))

    total_upserted = 0
    for start in range(0, len(docs), batch_size):
        chunk = docs[start : start + batch_size]
        texts = [t for _, t in chunk]
        vectors = embedder.embed_documents(texts)
        records = [
            VideoContentRecord(
                video_id=str(meta["video_id"]),
                author_id=int(meta["author_id"]),
                category=str(meta.get("first_level_category_name") or "未知"),
                duration_bucket=str(meta.get("duration_bucket") or "unknown"),
                upload_dt=str(meta.get("upload_dt") or ""),
                text=txt,
                embedding=vec,
            )
            for (meta, txt), vec in zip(chunk, vectors, strict=True)
        ]
        total_upserted += store.upsert(records)

    return {
        "status": "completed",
        "videos_scanned": len(rows),
        "videos_indexed": total_upserted,
        "collection_count": store.count(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    cfg = get_settings()
    root = Path(__file__).resolve().parents[4]
    conn = open_kuairec_db(root / "data" / "kuairec_analytics.sqlite")
    repo = KuaiRecRepository(conn)
    store = VideoMilvusStore(
        uri=cfg.milvus_uri,
        collection_name="creator_ops_video_content",
        dim=cfg.embedding_dim,
        token=cfg.milvus_token,
    )
    embedder = Qwen3Embedder(
        cfg.embedding_model,
        dim=cfg.embedding_dim,
        device=cfg.model_device,
        dtype=cfg.model_dtype,
        max_length=256,
        hf_endpoint=cfg.hf_endpoint or "https://hf-mirror.com",
    )
    try:
        res = index_kuairec_videos(repo, store, embedder, batch_size=128)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    finally:
        store.close()
        conn.close()


if __name__ == "__main__":
    main()
