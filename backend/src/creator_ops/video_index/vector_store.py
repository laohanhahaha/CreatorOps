"""Dedicated Milvus vector store for KuaiRec video content semantic indexing (isolated from Platform KB)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Protocol

import numpy as np


@dataclass(frozen=True, slots=True)
class VideoContentRecord:
    video_id: str
    author_id: int
    category: str
    duration_bucket: str
    upload_dt: str
    text: str
    embedding: Sequence[float]


@dataclass(frozen=True, slots=True)
class VideoDenseHit:
    video_id: str
    author_id: int
    category: str
    duration_bucket: str
    upload_dt: str
    text: str
    score: float
    rank: int


class VideoVectorStore(Protocol):
    def upsert(self, records: Sequence[VideoContentRecord]) -> int: ...

    def search(
        self,
        query_vector: Sequence[float],
        *,
        top_k: int = 40,
        category: str | None = None,
        duration_bucket: str | None = None,
        exclude_video_id: str | None = None,
    ) -> list[VideoDenseHit]: ...

    def count(self) -> int: ...


class InMemoryVideoVectorStore:
    """Fast in-memory cosine store for offline unit/integration testing without Milvus."""

    def __init__(self) -> None:
        self._records: dict[str, VideoContentRecord] = {}

    def upsert(self, records: Sequence[VideoContentRecord]) -> int:
        for r in records:
            self._records[r.video_id] = r
        return len(records)

    def count(self) -> int:
        return len(self._records)

    def search(
        self,
        query_vector: Sequence[float],
        *,
        top_k: int = 40,
        category: str | None = None,
        duration_bucket: str | None = None,
        exclude_video_id: str | None = None,
    ) -> list[VideoDenseHit]:
        q = np.asarray(query_vector, dtype=np.float32)
        qn = float(np.linalg.norm(q))
        if qn == 0.0:
            return []
        q = q / qn
        scored: list[tuple[float, VideoContentRecord]] = []
        for r in self._records.values():
            if exclude_video_id and r.video_id == exclude_video_id:
                continue
            if category and r.category != category:
                continue
            if duration_bucket and r.duration_bucket != duration_bucket:
                continue
            v = np.asarray(r.embedding, dtype=np.float32)
            vn = float(np.linalg.norm(v))
            sim = float(np.dot(q, v / vn)) if vn > 0 else 0.0
            scored.append((sim, r))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            VideoDenseHit(
                video_id=r.video_id,
                author_id=r.author_id,
                category=r.category,
                duration_bucket=r.duration_bucket,
                upload_dt=r.upload_dt,
                text=r.text,
                score=round(sim, 6),
                rank=idx,
            )
            for idx, (sim, r) in enumerate(scored[:top_k], start=1)
        ]


class VideoMilvusStore:
    """Dedicated Milvus collection `creator_ops_video_content` strictly isolated from Platform KB."""

    OUTPUT_FIELDS: ClassVar[list[str]] = [
        "video_id",
        "author_id",
        "category",
        "duration_bucket",
        "upload_dt",
        "text",
    ]

    def __init__(
        self,
        uri: str = "http://127.0.0.1:19530",
        *,
        collection_name: str = "creator_ops_video_content",
        dim: int = 1024,
        token: str = "",
        index_type: str = "IVF_FLAT",
    ) -> None:
        self.uri = uri
        self.collection_name = collection_name
        self.dim = dim
        self.token = token
        self.index_type = index_type
        self._client: Any = None
        self._ready = False

    def _get_client(self) -> Any:
        if self._client is None:
            from pymilvus import MilvusClient

            self._client = MilvusClient(uri=self.uri, token=self.token, timeout=10.0)
        return self._client

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def ensure_collection(self) -> None:
        from pymilvus import DataType

        client = self._get_client()
        if self._ready:
            return
        if client.has_collection(self.collection_name):
            self._ready = True
            return

        schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("video_id", DataType.VARCHAR, is_primary=True, max_length=32)
        schema.add_field("author_id", DataType.INT64)
        schema.add_field("category", DataType.VARCHAR, max_length=64)
        schema.add_field("duration_bucket", DataType.VARCHAR, max_length=24)
        schema.add_field("upload_dt", DataType.VARCHAR, max_length=16)
        schema.add_field("text", DataType.VARCHAR, max_length=2048)
        schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=self.dim)

        index_params = client.prepare_index_params()
        index_params.add_index(
            field_name="embedding",
            index_type=self.index_type,
            metric_type="COSINE",
            params={"nlist": 128} if self.index_type == "IVF_FLAT" else {},
        )
        for v_field in ("category", "duration_bucket"):
            index_params.add_index(field_name=v_field, index_type="INVERTED")

        client.create_collection(
            collection_name=self.collection_name,
            schema=schema,
            index_params=index_params,
            consistency_level="Bounded",
        )
        self._ready = True

    def count(self) -> int:
        try:
            client = self._get_client()
            if not client.has_collection(self.collection_name):
                return 0
            stats = client.get_collection_stats(self.collection_name)
            return int(stats.get("row_count") or 0)
        except Exception:
            return 0

    def upsert(self, records: Sequence[VideoContentRecord]) -> int:
        if not records:
            return 0
        self.ensure_collection()
        client = self._get_client()
        payload = [
            {
                "video_id": str(r.video_id),
                "author_id": int(r.author_id),
                "category": str(r.category)[:64],
                "duration_bucket": str(r.duration_bucket)[:24],
                "upload_dt": str(r.upload_dt or "")[:16],
                "text": r.text.encode("utf-8")[:2000].decode("utf-8", errors="ignore"),
                "embedding": list(r.embedding),
            }
            for r in records
        ]
        client.upsert(collection_name=self.collection_name, data=payload)
        return len(payload)

    def search(
        self,
        query_vector: Sequence[float],
        *,
        top_k: int = 40,
        category: str | None = None,
        duration_bucket: str | None = None,
        exclude_video_id: str | None = None,
    ) -> list[VideoDenseHit]:
        client = self._get_client()
        if not self._ready:
            if not client.has_collection(self.collection_name):
                return []
            self._ready = True

        exprs: list[str] = []
        if category:
            exprs.append(f"category == {json.dumps(category, ensure_ascii=False)}")
        if duration_bucket:
            exprs.append(f"duration_bucket == {json.dumps(duration_bucket, ensure_ascii=False)}")
        if exclude_video_id:
            exprs.append(f"video_id != {json.dumps(str(exclude_video_id))}")
        filter_expr = " and ".join(exprs) if exprs else None

        res = client.search(
            collection_name=self.collection_name,
            data=[list(query_vector)],
            anns_field="embedding",
            limit=top_k,
            filter=filter_expr,
            output_fields=self.OUTPUT_FIELDS,
            search_params={"metric_type": "COSINE", "params": {"nprobe": 16}},
        )
        if not res:
            return []
        hits: list[VideoDenseHit] = []
        for idx, item in enumerate(res[0], start=1):
            ent = item.get("entity", {})
            hits.append(
                VideoDenseHit(
                    video_id=str(ent.get("video_id", item.get("id", ""))),
                    author_id=int(ent.get("author_id", 0)),
                    category=str(ent.get("category", "未知")),
                    duration_bucket=str(ent.get("duration_bucket", "unknown")),
                    upload_dt=str(ent.get("upload_dt", "")),
                    text=str(ent.get("text", "")),
                    score=round(float(item.get("distance", 0.0)), 6),
                    rank=idx,
                )
            )
        return hits
