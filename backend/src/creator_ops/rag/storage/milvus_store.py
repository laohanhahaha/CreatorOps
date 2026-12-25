"""Milvus Standalone dense vector store with strict structured metadata pre-filtering."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, Protocol
from urllib.parse import urlparse

import httpx


class VectorStore(Protocol):
    """Protocol for dense vector stores supporting metadata pre-filtering and status updates."""

    def upsert(self, records: Sequence[MilvusChunkRecord]) -> int: ...

    def delete_by_doc_id(self, doc_id: str) -> None: ...

    def update_doc_status(self, doc_id: str, status: str) -> int: ...

    def search(
        self,
        query_vector: Sequence[float],
        *,
        top_k: int = 50,
        chunk_filter: ChunkFilter | None = None,
        consistency_level: str | None = None,
    ) -> list[DenseHit]: ...


@dataclass(frozen=True, slots=True)
class ChunkFilter:
    """Structured metadata pre-filter applied before vector recall."""

    video_id: str | None = None
    status: str | None = "current"
    source_types: tuple[str, ...] = ()
    software_version: str | None = None

    def to_milvus_expr(self) -> str:
        clauses: list[str] = []
        if self.status:
            clauses.append(f"status == {json.dumps(self.status)}")
        if self.video_id:
            clauses.append(f"video_id == {json.dumps(self.video_id)}")
        if self.source_types:
            quoted = ", ".join(json.dumps(s) for s in self.source_types)
            clauses.append(f"source_type in [{quoted}]")
        if self.software_version:
            clauses.append(f"software_version == {json.dumps(self.software_version)}")
        return " and ".join(clauses)


@dataclass(frozen=True, slots=True)
class MilvusChunkRecord:
    """Child chunk entity stored in Milvus."""

    child_id: str
    parent_id: str
    doc_id: str
    video_id: str
    source_type: str
    status: str
    software_version: str
    location_label: str
    time_start_sec: float
    time_end_sec: float
    authority_weight: float
    text: str
    embedding: Sequence[float]


@dataclass(frozen=True, slots=True)
class DenseHit:
    """Dense vector recall candidate returned by Milvus."""

    child_id: str
    parent_id: str
    doc_id: str
    video_id: str
    source_type: str
    status: str
    location_label: str
    time_start_sec: float
    time_end_sec: float
    authority_weight: float
    text: str
    score: float
    rank: int
    extra: dict[str, Any] = field(default_factory=dict)


class MilvusChunkStore:
    """Wrapper over MilvusClient tailored for child-chunk storage and metadata pre-filtering."""

    OUTPUT_FIELDS: ClassVar[list[str]] = [
        "child_id",
        "parent_id",
        "doc_id",
        "video_id",
        "source_type",
        "status",
        "software_version",
        "location_label",
        "time_start_sec",
        "time_end_sec",
        "authority_weight",
        "text",
    ]

    def __init__(
        self,
        uri: str = "http://127.0.0.1:19530",
        *,
        collection_name: str = "creator_ops_chunks",
        dim: int = 1024,
        token: str = "",
        index_type: str = "FLAT",
        default_consistency_level: str = "Bounded",
    ) -> None:
        self.uri = uri
        self.collection_name = collection_name
        self.dim = dim
        self.token = token
        self.index_type = index_type
        self.default_consistency_level = default_consistency_level
        self._client: Any = None
        self._collection_ready = False

    def _get_client(self) -> Any:
        if self._client is None:
            from pymilvus import MilvusClient

            self._client = MilvusClient(uri=self.uri, token=self.token, timeout=5.0)
        return self._client

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def ping(self, *, timeout: float = 1.5) -> tuple[bool, str]:
        """Fast health probe against Milvus HTTP healthz and gRPC client."""
        parsed = urlparse(self.uri)
        host = parsed.hostname or "127.0.0.1"
        health_url = f"http://{host}:9091/healthz"
        try:
            resp = httpx.get(health_url, timeout=timeout)
            if resp.status_code != 200:
                return False, f"Milvus healthz returned HTTP {resp.status_code}"
        except httpx.HTTPError as exc:
            return False, f"Milvus unreachable at {health_url}: {exc}"

        try:
            client = self._get_client()
            collections = client.list_collections()
            return True, f"connected ({len(collections)} collections)"
        except Exception as exc:  # pragma: no cover - runtime connection failures
            return False, f"Milvus gRPC check failed: {exc}"

    def ensure_collection(self) -> None:
        """Create collection and vector/scalar indexes idempotently."""
        from pymilvus import DataType

        client = self._get_client()
        if self._collection_ready:
            return
        if client.has_collection(self.collection_name):
            self._collection_ready = True
            return

        schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("child_id", DataType.VARCHAR, is_primary=True, max_length=128)
        schema.add_field("parent_id", DataType.VARCHAR, max_length=128)
        schema.add_field("doc_id", DataType.VARCHAR, max_length=128)
        schema.add_field("video_id", DataType.VARCHAR, max_length=64)
        schema.add_field("source_type", DataType.VARCHAR, max_length=32)
        schema.add_field("status", DataType.VARCHAR, max_length=16)
        schema.add_field("software_version", DataType.VARCHAR, max_length=64)
        schema.add_field("location_label", DataType.VARCHAR, max_length=128)
        schema.add_field("time_start_sec", DataType.FLOAT)
        schema.add_field("time_end_sec", DataType.FLOAT)
        schema.add_field("authority_weight", DataType.FLOAT)
        schema.add_field("text", DataType.VARCHAR, max_length=4096)
        schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=self.dim)

        index_params = client.prepare_index_params()
        index_params.add_index(
            field_name="embedding",
            index_type=self.index_type,
            metric_type="COSINE",
            params={"nlist": 64} if self.index_type == "IVF_FLAT" else {},
        )
        index_params.add_index(field_name="video_id", index_type="INVERTED")
        index_params.add_index(field_name="status", index_type="INVERTED")
        index_params.add_index(field_name="source_type", index_type="INVERTED")

        client.create_collection(
            collection_name=self.collection_name,
            schema=schema,
            index_params=index_params,
            consistency_level="Strong",
        )
        self._collection_ready = True

    def upsert(self, records: Sequence[MilvusChunkRecord]) -> int:
        if not records:
            return 0
        self.ensure_collection()
        client = self._get_client()
        payload = [
            {
                "child_id": r.child_id,
                "parent_id": r.parent_id,
                "doc_id": r.doc_id,
                "video_id": r.video_id,
                "source_type": r.source_type,
                "status": r.status,
                "software_version": r.software_version,
                "location_label": r.location_label,
                "time_start_sec": float(r.time_start_sec),
                "time_end_sec": float(r.time_end_sec),
                "authority_weight": float(r.authority_weight),
                "text": r.text[:4096],
                "embedding": list(r.embedding),
            }
            for r in records
        ]
        client.upsert(collection_name=self.collection_name, data=payload)
        return len(payload)

    def delete_by_doc_id(self, doc_id: str) -> None:
        client = self._get_client()
        if not client.has_collection(self.collection_name):
            return
        client.delete(
            collection_name=self.collection_name,
            filter=f"doc_id == {json.dumps(doc_id)}",
        )

    def update_doc_status(self, doc_id: str, status: str) -> int:
        """Update `status` (e.g. `superseded`) on all chunks of a document without re-embedding."""
        client = self._get_client()
        if not client.has_collection(self.collection_name):
            return 0
        rows = client.query(
            collection_name=self.collection_name,
            filter=f"doc_id == {json.dumps(doc_id)}",
            output_fields=[*self.OUTPUT_FIELDS, "embedding"],
        )
        if not rows:
            return 0
        updated = [{**row, "status": status} for row in rows]
        client.upsert(collection_name=self.collection_name, data=updated)
        return len(updated)

    def search(
        self,
        query_vector: Sequence[float],
        *,
        top_k: int = 50,
        chunk_filter: ChunkFilter | None = None,
        consistency_level: str | None = None,
    ) -> list[DenseHit]:
        client = self._get_client()
        if not self._collection_ready:
            if not client.has_collection(self.collection_name):
                return []
            self._collection_ready = True

        expr = chunk_filter.to_milvus_expr() if chunk_filter is not None else ""
        level = consistency_level or self.default_consistency_level
        raw_results = client.search(
            collection_name=self.collection_name,
            data=[list(query_vector)],
            anns_field="embedding",
            limit=top_k,
            filter=expr or None,
            output_fields=self.OUTPUT_FIELDS,
            search_params={"metric_type": "COSINE", "params": {"nprobe": 16}},
            consistency_level=level,
        )
        if not raw_results:
            return []

        hits: list[DenseHit] = []
        for rank_idx, item in enumerate(raw_results[0], start=1):
            ent = item.get("entity", {})
            hits.append(
                DenseHit(
                    child_id=str(ent.get("child_id", item.get("id", ""))),
                    parent_id=str(ent.get("parent_id", "")),
                    doc_id=str(ent.get("doc_id", "")),
                    video_id=str(ent.get("video_id", "")),
                    source_type=str(ent.get("source_type", "")),
                    status=str(ent.get("status", "")),
                    location_label=str(ent.get("location_label", "")),
                    time_start_sec=float(ent.get("time_start_sec", 0.0)),
                    time_end_sec=float(ent.get("time_end_sec", 0.0)),
                    authority_weight=float(ent.get("authority_weight", 1.0)),
                    text=str(ent.get("text", "")),
                    score=float(item.get("distance", 0.0)),
                    rank=rank_idx,
                    extra={"software_version": str(ent.get("software_version", ""))},
                )
            )
        return hits
