"""Dedicated Milvus vector store for CreatorOps platform help & policy KB (M8)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Protocol
from urllib.parse import urlparse

import httpx

from .types import PlatformChunkFilter


@dataclass(frozen=True, slots=True)
class PlatformChunkRecord:
    """Child chunk entity stored in Milvus collection `creator_ops_platform_kb`."""

    child_id: str
    parent_id: str
    doc_id: str
    category: str
    source_type: str
    status: str
    client_platform: str
    min_version_code: int
    max_version_code: int
    user_role: str
    effective_from_int: int
    effective_to_int: int
    location_label: str
    authority_weight: float
    text: str
    embedding: Sequence[float]


@dataclass(frozen=True, slots=True)
class PlatformDenseHit:
    """Dense recall hit returned from PlatformMilvusStore."""

    child_id: str
    parent_id: str
    doc_id: str
    category: str
    source_type: str
    status: str
    client_platform: str
    min_version_code: int
    max_version_code: int
    user_role: str
    effective_from_int: int
    effective_to_int: int
    location_label: str
    authority_weight: float
    text: str
    score: float
    rank: int


class PlatformVectorStore(Protocol):
    """Protocol for platform KB dense stores supporting rich scalar pre-filtering."""

    def upsert(self, records: Sequence[PlatformChunkRecord]) -> int: ...

    def delete_by_doc_id(self, doc_id: str) -> None: ...

    def update_doc_status(self, doc_id: str, status: str) -> int: ...

    def search(
        self,
        query_vector: Sequence[float],
        *,
        top_k: int = 50,
        chunk_filter: PlatformChunkFilter | None = None,
        consistency_level: str | None = None,
    ) -> list[PlatformDenseHit]: ...


class PlatformMilvusStore:
    """Milvus Standalone store tailored for platform help & versioned policy pre-filtering."""

    OUTPUT_FIELDS: ClassVar[list[str]] = [
        "child_id",
        "parent_id",
        "doc_id",
        "category",
        "source_type",
        "status",
        "client_platform",
        "min_version_code",
        "max_version_code",
        "user_role",
        "effective_from_int",
        "effective_to_int",
        "location_label",
        "authority_weight",
        "text",
    ]

    def __init__(
        self,
        uri: str = "http://127.0.0.1:19530",
        *,
        collection_name: str = "creator_ops_platform_kb",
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
            cols = self._get_client().list_collections()
            return True, f"connected ({len(cols)} collections)"
        except Exception as exc:  # pragma: no cover
            return False, f"Milvus gRPC check failed: {exc}"

    def ensure_collection(self) -> None:
        from pymilvus import DataType

        client = self._get_client()
        if self._collection_ready:
            return
        if client.has_collection(self.collection_name):
            self._collection_ready = True
            return

        schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("child_id", DataType.VARCHAR, is_primary=True, max_length=160)
        schema.add_field("parent_id", DataType.VARCHAR, max_length=160)
        schema.add_field("doc_id", DataType.VARCHAR, max_length=128)
        schema.add_field("category", DataType.VARCHAR, max_length=32)
        schema.add_field("source_type", DataType.VARCHAR, max_length=32)
        schema.add_field("status", DataType.VARCHAR, max_length=16)
        schema.add_field("client_platform", DataType.VARCHAR, max_length=24)
        schema.add_field("min_version_code", DataType.INT64)
        schema.add_field("max_version_code", DataType.INT64)
        schema.add_field("user_role", DataType.VARCHAR, max_length=32)
        schema.add_field("effective_from_int", DataType.INT64)
        schema.add_field("effective_to_int", DataType.INT64)
        schema.add_field("location_label", DataType.VARCHAR, max_length=256)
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
        for v_field in ("category", "source_type", "status", "client_platform", "user_role"):
            index_params.add_index(field_name=v_field, index_type="INVERTED")
        for i_field in (
            "min_version_code",
            "max_version_code",
            "effective_from_int",
            "effective_to_int",
        ):
            index_params.add_index(field_name=i_field, index_type="STL_SORT")

        client.create_collection(
            collection_name=self.collection_name,
            schema=schema,
            index_params=index_params,
            consistency_level="Strong",
        )
        self._collection_ready = True

    def drop_collection(self) -> None:
        client = self._get_client()
        if client.has_collection(self.collection_name):
            client.drop_collection(self.collection_name)
        self._collection_ready = False

    def upsert(self, records: Sequence[PlatformChunkRecord]) -> int:
        if not records:
            return 0
        self.ensure_collection()
        client = self._get_client()
        payload = [
            {
                "child_id": r.child_id,
                "parent_id": r.parent_id,
                "doc_id": r.doc_id,
                "category": r.category,
                "source_type": r.source_type,
                "status": r.status,
                "client_platform": r.client_platform,
                "min_version_code": int(r.min_version_code),
                "max_version_code": int(r.max_version_code),
                "user_role": r.user_role,
                "effective_from_int": int(r.effective_from_int),
                "effective_to_int": int(r.effective_to_int),
                "location_label": r.location_label[:256],
                "authority_weight": float(r.authority_weight),
                "text": r.text.encode("utf-8")[:4000].decode("utf-8", errors="ignore"),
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
        chunk_filter: PlatformChunkFilter | None = None,
        consistency_level: str | None = None,
    ) -> list[PlatformDenseHit]:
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
        hits: list[PlatformDenseHit] = []
        for rank_idx, item in enumerate(raw_results[0], start=1):
            ent = item.get("entity", {})
            hits.append(
                PlatformDenseHit(
                    child_id=str(ent.get("child_id", item.get("id", ""))),
                    parent_id=str(ent.get("parent_id", "")),
                    doc_id=str(ent.get("doc_id", "")),
                    category=str(ent.get("category", "")),
                    source_type=str(ent.get("source_type", "")),
                    status=str(ent.get("status", "")),
                    client_platform=str(ent.get("client_platform", "all")),
                    min_version_code=int(ent.get("min_version_code", 0)),
                    max_version_code=int(ent.get("max_version_code", 999999999)),
                    user_role=str(ent.get("user_role", "all")),
                    effective_from_int=int(ent.get("effective_from_int", 20250101)),
                    effective_to_int=int(ent.get("effective_to_int", 99991231)),
                    location_label=str(ent.get("location_label", "")),
                    authority_weight=float(ent.get("authority_weight", 1.0)),
                    text=str(ent.get("text", "")),
                    score=float(item.get("distance", 0.0)),
                    rank=rank_idx,
                )
            )
        return hits
