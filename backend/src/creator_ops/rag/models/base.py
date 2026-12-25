"""Protocols and data structures for embedding and reranking providers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class RerankItem:
    """Candidate passage submitted to a cross-encoder reranker."""

    item_id: str
    text: str


@dataclass(frozen=True, slots=True)
class RerankResult:
    """Reranked passage score referencing the original candidate."""

    item_id: str
    index: int
    score: float


class Embedder(Protocol):
    """Dense vector embedding provider."""

    @property
    def dim(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_queries(
        self,
        queries: Sequence[str],
        *,
        instruction: str | None = None,
    ) -> list[list[float]]: ...


class Reranker(Protocol):
    """Cross-encoder relevance reranker."""

    def rerank(
        self,
        query: str,
        items: Sequence[RerankItem],
        *,
        top_k: int | None = None,
        instruction: str | None = None,
    ) -> list[RerankResult]: ...
