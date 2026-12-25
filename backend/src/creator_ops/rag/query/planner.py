"""Pluggable query planning and expansion strategies."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from creator_ops.rag.storage.milvus_store import ChunkFilter


@dataclass(frozen=True, slots=True)
class QueryPlan:
    """Structured query plan executed by RAGPipeline."""

    original_query: str
    queries: tuple[str, ...]
    chunk_filter: ChunkFilter


class QueryPlanner(Protocol):
    """Transforms a raw user question and optional explicit queries into a QueryPlan."""

    def plan(
        self,
        query: str,
        *,
        extra_queries: Sequence[str] = (),
        chunk_filter: ChunkFilter | None = None,
    ) -> QueryPlan: ...


class IdentityQueryPlanner:
    """Zero-latency query planner used when LangGraph Agent already crafts structured queries."""

    def plan(
        self,
        query: str,
        *,
        extra_queries: Sequence[str] = (),
        chunk_filter: ChunkFilter | None = None,
    ) -> QueryPlan:
        cleaned = [q.strip() for q in (query, *extra_queries) if q and q.strip()]
        deduped = tuple(dict.fromkeys(cleaned))
        return QueryPlan(
            original_query=query.strip(),
            queries=deduped,
            chunk_filter=chunk_filter if chunk_filter is not None else ChunkFilter(status="current"),
        )


_DEFAULT_DOMAIN_EXPANSIONS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("爆显存", "显存不够", "显存溢出", "OOM"), "CUDA_ERROR_OUT_OF_MEMORY 显存优化 量化"),
    (("工程文件", "源文件", "素材包", "配套文件"), "配套资料 下载入口 置顶更正"),
    (("网盘挂了", "链接失效", "打不开"), "配套资料 链接 更新 置顶更正"),
    (("码率", "导出参数"), "导出 码率 Mbps 渲染设置"),
)


class SynonymExpansionQueryPlanner:
    """Deterministic domain-synonym expansion planner useful for non-agentic ablations."""

    def __init__(
        self,
        rules: Sequence[tuple[tuple[str, ...], str]] = _DEFAULT_DOMAIN_EXPANSIONS,
    ) -> None:
        self.rules = tuple(rules)

    def plan(
        self,
        query: str,
        *,
        extra_queries: Sequence[str] = (),
        chunk_filter: ChunkFilter | None = None,
    ) -> QueryPlan:
        base = IdentityQueryPlanner().plan(
            query, extra_queries=extra_queries, chunk_filter=chunk_filter
        )
        expanded = list(base.queries)
        lowered = base.original_query.casefold()
        for triggers, addition in self.rules:
            if any(t.casefold() in lowered for t in triggers):
                expanded.append(f"{base.original_query} {addition}")
        return QueryPlan(
            original_query=base.original_query,
            queries=tuple(dict.fromkeys(expanded)),
            chunk_filter=base.chunk_filter,
        )
