"""Regression tests for scoped evidence and measured rerank budgets."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path

from creator_ops.db import init_db
from creator_ops.platform_kb import PlatformChunkFilter, PlatformRAGPipeline, seed_platform_kb
from creator_ops.platform_kb.evidence import evidence_gaps
from creator_ops.rag.models.base import RerankItem, RerankResult
from creator_ops.serving.semantic_cache import VersionedSemanticCache
from evals.m13_retrieval_cases import build
from evals.m13_runtime import OUT
from evals.probe_creatorops import cases
from evals.run_m13_agent import matches
from tests.test_platform_kb_m8 import _FakeEmbedder, _InMemoryPlatformVectorStore


class _Spy:
    def __init__(self, mode: str) -> None:
        self.batches: list[tuple[str, list[str]]] = []
        self.mode = mode

    def rerank(
        self,
        query: str,
        items: Sequence[RerankItem],
        *,
        top_k: int | None = None,
        instruction: str | None = None,
    ) -> list[RerankResult]:
        self.batches.append((query, [it.item_id for it in items]))
        score = (
            0.95
            if self.mode == "strong"
            or (self.mode == "widen" and len(self.batches) > 1)
            or query.endswith("相关原文")
            else 0.01
        )
        return [RerankResult(it.item_id, i, score) for i, it in enumerate(items[:top_k])]


def test_budget_and_focused_lookup(tmp_path: Path) -> None:
    with closing(init_db(tmp_path / "kb.db")) as conn:
        store = _InMemoryPlatformVectorStore()
        emb = _FakeEmbedder()
        seed_platform_kb(conn, vector_store=store, embedder=emb, reset=True)
        filt = PlatformChunkFilter(
            user_role="creator",
            client_platform="web",
            client_version="4.12.0",
            effective_on="2026-12-18",
        )
        for mode in ("strong", "widen", "focus"):
            spy = _Spy(mode)
            pipeline = PlatformRAGPipeline(
                conn,
                vector_store=store,
                embedder=emb,
                reranker=spy,
                semantic_cache=VersionedSemanticCache(),
            )
            r = pipeline.retrieve("移除粉丝", chunk_filter=filt)
            assert r.has_sufficient_evidence
            assert len(spy.batches[0][1]) == 8
            assert len(spy.batches) == {"strong": 1, "widen": 2, "focus": 3}[mode]
            assert r.trace.reranked_candidates == sum(len(b[1]) for b in spy.batches) <= 38
            if mode != "strong":
                assert not set(spy.batches[0][1]) & set(spy.batches[1][1])
            assert r.evidence["retry_helped"] == (mode == "focus")
            assert all(c.user_role in {"all", "creator"} for c in r.citations)
            assert pipeline.retrieve("移除粉丝", chunk_filter=filt).cache_metadata["hit"]
            assert not pipeline.retrieve(
                "移除粉丝", chunk_filter=filt, creator_id="other"
            ).cache_metadata["hit"]
        lexical = PlatformRAGPipeline(conn)
        r = lexical.retrieve("评论置顶", chunk_filter=filt)
        assert r.citations
        assert not evidence_gaps("可以置顶几条评论？", r.citations)
        assert evidence_gaps("屏蔽词可以加几个？", r.citations)
        assert evidence_gaps("每千次播放结算多少钱？", r.citations)
        assert evidence_gaps("可以置顶几条评论？字幕最大多少MB？", r.citations)


def test_frozen_evaluation_sets() -> None:
    items = json.loads((OUT / "retrieval_cases.json").read_text(encoding="utf8"))
    assert json.loads(json.dumps(build())) == items
    assert Counter(q["group"] for q in items) == dict(
        single=180, compound=60, unknown=48, boundary=12
    )
    assert {q["query"] for q in items}.isdisjoint(q["query"] for q in cases())
    agents = json.loads((OUT / "agent_cases.json").read_text(encoding="utf8"))
    assert len({q["case_id"] for q in agents}) == len({q["question"] for q in agents}) == 100
    assert len({q["expected_skill"] for q in agents}) == 6
    assert all(q["patterns"] for q in agents)
    assert matches(r"(?<!\d)1416(?!\d)", "净减 1,416 人")
    assert not matches(r"(?<!\d)1416(?!\d)", "净减 14161 人")
