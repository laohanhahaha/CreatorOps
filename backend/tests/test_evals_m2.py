"""Unit tests for M2 dataset integrity, metrics math, and offline ablation execution."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from creator_ops.rag.ingestion.chunker import chunk_document
from creator_ops.rag.types import Citation, RetrievalResult, RetrievalTrace
from evals.datasets import DOCUMENTS, EVAL_QUERIES, VIDEOS
from evals.datasets.passage_groups import PASSAGE_GROUPS
from evals.metrics import evaluate_query, summarize_experiment
from evals.run_ablation import replay, run_ablation


def test_creator_ai_v1_dataset_integrity() -> None:
    video_ids = {v.video_id for v in VIDEOS}
    doc_ids = {d.doc_id for d in DOCUMENTS}
    assert len(video_ids) == 6
    assert len(doc_ids) == 21
    assert sum(q.answerable for q in EVAL_QUERIES) == 76
    assert len(doc_ids) == len(DOCUMENTS)
    assert len(EVAL_QUERIES) == 90

    seen_qids: set[str] = set()
    categories: set[str] = set()
    for q in EVAL_QUERIES:
        assert q.query_id not in seen_qids
        seen_qids.add(q.query_id)
        categories.add(q.category)
        if q.video_id is not None:
            assert q.video_id in video_ids
        for did in q.expected_doc_ids:
            assert did in doc_ids
        for did in q.forbidden_doc_ids:
            assert did in doc_ids
        if q.answerable:
            assert q.expected_doc_ids
        else:
            assert not q.expected_doc_ids

    assert len(categories) == 7


def test_passage_labels_match_frozen_corpus() -> None:
    parents = {p.parent_id: p for d in DOCUMENTS for p in chunk_document(d)[0]}
    assert set(PASSAGE_GROUPS) == {q.query_id for q in EVAL_QUERIES if q.answerable}
    for q in EVAL_QUERIES:
        if not q.answerable:
            continue
        groups = PASSAGE_GROUPS[q.query_id]
        assert groups and all(groups)
        ids = [pid for group in groups for pid in group]
        assert len(ids) == len(set(ids))
        assert {parents[pid].doc_id for pid in ids} == set(q.expected_doc_ids)
        assert set(q.expected_doc_ids).isdisjoint(q.forbidden_doc_ids)
        text = " ".join(parents[pid].content for pid in ids).casefold()
        assert all(w.casefold() in text for w in q.expected_keywords), q.query_id


def _result(*parent_ids: str) -> RetrievalResult:
    citations = tuple(
        Citation(
            citation_id=str(i),
            child_id=str(i),
            parent_id=pid,
            doc_id=pid.split("::")[0],
            video_id="ep05",
            video_title="",
            source_type="subtitle",
            location_label="",
            time_start_sec=None,
            time_end_sec=None,
            quote="AgentProfile",
            parent_content="",
            authority_weight=1,
            dense_rank=None,
            bm25_rank=None,
            rrf_score=0,
            rerank_score=None,
            final_score=0,
        )
        for i, pid in enumerate(parent_ids)
    )
    trace = RetrievalTrace(
        original_query="",
        executed_queries=(),
        filter_expr="",
        dense_enabled=False,
        sparse_enabled=True,
        rerank_enabled=False,
        governance_enabled=False,
        dense_candidates=0,
        sparse_candidates=0,
        fused_candidates=0,
        reranked_candidates=0,
        returned_citations=len(citations),
        dropped_low_confidence=0,
        superseded_filtered=0,
    )
    return RetrievalResult("", citations, "", bool(citations), 0, trace)


def test_partial_evidence_and_duplicate_passages() -> None:
    q = next(q for q in EVAL_QUERIES if q.query_id == "q075")
    intro, profile, model = (f"ep05_sub::p000{i}" for i in (0, 1, 5))
    row = evaluate_query(q, _result(intro, profile, profile))
    assert row.hit_at_5 and not row.complete_at_5
    assert row.evidence_ranks == (2, None)
    assert row.ndcg_at_5 == pytest.approx(1 / (1 + math.log2(3)))
    summary = summarize_experiment("test", "", [row], {q.query_id: q})
    assert summary.recall_at_5 == 0.5 and summary.hit_at_5 == 1
    assert summary.sufficient_and_complete == 0
    assert summary.failures[0]["missing_groups"] == [[model]]
    full = evaluate_query(q, _result(profile, model))
    assert full.complete_at_5 and full.ndcg_at_5 == 1


def test_equivalent_sources_cannot_inflate_ndcg() -> None:
    q = next(q for q in EVAL_QUERIES if q.query_id == "q058")
    row = evaluate_query(q, _result("ep05_sub::p0000", "ep05_sub::p0002", "ep05_note_cache::p0000"))
    assert row.complete_at_5 and row.ndcg_at_5 == pytest.approx(1 / math.log2(3))


def test_offline_ablation_runner_smoke(tmp_path: Path) -> None:
    summaries, md_path, json_path = run_ablation(mode="offline", output_dir=tmp_path)
    assert len(summaries) == 6
    assert md_path.is_file()
    assert json_path.is_file()
    trace = tmp_path / "ablation_trace_offline.jsonl"
    assert len(trace.read_text(encoding="utf-8").splitlines()) == 541
    rescored, md2, json2 = replay(trace, tmp_path / "replay")
    assert rescored == summaries
    assert md2.read_bytes() == md_path.read_bytes()
    assert json2.read_bytes() == json_path.read_bytes()

    by_name = {s.name: s for s in summaries}
    # Pre-filtering must eliminate cross-episode leakage and stale hits compared to E0 naive baseline
    assert by_name["E0_bm25_naive"].cross_episode_leakage_rate > 0.0
    assert by_name["E0_bm25_naive"].stale_hit_rate > 0.0
    assert by_name["E1_bm25_filtered"].cross_episode_leakage_rate == 0.0
    assert by_name["E1_bm25_filtered"].stale_hit_rate == 0.0
