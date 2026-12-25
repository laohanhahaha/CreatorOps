"""Passage-level RAG retrieval, governance, and abstention evaluation metrics."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from creator_ops.rag.types import Citation, RetrievalResult
from evals.datasets.creator_ai_v1_queries import EvalQuery
from evals.datasets.passage_groups import PASSAGE_GROUPS


@dataclass(frozen=True, slots=True)
class QueryEvalOutcome:
    """Detailed per-query evaluation record."""

    query_id: str
    category: str
    video_id: str | None
    query: str
    answerable: bool
    evidence_ranks: tuple[int | None, ...]
    complete_at_5: bool
    expanded: bool
    hit_at_1: bool
    hit_at_3: bool
    hit_at_5: bool
    first_relevant_rank: int | None
    ndcg_at_5: float
    keyword_coverage_at_5: float
    cross_episode_leak: bool
    stale_hit: bool
    has_sufficient_evidence: bool
    top_doc_id: str | None
    top_location: str | None
    top_rerank_score: float | None
    latency_ms: float
    timings_ms: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ExperimentSummary:
    """Aggregated evaluation summary for a single ablation configuration."""

    name: str
    description: str
    total_queries: int
    answerable_queries: int
    unanswerable_queries: int
    hit_at_1: float
    hit_at_3: float
    hit_at_5: float
    complete_at_5: float
    sufficient_and_complete: int
    unanswered_blocked: int
    answerable_accepted: int
    expanded_ids: list[str]
    gate_sweep: dict[str, dict[str, int]]
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    mrr_at_5: float
    ndcg_at_5: float
    keyword_coverage_at_5: float
    cross_episode_leakage_rate: float
    stale_hit_rate: float
    answerable_sufficient_rate: float
    abstention_accuracy: float
    mean_latency_ms: float
    p95_latency_ms: float
    stage_mean_ms: dict[str, float]
    by_category: dict[str, dict[str, float]]
    failures: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evidence_ranks(citations: Sequence[Citation], query: EvalQuery) -> tuple[int | None, ...]:
    """First hit per independent evidence group, with no credit for duplicate sources."""
    if not query.answerable:
        return ()
    return tuple(
        next((i for i, c in enumerate(citations, 1) if c.parent_id in group), None)
        for group in PASSAGE_GROUPS[query.query_id]
    )


def evaluate_query(query: EvalQuery, result: RetrievalResult, *, k: int = 5) -> QueryEvalOutcome:
    """Score returned parent passages at a fixed depth, independently of gate decisions."""
    if k != 5:
        raise ValueError("This benchmark uses fixed cutoffs of 1, 3 and 5")
    top_citations = result.citations[:k]
    ranks = evidence_ranks(top_citations, query)
    rel_ranks = sorted(r for r in ranks if r is not None)
    first_rank = rel_ranks[0] if rel_ranks else None
    hit_1 = first_rank == 1
    hit_3 = first_rank is not None and first_rank <= 3
    hit_5 = first_rank is not None and first_rank <= 5

    # Discount only the first occurrence of each distinct required fact group.
    if query.answerable:
        dcg = sum(1.0 / math.log2(r + 1) for r in rel_ranks)
        ideal_count = min(len(ranks), k)
        idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_count + 1))
        ndcg = dcg / idcg
    else:
        ndcg = 0.0

    # Keyword coverage across Top-k parent contexts
    if query.answerable and query.expected_keywords:
        joined = "\n".join(
            f"{c.location_label}\n{c.quote}\n{c.parent_content}"
            for c in top_citations
            if any(c.parent_id in group for group in PASSAGE_GROUPS[query.query_id])
        ).casefold()
        matched_kw = sum(1 for kw in query.expected_keywords if kw.casefold() in joined)
        kw_cov = matched_kw / len(query.expected_keywords)
    else:
        kw_cov = 1.0 if (query.answerable and hit_5) else 0.0

    cross_leak = query.video_id is not None and any(
        c.video_id != query.video_id for c in top_citations
    )
    stale_hit = bool(query.forbidden_doc_ids) and any(
        c.doc_id in query.forbidden_doc_ids for c in top_citations
    )

    top_cit = top_citations[0] if top_citations else None
    return QueryEvalOutcome(
        query_id=query.query_id,
        category=query.category,
        video_id=query.video_id,
        query=query.query,
        answerable=query.answerable,
        evidence_ranks=ranks,
        complete_at_5=bool(ranks) and None not in ranks,
        expanded=len(result.trace.executed_queries) > 1,
        hit_at_1=hit_1,
        hit_at_3=hit_3,
        hit_at_5=hit_5,
        first_relevant_rank=first_rank,
        ndcg_at_5=ndcg,
        keyword_coverage_at_5=kw_cov,
        cross_episode_leak=cross_leak,
        stale_hit=stale_hit,
        has_sufficient_evidence=result.has_sufficient_evidence,
        top_doc_id=top_cit.doc_id if top_cit else None,
        top_location=top_cit.location_label if top_cit else None,
        top_rerank_score=top_cit.rerank_score if top_cit else None,
        latency_ms=float(result.trace.timings_ms.get("total", 0.0)),
        timings_ms=dict(result.trace.timings_ms),
    )


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(len(ordered) * pct / 100.0) - 1))
    return ordered[idx]


def summarize_experiment(
    name: str,
    description: str,
    outcomes: Sequence[QueryEvalOutcome],
    queries_by_id: dict[str, EvalQuery],
) -> ExperimentSummary:
    """Aggregate per-query outcomes into overall, per-category, and failure diagnostics."""
    ans = [o for o in outcomes if o.answerable]
    unans = [o for o in outcomes if not o.answerable]
    scoped_ans = [o for o in ans if o.video_id is not None]
    superseded_qs = [o for o in ans if queries_by_id[o.query_id].forbidden_doc_ids]

    def avg(xs: Sequence[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    def recall(cutoff: int) -> float:
        return avg(
            [
                sum(r is not None and r <= cutoff for r in o.evidence_ranks) / len(o.evidence_ranks)
                for o in ans
            ]
        )

    mrr_5 = avg([1.0 / o.first_relevant_rank if o.first_relevant_rank else 0.0 for o in ans])
    ndcg_5 = avg([o.ndcg_at_5 for o in ans])
    kw_cov = avg([o.keyword_coverage_at_5 for o in ans])
    leak_rate = avg([1.0 if o.cross_episode_leak else 0.0 for o in scoped_ans])
    stale_rate = avg([1.0 if o.stale_hit else 0.0 for o in superseded_qs])
    ans_suff = avg([1.0 if o.has_sufficient_evidence else 0.0 for o in ans])
    abstain_acc = avg([1.0 if not o.has_sufficient_evidence else 0.0 for o in unans])

    latencies = [o.latency_ms for o in outcomes]
    stage_totals: dict[str, list[float]] = defaultdict(list)
    for o in outcomes:
        for stage, ms in o.timings_ms.items():
            stage_totals[stage].append(ms)
    stage_mean_ms = {stage: round(avg(vals), 2) for stage, vals in stage_totals.items()}

    cat_buckets: dict[str, list[QueryEvalOutcome]] = defaultdict(list)
    for o in outcomes:
        cat_buckets[o.category].append(o)

    by_category: dict[str, dict[str, float]] = {}
    for cat, bucket in cat_buckets.items():
        if cat == "unanswerable_abstention":
            by_category[cat] = {
                "count": float(len(bucket)),
                "abstention_accuracy": round(
                    avg([1.0 if not o.has_sufficient_evidence else 0.0 for o in bucket]), 4
                ),
                "mean_latency_ms": round(avg([o.latency_ms for o in bucket]), 2),
            }
        else:
            scoped = [o for o in bucket if o.video_id is not None]
            with_forbid = [o for o in bucket if queries_by_id[o.query_id].forbidden_doc_ids]
            by_category[cat] = {
                "count": float(len(bucket)),
                "complete_at_5": avg([float(o.complete_at_5) for o in bucket]),
                "hit_at_1": avg([1.0 if o.hit_at_1 else 0.0 for o in bucket]),
                "hit_at_5": avg([1.0 if o.hit_at_5 else 0.0 for o in bucket]),
                "mrr_at_5": round(
                    avg(
                        [
                            1.0 / o.first_relevant_rank if o.first_relevant_rank else 0.0
                            for o in bucket
                        ]
                    ),
                    4,
                ),
                "keyword_coverage_at_5": round(avg([o.keyword_coverage_at_5 for o in bucket]), 4),
                "cross_episode_leak": round(
                    avg([1.0 if o.cross_episode_leak else 0.0 for o in scoped]), 4
                ),
                "stale_hit": round(avg([1.0 if o.stale_hit else 0.0 for o in with_forbid]), 4),
            }

    failures: list[dict[str, Any]] = []
    for o in outcomes:
        is_fail = (
            o.answerable
            and (
                not o.hit_at_1
                or not o.complete_at_5
                or o.stale_hit
                or o.cross_episode_leak
                or not o.has_sufficient_evidence
            )
        ) or (not o.answerable and o.has_sufficient_evidence)
        if is_fail:
            q = queries_by_id[o.query_id]
            failures.append(
                {
                    "query_id": o.query_id,
                    "category": o.category,
                    "video_id": o.video_id,
                    "query": o.query,
                    "answerable": o.answerable,
                    "expected_docs": list(q.expected_doc_ids),
                    "missing_groups": [
                        group
                        for group, rank in zip(
                            PASSAGE_GROUPS.get(q.query_id, []), o.evidence_ranks, strict=True
                        )
                        if rank is None
                    ],
                    "first_rank": o.first_relevant_rank,
                    "top_doc_id": o.top_doc_id,
                    "top_location": o.top_location,
                    "top_rerank_score": round(o.top_rerank_score, 4)
                    if o.top_rerank_score is not None
                    else None,
                    "has_sufficient_evidence": o.has_sufficient_evidence,
                    "stale_hit": o.stale_hit,
                    "cross_episode_leak": o.cross_episode_leak,
                }
            )

    gate_sweep = {}
    if any(o.top_rerank_score is not None for o in outcomes):
        for threshold in (0.05, 0.20, 0.31, 0.54):
            gate_sweep[f"{threshold:.2f}"] = {
                "accepted": sum(
                    o.top_rerank_score is not None and o.top_rerank_score >= threshold for o in ans
                ),
                "blocked": sum(
                    o.top_rerank_score is None or o.top_rerank_score < threshold for o in unans
                ),
            }

    return ExperimentSummary(
        name=name,
        description=description,
        total_queries=len(outcomes),
        answerable_queries=len(ans),
        unanswerable_queries=len(unans),
        hit_at_1=avg([float(o.hit_at_1) for o in ans]),
        hit_at_3=avg([float(o.hit_at_3) for o in ans]),
        hit_at_5=avg([float(o.hit_at_5) for o in ans]),
        complete_at_5=avg([float(o.complete_at_5) for o in ans]),
        sufficient_and_complete=sum(o.complete_at_5 and o.has_sufficient_evidence for o in ans),
        unanswered_blocked=sum(not o.has_sufficient_evidence for o in unans),
        answerable_accepted=sum(o.has_sufficient_evidence for o in ans),
        expanded_ids=[o.query_id for o in outcomes if o.expanded],
        gate_sweep=gate_sweep,
        recall_at_1=recall(1),
        recall_at_3=recall(3),
        recall_at_5=recall(5),
        mrr_at_5=round(mrr_5, 4),
        ndcg_at_5=round(ndcg_5, 4),
        keyword_coverage_at_5=round(kw_cov, 4),
        cross_episode_leakage_rate=round(leak_rate, 4),
        stale_hit_rate=round(stale_rate, 4),
        answerable_sufficient_rate=ans_suff,
        abstention_accuracy=abstain_acc,
        mean_latency_ms=round(avg(latencies), 2),
        p95_latency_ms=round(_percentile(latencies, 95.0), 2),
        stage_mean_ms=stage_mean_ms,
        by_category=by_category,
        failures=failures,
    )
