"""Core domain types for the Creator Operations RAG engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

SourceType = Literal["subtitle", "pinned_errata", "resource_link", "approved_qa", "doc_note"]
DocumentStatus = Literal["current", "superseded", "archived"]

DEFAULT_AUTHORITY_WEIGHTS: dict[SourceType, float] = {
    "pinned_errata": 1.18,
    "approved_qa": 1.06,
    "resource_link": 1.02,
    "doc_note": 1.00,
    "subtitle": 1.00,
}

DEFAULT_LOCATION_LABELS: dict[SourceType, str] = {
    "pinned_errata": "置顶更正",
    "approved_qa": "审核沉淀问答",
    "resource_link": "配套资料",
    "doc_note": "教程文档",
    "subtitle": "视频字幕",
}


@dataclass(frozen=True, slots=True)
class VideoMeta:
    """Metadata describing a tutorial video."""

    video_id: str
    title: str
    series: str = ""
    published_at: str = ""
    software_name: str = ""
    software_version: str = ""
    summary: str = ""


@dataclass(frozen=True, slots=True)
class DocumentInput:
    """Raw knowledge document submitted to the indexing pipeline."""

    doc_id: str
    video_id: str
    source_type: SourceType
    content: str
    title: str = ""
    status: DocumentStatus = "current"
    supersedes_doc_id: str | None = None
    authority_weight: float | None = None
    software_version: str = ""
    location_label: str | None = None
    content_format: Literal["auto", "srt", "vtt", "markdown", "text"] = "auto"

    def resolved_authority_weight(self) -> float:
        if self.authority_weight is not None:
            return float(self.authority_weight)
        return DEFAULT_AUTHORITY_WEIGHTS[self.source_type]

    def resolved_location_label(self) -> str:
        if self.location_label:
            return self.location_label
        return DEFAULT_LOCATION_LABELS[self.source_type]


@dataclass(frozen=True, slots=True)
class SubtitleSegment:
    """Single timestamped subtitle cue."""

    index: int
    start_sec: float
    end_sec: float
    text: str


@dataclass(frozen=True, slots=True)
class ParentChunkData:
    """Coarser context unit hydrated for LLM generation."""

    parent_id: str
    doc_id: str
    video_id: str
    chunk_index: int
    location_label: str
    time_start_sec: float | None
    time_end_sec: float | None
    content: str
    token_estimate: int


@dataclass(frozen=True, slots=True)
class ChildChunkData:
    """Fine-grained retrieval unit indexed into Milvus and SQLite FTS5."""

    child_id: str
    parent_id: str
    doc_id: str
    video_id: str
    chunk_index: int
    source_type: SourceType
    status: DocumentStatus
    software_version: str
    location_label: str
    time_start_sec: float | None
    time_end_sec: float | None
    authority_weight: float
    text: str


@dataclass(frozen=True, slots=True)
class SparseHit:
    """BM25 recall candidate returned by SQLite FTS5."""

    child_id: str
    parent_id: str
    doc_id: str
    video_id: str
    source_type: str
    status: str
    location_label: str
    time_start_sec: float | None
    time_end_sec: float | None
    authority_weight: float
    text: str
    score: float
    rank: int
    software_version: str = ""


@dataclass(frozen=True, slots=True)
class FusedCandidate:
    """Candidate merged from dense and sparse multi-query recall via RRF."""

    child_id: str
    parent_id: str
    doc_id: str
    video_id: str
    source_type: str
    status: str
    location_label: str
    time_start_sec: float | None
    time_end_sec: float | None
    authority_weight: float
    text: str
    rrf_score: float
    dense_rank: int | None
    bm25_rank: int | None
    dense_score: float | None = None
    bm25_score: float | None = None
    matched_queries: tuple[str, ...] = ()
    software_version: str = ""


@dataclass(frozen=True, slots=True)
class RankedCandidate:
    """Candidate after cross-encoder reranking and authority/freshness governance."""

    candidate: FusedCandidate
    rerank_score: float | None
    final_score: float
    governance_notes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Citation:
    """Machine-verifiable evidence record returned to Agent, UI, and evaluators."""

    citation_id: str
    child_id: str
    parent_id: str
    doc_id: str
    video_id: str
    video_title: str
    source_type: str
    location_label: str
    time_start_sec: float | None
    time_end_sec: float | None
    quote: str
    parent_content: str
    authority_weight: float
    dense_rank: int | None
    bm25_rank: int | None
    rrf_score: float
    rerank_score: float | None
    final_score: float
    governance_notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RetrievalTrace:
    """Full pipeline trace for observability, UI inspection, and ablation evals."""

    original_query: str
    executed_queries: tuple[str, ...]
    filter_expr: str
    dense_enabled: bool
    sparse_enabled: bool
    rerank_enabled: bool
    governance_enabled: bool
    dense_candidates: int
    sparse_candidates: int
    fused_candidates: int
    reranked_candidates: int
    returned_citations: int
    dropped_low_confidence: int
    superseded_filtered: int
    timings_ms: dict[str, float] = field(default_factory=dict)
    candidate_debug: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    """End-to-end output of RAGPipeline.retrieve()."""

    query: str
    citations: tuple[Citation, ...]
    context_text: str
    has_sufficient_evidence: bool
    top_score: float
    trace: RetrievalTrace

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "has_sufficient_evidence": self.has_sufficient_evidence,
            "top_score": self.top_score,
            "context_text": self.context_text,
            "citations": [c.to_dict() for c in self.citations],
            "trace": self.trace.to_dict(),
        }
