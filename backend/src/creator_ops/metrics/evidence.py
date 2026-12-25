"""Traceable DataEvidence records and compact LLM context projections."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class DataEvidence:
    """
    Immutable, auditable record attached to every deterministic query or analytical operator.
    Strictly separates structured analytical evidence from platform KB citations (`P1-C1`).
    """

    evidence_id: str
    data_source: str  # 'kuairec_real' | 'kuairec_derived' | 'platform_simulated' | 'user_hypothetical'
    data_version: str
    query_id: str
    operator: str
    metric_definitions: dict[str, str]
    time_range: dict[str, Any]
    dimensions: list[str]
    filters: list[dict[str, Any]]
    sample_size: int
    calculation_method: str
    summary: dict[str, Any]
    coverage: dict[str, Any] = field(default_factory=dict)
    caveats: list[str] = field(default_factory=list)
    chart_ids: list[str] = field(default_factory=list)
    cached: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def compact_llm_view(self, *, max_rows: int = 12) -> dict[str, Any]:
        """Project a token-safe summary for LLM reasoning without dumping huge raw tables."""
        compact_summary = _compact_payload(self.summary, max_rows=max_rows)
        return {
            "evidence_id": self.evidence_id,
            "data_source": self.data_source,
            "data_version": self.data_version,
            "operator": self.operator,
            "time_range": self.time_range,
            "dimensions": self.dimensions,
            "filters": self.filters,
            "sample_size": self.sample_size,
            "calculation_method": self.calculation_method,
            "metrics": self.metric_definitions,
            "coverage": self.coverage,
            "summary": compact_summary,
            "caveats": self.caveats,
            "chart_ids": self.chart_ids,
            "cached": self.cached,
        }


def make_evidence_id(seq: int | None = None) -> str:
    if seq is not None and seq >= 1:
        return f"E{seq}"
    return f"E-{uuid.uuid4().hex[:6].upper()}"


def _compact_payload(obj: Any, *, max_rows: int = 12) -> Any:
    if isinstance(obj, list):
        if len(obj) > max_rows:
            return {
                "showing_top": max_rows,
                "total_rows": len(obj),
                "rows": [_compact_payload(x, max_rows=max_rows) for x in obj[:max_rows]],
            }
        return [_compact_payload(x, max_rows=max_rows) for x in obj]
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k in {"charts", "chart_spec", "raw_series_full"}:
                continue
            out[k] = _compact_payload(v, max_rows=max_rows)
        return out
    return obj


def serialize_compact_evidence(ev: DataEvidence, *, max_rows: int = 12) -> str:
    return json.dumps(ev.compact_llm_view(max_rows=max_rows), ensure_ascii=False, separators=(",", ":"))
