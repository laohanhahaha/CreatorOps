"""Metric Semantic Layer, Structured Query Protocol, SafeQueryBuilder, and exact cache."""

from __future__ import annotations

from .cache import AnalyticsQueryCache
from .evidence import DataEvidence, make_evidence_id, serialize_compact_evidence
from .query_builder import SafeQueryBuilder
from .query_protocol import (
    ComparisonSpec,
    FilterSpec,
    OrderSpec,
    StructuredQuerySpec,
    TimeRangeSpec,
)
from .registry import DimensionSpec, MetricRegistry, MetricSpec, get_metric_registry

__all__ = [
    "AnalyticsQueryCache",
    "ComparisonSpec",
    "DataEvidence",
    "DimensionSpec",
    "FilterSpec",
    "MetricRegistry",
    "MetricSpec",
    "OrderSpec",
    "SafeQueryBuilder",
    "StructuredQuerySpec",
    "TimeRangeSpec",
    "get_metric_registry",
    "make_evidence_id",
    "serialize_compact_evidence",
]
