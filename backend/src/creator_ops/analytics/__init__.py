"""Composable Data Agent operators, anomaly detection, attribution, evidence, and ChartSpecs."""

from __future__ import annotations

from .anomalies import compute_robust_stats, detect_series_anomalies, percentile_rank
from .attribution import (
    compute_pearson_spearman,
    decompose_additive_by_group,
    decompose_multiplicative,
    decompose_ratio_mix_rate,
)
from .chart_builder import (
    build_bar_chart_spec,
    build_kpi_cards_spec,
    build_line_chart_spec,
    build_scatter_chart_spec,
    build_share_chart_spec,
    build_table_chart_spec,
    build_waterfall_chart_spec,
)
from .evidence import DataEvidence, make_evidence_id, serialize_compact_evidence
from .operators import AnalyticsOperatorEngine

__all__ = [
    "AnalyticsOperatorEngine",
    "DataEvidence",
    "build_bar_chart_spec",
    "build_kpi_cards_spec",
    "build_line_chart_spec",
    "build_scatter_chart_spec",
    "build_share_chart_spec",
    "build_table_chart_spec",
    "build_waterfall_chart_spec",
    "compute_pearson_spearman",
    "compute_robust_stats",
    "decompose_additive_by_group",
    "decompose_multiplicative",
    "decompose_ratio_mix_rate",
    "detect_series_anomalies",
    "make_evidence_id",
    "percentile_rank",
    "serialize_compact_evidence",
]
