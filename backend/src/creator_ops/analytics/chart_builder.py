"""Deterministic ChartSpec builder supporting 10 visualization types with full provenance metadata."""

from __future__ import annotations

from typing import Any


def _meta(
    *,
    unit: str = "",
    time_range: dict[str, Any] | None = None,
    sample_info: str = "",
    data_source: str = "",
    evidence_id: str | None = None,
    subtitle: str = "",
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if unit:
        out["unit"] = unit
    if time_range:
        out["time_range"] = time_range
    if sample_info:
        out["sample_info"] = sample_info
    if data_source:
        out["data_source"] = data_source
    if evidence_id:
        out["evidence_id"] = evidence_id
    if subtitle:
        out["subtitle"] = subtitle
    return out


def build_kpi_cards_spec(
    *,
    chart_id: str,
    title: str,
    cards: list[dict[str, Any]],
    time_range: dict[str, Any] | None = None,
    sample_info: str = "",
    data_source: str = "",
    evidence_id: str | None = None,
) -> dict[str, Any]:
    """KPI summary card grid spec (`cards`: [{label, value, formatted, unit, delta_text, status}])."""
    return {
        "chart_id": chart_id,
        "type": "kpi_cards",
        "title": title,
        "cards": cards,
        **_meta(
            time_range=time_range,
            sample_info=sample_info,
            data_source=data_source,
            evidence_id=evidence_id,
        ),
    }


def build_line_chart_spec(
    *,
    chart_id: str,
    title: str,
    x_axis: list[str],
    series: list[dict[str, Any]],
    unit: str = "",
    secondary_unit: str = "",
    time_range: dict[str, Any] | None = None,
    sample_info: str = "",
    data_source: str = "",
    evidence_id: str | None = None,
) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "chart_id": chart_id,
        "type": "multi_metric" if secondary_unit else "line",
        "title": title,
        "x_axis": x_axis,
        "series": series,
        **_meta(
            unit=unit,
            time_range=time_range,
            sample_info=sample_info,
            data_source=data_source,
            evidence_id=evidence_id,
        ),
    }
    if secondary_unit:
        spec["secondary_unit"] = secondary_unit
    return spec


def build_bar_chart_spec(
    *,
    chart_id: str,
    title: str,
    x_axis: list[str],
    series: list[dict[str, Any]],
    horizontal: bool = False,
    unit: str = "",
    time_range: dict[str, Any] | None = None,
    sample_info: str = "",
    data_source: str = "",
    evidence_id: str | None = None,
) -> dict[str, Any]:
    return {
        "chart_id": chart_id,
        "type": "horizontal_bar" if horizontal else "bar",
        "title": title,
        "x_axis": x_axis,
        "series": series,
        **_meta(
            unit=unit,
            time_range=time_range,
            sample_info=sample_info,
            data_source=data_source,
            evidence_id=evidence_id,
        ),
    }


def build_share_chart_spec(
    *,
    chart_id: str,
    title: str,
    items: list[dict[str, Any]],
    unit: str = "",
    time_range: dict[str, Any] | None = None,
    sample_info: str = "",
    data_source: str = "",
    evidence_id: str | None = None,
) -> dict[str, Any]:
    """Proportional breakdown donut/pie spec (`items`: [{name, value}])."""
    return {
        "chart_id": chart_id,
        "type": "pie",
        "title": title,
        "items": items,
        **_meta(
            unit=unit,
            time_range=time_range,
            sample_info=sample_info,
            data_source=data_source,
            evidence_id=evidence_id,
        ),
    }


def build_scatter_chart_spec(
    *,
    chart_id: str,
    title: str,
    x_label: str,
    y_label: str,
    points: list[dict[str, Any]],
    x_unit: str = "",
    y_unit: str = "",
    time_range: dict[str, Any] | None = None,
    sample_info: str = "",
    data_source: str = "",
    evidence_id: str | None = None,
) -> dict[str, Any]:
    """Scatter plot spec (`points`: [{label, x, y, group?}])."""
    return {
        "chart_id": chart_id,
        "type": "scatter",
        "title": title,
        "x_label": x_label,
        "y_label": y_label,
        "x_unit": x_unit,
        "y_unit": y_unit,
        "points": points,
        **_meta(
            time_range=time_range,
            sample_info=sample_info,
            data_source=data_source,
            evidence_id=evidence_id,
        ),
    }


def build_waterfall_chart_spec(
    *,
    chart_id: str,
    title: str,
    steps: list[dict[str, Any]],
    unit: str = "",
    time_range: dict[str, Any] | None = None,
    sample_info: str = "",
    data_source: str = "",
    evidence_id: str | None = None,
) -> dict[str, Any]:
    """Contribution waterfall spec (`steps`: [{label, value, kind: 'start'|'delta'|'end'}])."""
    return {
        "chart_id": chart_id,
        "type": "waterfall",
        "title": title,
        "steps": steps,
        **_meta(
            unit=unit,
            time_range=time_range,
            sample_info=sample_info,
            data_source=data_source,
            evidence_id=evidence_id,
        ),
    }


def build_table_chart_spec(
    *,
    chart_id: str,
    title: str,
    columns: list[dict[str, str]],
    rows: list[dict[str, Any]],
    time_range: dict[str, Any] | None = None,
    sample_info: str = "",
    data_source: str = "",
    evidence_id: str | None = None,
) -> dict[str, Any]:
    """Structured comparison table spec rendered directly by DynamicChart."""
    return {
        "chart_id": chart_id,
        "type": "table",
        "title": title,
        "columns": columns,
        "rows": rows,
        **_meta(
            time_range=time_range,
            sample_info=sample_info,
            data_source=data_source,
            evidence_id=evidence_id,
        ),
    }
