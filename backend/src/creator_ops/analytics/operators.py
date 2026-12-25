"""Composable deterministic Data Agent operators built on Metric Semantic Layer."""

from __future__ import annotations

import math
from typing import Any

from creator_ops.data_sources import ResolvedCreatorContext
from creator_ops.metrics import (
    ComparisonSpec,
    FilterSpec,
    MetricSpec,
    OrderSpec,
    SafeQueryBuilder,
    StructuredQuerySpec,
    TimeRangeSpec,
)

from .anomalies import compute_robust_stats, detect_series_anomalies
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
from .evidence import DataEvidence, make_evidence_id


def _parse_filters(raw_filters: list[dict[str, Any]] | None) -> list[FilterSpec]:
    if not raw_filters:
        return []
    return [FilterSpec.model_validate(f) for f in raw_filters]


def _parse_time_range(raw: dict[str, Any] | None, *, default_days: int = 14) -> TimeRangeSpec:
    if not raw:
        return TimeRangeSpec(type="relative", days=default_days)
    return TimeRangeSpec.model_validate(raw)


def _scale_for_chart(metric: MetricSpec, val: Any) -> float | None:
    if val is None:
        return None
    fv = float(val)
    if metric.is_percentage:
        return round(fv * 100.0, 2)
    return round(fv, 3)


def _display_label(row: dict[str, Any], dim: str) -> str:
    if dim == "video":
        vid = str(row.get("video") or "")
        cap = str(row.get("caption") or "").strip()
        short = (cap[:16] + "…") if len(cap) > 16 else cap
        return f"#{vid} {short}".strip() if short else f"视频#{vid}"
    return str(row.get(dim) or "未知")


class AnalyticsOperatorEngine:
    """
    Deterministic execution engine for all composable Data Agent operators.
    Zero LLM calls inside operators; every output returns `(payload, DataEvidence, charts)`.
    """

    def __init__(self, query_builder: SafeQueryBuilder) -> None:
        self.qb = query_builder
        self.registry = query_builder.registry

    def _chart_meta(
        self, payload: dict[str, Any], ev: DataEvidence
    ) -> dict[str, Any]:
        tr = payload.get("time_range") or {}
        sample_v = payload.get("sample_videos")
        sample_d = payload.get("sample_daily_rows")
        sample_info = f"样本: {sample_v}条视频 / {sample_d}条日记录" if sample_v is not None else ""
        return {
            "time_range": tr,
            "sample_info": sample_info,
            "data_source": ev.data_source,
            "evidence_id": ev.evidence_id,
        }

    def query_metrics(
        self,
        args: dict[str, Any],
        creator_ctx: ResolvedCreatorContext,
        *,
        evidence_seq: int | None = None,
    ) -> tuple[dict[str, Any], DataEvidence, list[dict[str, Any]]]:
        spec = StructuredQuerySpec.model_validate(args)
        payload, ev = self.qb.execute_query(
            spec, creator_ctx, evidence_seq=evidence_seq, operator_name="query_metrics"
        )
        charts = self._auto_charts_for_query(spec, payload, ev)
        if charts:
            ev = self._attach_chart_ids(ev, charts)
        return payload, ev, charts

    def _auto_charts_for_query(
        self,
        spec: StructuredQuerySpec,
        payload: dict[str, Any],
        ev: DataEvidence,
    ) -> list[dict[str, Any]]:
        charts: list[dict[str, Any]] = []
        rows = payload.get("rows") or []
        if not rows:
            return charts
        metrics = [self.registry.resolve_metric(m) for m in spec.metrics]
        dims = [self.registry.resolve_dimension(d) for d in spec.dimensions]
        meta = self._chart_meta(payload, ev)
        qid = payload["query_id"]

        if not dims:
            totals = payload.get("totals") or rows[0]
            comp = (payload.get("comparison") or {}).get("metric_changes") or {}
            cards = []
            for m in metrics:
                val = totals.get(m.metric_id)
                chg = comp.get(m.metric_id) or {}
                cards.append(
                    {
                        "metric_id": m.metric_id,
                        "label": m.name,
                        "value": val,
                        "formatted": m.format_value(val),
                        "unit": m.unit,
                        "delta_text": chg.get("formatted_change") if chg else None,
                    }
                )
            charts.append(
                build_kpi_cards_spec(
                    chart_id=f"kpi_{qid}",
                    title="核心指标概览",
                    cards=cards,
                    **meta,
                )
            )
            return charts

        primary_dim = dims[0].dim_id
        if primary_dim == "date":
            x_axis = [str(r.get("date") or "") for r in rows]
            use_dual = len(metrics) >= 2 and (metrics[0].unit != metrics[1].unit)
            series = []
            for idx, m in enumerate(metrics[:3]):
                s: dict[str, Any] = {
                    "name": f"{m.name}({m.unit})" if m.unit else m.name,
                    "data": [_scale_for_chart(m, r.get(m.metric_id)) for r in rows],
                }
                if use_dual and idx >= 1:
                    s["yAxisIndex"] = 1
                series.append(s)
            charts.append(
                build_line_chart_spec(
                    chart_id=f"trend_{qid}",
                    title=f"{' / '.join(m.name for m in metrics[:2])} 逐日趋势",
                    x_axis=x_axis,
                    series=series,
                    unit=metrics[0].unit,
                    secondary_unit=metrics[1].unit if use_dual else "",
                    **meta,
                )
            )
            return charts

        # Categorical / video ranking bar chart + comparison table
        top_rows = rows[:12]
        m0 = metrics[0]
        labels = [_display_label(r, primary_dim) for r in top_rows]
        charts.append(
            build_bar_chart_spec(
                chart_id=f"bar_{qid}",
                title=f"按{dims[0].name}对比 · {m0.name}",
                x_axis=labels,
                series=[
                    {
                        "name": f"{m0.name}({m0.unit})" if m0.unit else m0.name,
                        "data": [_scale_for_chart(m0, r.get(m0.metric_id)) for r in top_rows],
                    }
                ],
                horizontal=(primary_dim == "video" or len(top_rows) > 7),
                unit=m0.unit,
                **meta,
            )
        )
        if len(metrics) >= 2:
            cols = [{"key": primary_dim, "label": dims[0].name}]
            if primary_dim == "video":
                cols.append({"key": "category", "label": "分类"})
            cols.extend({"key": m.metric_id, "label": f"{m.name}({m.unit})" if m.unit else m.name} for m in metrics)
            t_rows = []
            for r in top_rows:
                tr_row: dict[str, Any] = {primary_dim: _display_label(r, primary_dim)}
                if primary_dim == "video":
                    tr_row["category"] = r.get("category") or "未知"
                for m in metrics:
                    tr_row[m.metric_id] = m.format_value(r.get(m.metric_id))
                t_rows.append(tr_row)
            charts.append(
                build_table_chart_spec(
                    chart_id=f"table_{qid}",
                    title=f"按{dims[0].name}多指标明细",
                    columns=cols,
                    rows=t_rows,
                    **meta,
                )
            )
        return charts

    def compare_periods(
        self,
        args: dict[str, Any],
        creator_ctx: ResolvedCreatorContext,
        *,
        evidence_seq: int | None = None,
    ) -> tuple[dict[str, Any], DataEvidence, list[dict[str, Any]]]:
        metrics_in = list(args.get("metrics") or ["plays", "completion_rate", "follows_per_1000_plays"])
        tr = _parse_time_range(args.get("time_range"), default_days=int(args.get("days") or 14))
        spec = StructuredQuerySpec(
            metrics=metrics_in,
            dimensions=list(args.get("dimensions") or []),
            time_range=tr,
            comparison=ComparisonSpec(type="previous_period"),
            filters=_parse_filters(args.get("filters")),
            exclude_video_ids=list(args.get("exclude_video_ids") or []),
            limit=int(args.get("limit") or 20),
            data_source=args.get("data_source", "auto"),
            scope=args.get("scope", "creator"),
        )
        payload, ev = self.qb.execute_query(
            spec, creator_ctx, evidence_seq=evidence_seq, operator_name="compare_periods"
        )
        meta = self._chart_meta(payload, ev)
        comp = (payload.get("comparison") or {}).get("metric_changes") or {}
        metrics = [self.registry.resolve_metric(m) for m in spec.metrics]

        cards = [
            {
                "metric_id": m.metric_id,
                "label": m.name,
                "value": comp.get(m.metric_id, {}).get("current"),
                "formatted": comp.get(m.metric_id, {}).get("current_formatted", "N/A"),
                "unit": m.unit,
                "delta_text": comp.get(m.metric_id, {}).get("formatted_change"),
            }
            for m in metrics
        ]
        table_rows = [
            {
                "metric": m.name,
                "previous": comp.get(m.metric_id, {}).get("previous_formatted", "N/A"),
                "current": comp.get(m.metric_id, {}).get("current_formatted", "N/A"),
                "change": comp.get(m.metric_id, {}).get("formatted_change", "N/A"),
            }
            for m in metrics
        ]
        charts = [
            build_kpi_cards_spec(
                chart_id=f"period_kpi_{payload['query_id']}",
                title=f"周期对比（{payload['time_range']['start_date']} ~ {payload['time_range']['end_date']} vs 上一周期）",
                cards=cards,
                **meta,
            ),
            build_table_chart_spec(
                chart_id=f"period_tbl_{payload['query_id']}",
                title="核心指标环比变化明细",
                columns=[
                    {"key": "metric", "label": "指标"},
                    {"key": "previous", "label": "上一周期"},
                    {"key": "current", "label": "当前周期"},
                    {"key": "change", "label": "变化（区分%与百分点）"},
                ],
                rows=table_rows,
                **meta,
            ),
        ]
        ev = self._attach_chart_ids(ev, charts)
        return payload, ev, charts

    def compare_videos(
        self,
        args: dict[str, Any],
        creator_ctx: ResolvedCreatorContext,
        *,
        evidence_seq: int | None = None,
    ) -> tuple[dict[str, Any], DataEvidence, list[dict[str, Any]]]:
        metrics_in = list(args.get("metrics") or ["plays", "completion_rate", "like_rate", "follows_per_1000_plays"])
        tr = _parse_time_range(args.get("time_range"), default_days=int(args.get("days") or 30))
        filters = _parse_filters(args.get("filters"))
        video_ids = [str(v).strip() for v in (args.get("video_ids") or []) if str(v).strip()]
        if video_ids:
            filters.append(FilterSpec(field="video_id", operator="in", value=video_ids))
        spec = StructuredQuerySpec(
            metrics=metrics_in,
            dimensions=["video"],
            time_range=tr,
            filters=filters,
            having=_parse_filters(args.get("having")),
            exclude_video_ids=list(args.get("exclude_video_ids") or []),
            order_by=[OrderSpec(metric=metrics_in[0], direction="desc")],
            limit=int(args.get("limit") or 15),
            data_source=args.get("data_source", "auto"),
            scope=args.get("scope", "creator"),
        )
        payload, ev = self.qb.execute_query(
            spec, creator_ctx, evidence_seq=evidence_seq, operator_name="compare_videos"
        )
        rows = payload.get("rows") or []
        metrics = [self.registry.resolve_metric(m) for m in spec.metrics]

        # Attach robust medians across returned videos for immediate peer positioning
        medians: dict[str, Any] = {}
        for m in metrics:
            vals = [float(r[m.metric_id]) for r in rows if r.get(m.metric_id) is not None]
            st = compute_robust_stats(vals)
            medians[m.metric_id] = {
                "median": st["median"],
                "median_formatted": m.format_value(st["median"]),
                "sample_size": st["sample_size"],
            }
        payload["peer_medians"] = medians
        charts = self._auto_charts_for_query(spec, payload, ev)
        if charts:
            ev = self._attach_chart_ids(ev, charts)
        return payload, ev, charts

    def analyze_trend(
        self,
        args: dict[str, Any],
        creator_ctx: ResolvedCreatorContext,
        *,
        evidence_seq: int | None = None,
    ) -> tuple[dict[str, Any], DataEvidence, list[dict[str, Any]]]:
        metrics_in = list(args.get("metrics") or ["plays", "follows_per_1000_plays"])
        tr = _parse_time_range(args.get("time_range"), default_days=int(args.get("days") or 30))
        win = max(2, min(int(args.get("moving_window") or 5), 14))
        spec = StructuredQuerySpec(
            metrics=metrics_in,
            dimensions=["date"],
            time_range=tr,
            filters=_parse_filters(args.get("filters")),
            exclude_video_ids=list(args.get("exclude_video_ids") or []),
            order_by=[OrderSpec(metric="date", direction="asc")],
            limit=90,
            data_source=args.get("data_source", "auto"),
            scope=args.get("scope", "creator"),
        )
        payload, ev = self.qb.execute_query(
            spec, creator_ctx, evidence_seq=evidence_seq, operator_name="analyze_trend"
        )
        rows = payload.get("rows") or []
        metrics = [self.registry.resolve_metric(m) for m in spec.metrics]

        trend_summaries: dict[str, Any] = {}
        for m in metrics:
            valid = [(str(r["date"]), float(r[m.metric_id])) for r in rows if r.get(m.metric_id) is not None]
            if len(valid) >= 2:
                mid = len(valid) // 2
                first_half = sum(v for _, v in valid[:mid]) / max(1, mid)
                second_half = sum(v for _, v in valid[mid:]) / max(1, len(valid) - mid)
                chg = m.compute_delta(second_half, first_half)
                peak = max(valid, key=lambda x: x[1])
                trough = min(valid, key=lambda x: x[1])
                trend_summaries[m.metric_id] = {
                    "name": m.name,
                    "points": len(valid),
                    "first_half_avg": round(first_half, 6),
                    "second_half_avg": round(second_half, 6),
                    "half_over_half": chg,
                    "peak_date": peak[0],
                    "peak_value": round(peak[1], 6),
                    "trough_date": trough[0],
                    "trough_value": round(trough[1], 6),
                }
            else:
                trend_summaries[m.metric_id] = {
                    "name": m.name,
                    "points": len(valid),
                    "note": "有效时间点不足 2 个，无法判断趋势方向。",
                }

        # Add trailing moving average on primary metric
        m0 = metrics[0]
        vals0 = [float(r[m0.metric_id]) if r.get(m0.metric_id) is not None else None for r in rows]
        ma_data: list[float | None] = []
        for i in range(len(vals0)):
            window_vals = [v for v in vals0[max(0, i - win + 1) : i + 1] if v is not None]
            ma_val = (sum(window_vals) / len(window_vals)) if window_vals else None
            ma_data.append(_scale_for_chart(m0, ma_val))

        payload["trend_summaries"] = trend_summaries
        meta = self._chart_meta(payload, ev)
        x_axis = [str(r.get("date") or "") for r in rows]
        use_dual = len(metrics) >= 2 and metrics[0].unit != metrics[1].unit
        series: list[dict[str, Any]] = [
            {
                "name": f"{m0.name}({m0.unit})" if m0.unit else m0.name,
                "data": [_scale_for_chart(m0, r.get(m0.metric_id)) for r in rows],
            },
            {"name": f"{m0.name}({win}日移动均线)", "data": ma_data, "dashed": True},
        ]
        if len(metrics) >= 2:
            m1 = metrics[1]
            s1: dict[str, Any] = {
                "name": f"{m1.name}({m1.unit})" if m1.unit else m1.name,
                "data": [_scale_for_chart(m1, r.get(m1.metric_id)) for r in rows],
            }
            if use_dual:
                s1["yAxisIndex"] = 1
            series.append(s1)

        charts = [
            build_line_chart_spec(
                chart_id=f"trend_ma_{payload['query_id']}",
                title=f"{' 与 '.join(m.name for m in metrics[:2])} 趋势与移动均线",
                x_axis=x_axis,
                series=series,
                unit=m0.unit,
                secondary_unit=metrics[1].unit if use_dual else "",
                **meta,
            )
        ]
        ev = self._attach_chart_ids(ev, charts)
        return payload, ev, charts

    def analyze_distribution(
        self,
        args: dict[str, Any],
        creator_ctx: ResolvedCreatorContext,
        *,
        evidence_seq: int | None = None,
    ) -> tuple[dict[str, Any], DataEvidence, list[dict[str, Any]]]:
        metric_in = str(args.get("metric") or "plays")
        dim_in = str(args.get("dimension") or "video")
        tr = _parse_time_range(args.get("time_range"), default_days=int(args.get("days") or 30))
        spec = StructuredQuerySpec(
            metrics=[metric_in],
            dimensions=[dim_in],
            time_range=tr,
            filters=_parse_filters(args.get("filters")),
            exclude_video_ids=list(args.get("exclude_video_ids") or []),
            order_by=[OrderSpec(metric=metric_in, direction="desc")],
            limit=200,
            data_source=args.get("data_source", "auto"),
            scope=args.get("scope", "creator"),
        )
        payload, ev = self.qb.execute_query(
            spec, creator_ctx, evidence_seq=evidence_seq, operator_name="analyze_distribution"
        )
        m = self.registry.resolve_metric(metric_in)
        d = self.registry.resolve_dimension(dim_in)
        rows = payload.get("rows") or []
        valid_rows = [r for r in rows if r.get(m.metric_id) is not None]
        vals = [float(r[m.metric_id]) for r in valid_rows]
        stats = compute_robust_stats(vals)

        total_sum = sum(vals) if (not m.is_ratio and vals) else None
        top1_share = (
            round(vals[0] / total_sum * 100.0, 2)
            if (total_sum and total_sum > 0 and vals)
            else None
        )
        top3_share = (
            round(sum(vals[:3]) / total_sum * 100.0, 2)
            if (total_sum and total_sum > 0 and len(vals) >= 3)
            else None
        )
        mean_v = stats.get("mean")
        med_v = stats.get("median")
        skew_ratio = (
            round(float(mean_v) / float(med_v), 2)
            if (mean_v is not None and med_v is not None and abs(float(med_v)) > 1e-9)
            else None
        )

        dist_summary = {
            "metric": m.metric_id,
            "metric_name": m.name,
            "dimension": d.dim_id,
            "stats": stats,
            "mean_to_median_ratio": skew_ratio,
            "top1_concentration_pct": top1_share,
            "top3_concentration_pct": top3_share,
            "outlier_skew_flag": bool(
                (skew_ratio is not None and skew_ratio >= 2.0)
                or (top1_share is not None and top1_share >= 40.0 and len(vals) >= 3)
            ),
            "top_5": valid_rows[:5],
            "bottom_5": valid_rows[-5:] if len(valid_rows) > 5 else valid_rows,
        }
        payload["distribution"] = dist_summary
        meta = self._chart_meta(payload, ev)
        top_chart_rows = valid_rows[:12]
        charts = [
            build_bar_chart_spec(
                chart_id=f"dist_{payload['query_id']}",
                title=f"{m.name} 按{d.name}分布排名（Top {len(top_chart_rows)}）",
                x_axis=[_display_label(r, d.dim_id) for r in top_chart_rows],
                series=[
                    {
                        "name": f"{m.name}({m.unit})" if m.unit else m.name,
                        "data": [_scale_for_chart(m, r.get(m.metric_id)) for r in top_chart_rows],
                    }
                ],
                horizontal=True,
                unit=m.unit,
                **meta,
            )
        ]
        ev = self._attach_chart_ids(ev, charts)
        return payload, ev, charts

    def detect_anomalies(
        self,
        args: dict[str, Any],
        creator_ctx: ResolvedCreatorContext,
        *,
        evidence_seq: int | None = None,
    ) -> tuple[dict[str, Any], DataEvidence, list[dict[str, Any]]]:
        metric_in = str(args.get("metric") or "plays")
        dim_in = str(args.get("dimension") or "date")
        method = str(args.get("method") or "mad").lower()
        min_samples = max(3, int(args.get("min_samples") or 5))
        tr = _parse_time_range(args.get("time_range"), default_days=int(args.get("days") or 30))
        spec = StructuredQuerySpec(
            metrics=[metric_in],
            dimensions=[dim_in],
            time_range=tr,
            filters=_parse_filters(args.get("filters")),
            exclude_video_ids=list(args.get("exclude_video_ids") or []),
            order_by=[OrderSpec(metric="date" if dim_in == "date" else metric_in, direction="asc" if dim_in == "date" else "desc")],
            limit=120,
            data_source=args.get("data_source", "auto"),
            scope=args.get("scope", "creator"),
        )
        payload, ev = self.qb.execute_query(
            spec, creator_ctx, evidence_seq=evidence_seq, operator_name="detect_anomalies"
        )
        m = self.registry.resolve_metric(metric_in)
        d = self.registry.resolve_dimension(dim_in)
        rows = payload.get("rows") or []
        points = [
            {"label": _display_label(r, d.dim_id), "val": r.get(m.metric_id), "raw_id": r.get(d.dim_id)}
            for r in rows
        ]
        det = detect_series_anomalies(
            points,
            label_key="label",
            value_key="val",
            method=method,
            min_samples=min_samples,
        )
        payload["anomaly_detection"] = det
        meta = self._chart_meta(payload, ev)
        charts: list[dict[str, Any]] = []
        if rows:
            if d.dim_id == "date":
                charts.append(
                    build_line_chart_spec(
                        chart_id=f"anom_{payload['query_id']}",
                        title=f"{m.name} 异常波动检测（{det['status']}）",
                        x_axis=[str(r.get("date") or "") for r in rows],
                        series=[
                            {
                                "name": m.name,
                                "data": [_scale_for_chart(m, r.get(m.metric_id)) for r in rows],
                            },
                            {
                                "name": "移动均值基线",
                                "data": [_scale_for_chart(m, pt["moving_avg"]) for pt in det["moving_average"]],
                                "dashed": True,
                            },
                        ],
                        unit=m.unit,
                        **meta,
                    )
                )
            else:
                top_r = rows[:12]
                charts.append(
                    build_bar_chart_spec(
                        chart_id=f"anom_{payload['query_id']}",
                        title=f"{m.name} 按{d.name}异常个体检测（{det['status']}）",
                        x_axis=[_display_label(r, d.dim_id) for r in top_r],
                        series=[
                            {
                                "name": m.name,
                                "data": [_scale_for_chart(m, r.get(m.metric_id)) for r in top_r],
                            }
                        ],
                        horizontal=True,
                        unit=m.unit,
                        **meta,
                    )
                )
        if charts:
            ev = self._attach_chart_ids(ev, charts)
        return payload, ev, charts

    def analyze_contribution(
        self,
        args: dict[str, Any],
        creator_ctx: ResolvedCreatorContext,
        *,
        evidence_seq: int | None = None,
    ) -> tuple[dict[str, Any], DataEvidence, list[dict[str, Any]]]:
        """
        Deterministic contribution analysis supporting:
          - Additive metrics by dimension (video/category/duration_bucket) + optional multiplicative decomposition
          - Ratio metrics via exact Kitagawa-Bennet Mix vs Rate + New/Disappeared decomposition (with Simpson's Paradox check)
        """
        metric_in = str(args.get("metric") or "follows_per_1000_plays")
        dim_in = str(args.get("dimension") or "category")
        tr = _parse_time_range(args.get("time_range"), default_days=int(args.get("days") or 14))
        filters = _parse_filters(args.get("filters"))
        exclude_ids = list(args.get("exclude_video_ids") or [])
        m = self.registry.resolve_metric(metric_in)
        d = self.registry.resolve_dimension(dim_in)

        spec = StructuredQuerySpec(
            metrics=[m.metric_id],
            dimensions=[d.dim_id],
            time_range=tr,
            comparison=ComparisonSpec(type="previous_period"),
            filters=filters,
            exclude_video_ids=exclude_ids,
            limit=100,
            data_source=args.get("data_source", "auto"),
            scope=args.get("scope", "creator"),
        )
        payload, ev = self.qb.execute_query(
            spec, creator_ctx, evidence_seq=evidence_seq, operator_name="analyze_contribution"
        )
        tr_curr = payload["time_range"]
        tr_prev = (payload.get("comparison") or {}).get("previous_window") or {}
        meta = self._chart_meta(payload, ev)
        charts: list[dict[str, Any]] = []

        if m.is_ratio:
            curr_comp = self.qb.fetch_ratio_components(
                metric_id=m.metric_id,
                dimension=d.dim_id,
                creator_ctx=creator_ctx,
                start_date=tr_curr["start_date"],
                end_date=tr_curr["end_date"],
                filters=filters,
                exclude_video_ids=exclude_ids,
                scope=spec.scope,
                data_source=spec.data_source,
            )
            prev_comp = self.qb.fetch_ratio_components(
                metric_id=m.metric_id,
                dimension=d.dim_id,
                creator_ctx=creator_ctx,
                start_date=tr_prev["start_date"],
                end_date=tr_prev["end_date"],
                filters=filters,
                exclude_video_ids=exclude_ids,
                scope=spec.scope,
                data_source=spec.data_source,
            )
            mult = 100.0 if m.is_percentage else m.multiplier
            unit_lbl = "百分点(pp)" if m.is_percentage else m.unit
            decomp = decompose_ratio_mix_rate(
                metric_name=m.name,
                dimension=d.dim_id,
                prev_groups=prev_comp,
                curr_groups=curr_comp,
                multiplier=mult,
                top_n=12,
            )
            payload["contribution_analysis"] = decomp
            if decomp.get("reconciled"):
                comps = decomp["components"]
                wf_steps = [
                    {"label": "上期均值", "value": round(float(decomp["previous_rate"]), 3), "kind": "start"},
                    {"label": "组内效率变化", "value": round(float(comps["within_group_rate_effect"]), 3), "kind": "delta"},
                    {"label": "结构权重变化", "value": round(float(comps["mix_weight_shift_effect"]), 3), "kind": "delta"},
                ]
                if abs(float(comps["new_groups_effect"])) > 1e-6:
                    wf_steps.append({"label": "新增分组影响", "value": round(float(comps["new_groups_effect"]), 3), "kind": "delta"})
                if abs(float(comps["disappeared_groups_effect"])) > 1e-6:
                    wf_steps.append({"label": "消失分组影响", "value": round(float(comps["disappeared_groups_effect"]), 3), "kind": "delta"})
                wf_steps.append({"label": "当期均值", "value": round(float(decomp["current_rate"]), 3), "kind": "end"})
                charts.append(
                    build_waterfall_chart_spec(
                        chart_id=f"wf_ratio_{payload['query_id']}",
                        title=f"{m.name} 变化分解（按{d.name}：效率 vs 结构权重）",
                        steps=wf_steps,
                        unit=unit_lbl,
                        **meta,
                    )
                )
        else:
            curr_map = {
                _display_label(r, d.dim_id): float(r.get(m.metric_id) or 0.0)
                for r in (payload.get("rows") or [])
            }
            prev_rows = (payload.get("comparison") or {}).get("previous_rows") or []
            prev_map = {
                _display_label(r, d.dim_id): float(r.get(m.metric_id) or 0.0)
                for r in prev_rows
            }
            decomp = decompose_additive_by_group(
                metric_name=m.name,
                dimension=d.dim_id,
                prev_by_group=prev_map,
                curr_by_group=curr_map,
                top_n=12,
            )
            # Bonus exact multiplicative decomposition when decomposing new_follows!
            if m.metric_id == "new_follows":
                pf_spec = StructuredQuerySpec(
                    metrics=["plays", "new_follows", "follows_per_1000_plays"],
                    dimensions=[],
                    time_range=tr,
                    comparison=ComparisonSpec(type="previous_period"),
                    filters=filters,
                    exclude_video_ids=exclude_ids,
                    data_source=spec.data_source,
                    scope=spec.scope,
                )
                pf_res, _ = self.qb.execute_query(pf_spec, creator_ctx, operator_name="multiplicative_helper")
                mc = (pf_res.get("comparison") or {}).get("metric_changes") or {}
                p_prev = float(mc.get("plays", {}).get("previous") or 0.0)
                p_curr = float(mc.get("plays", {}).get("current") or 0.0)
                e_prev = float(mc.get("follows_per_1000_plays", {}).get("previous") or 0.0) / 1000.0
                e_curr = float(mc.get("follows_per_1000_plays", {}).get("current") or 0.0) / 1000.0
                decomp["multiplicative_decomposition"] = decompose_multiplicative(
                    metric_name="新增关注数",
                    factor_a_name="播放量",
                    factor_b_name="单次播放关注效率",
                    a_prev=p_prev,
                    b_prev=e_prev,
                    a_curr=p_curr,
                    b_curr=e_curr,
                )
            payload["contribution_analysis"] = decomp
            top_c = decomp["top_contributors"][:6]
            wf_steps = [{"label": "上期总计", "value": round(float(decomp["total_previous"]), 2), "kind": "start"}]
            shown_delta = 0.0
            for item in top_c:
                dv = float(item["delta"])
                shown_delta += dv
                wf_steps.append({"label": str(item["group"])[:14], "value": round(dv, 2), "kind": "delta"})
            rest_delta = float(decomp["total_delta"]) - shown_delta
            if abs(rest_delta) > 1e-4 and len(decomp["top_contributors"]) > len(top_c):
                wf_steps.append({"label": "其余分组汇总", "value": round(rest_delta, 2), "kind": "delta"})
            wf_steps.append({"label": "当期总计", "value": round(float(decomp["total_current"]), 2), "kind": "end"})
            charts.append(
                build_waterfall_chart_spec(
                    chart_id=f"wf_add_{payload['query_id']}",
                    title=f"{m.name} 变化贡献瀑布图（按{d.name}）",
                    steps=wf_steps,
                    unit=m.unit,
                    **meta,
                )
            )

        ev = DataEvidence(
            evidence_id=ev.evidence_id,
            data_source=ev.data_source,
            data_version=ev.data_version,
            query_id=ev.query_id,
            operator="analyze_contribution",
            metric_definitions=ev.metric_definitions,
            time_range=ev.time_range,
            dimensions=ev.dimensions,
            filters=ev.filters,
            sample_size=ev.sample_size,
            calculation_method=str(payload["contribution_analysis"].get("method") or "contribution"),
            summary=payload,
            coverage=ev.coverage,
            caveats=ev.caveats,
            chart_ids=[c["chart_id"] for c in charts],
            cached=ev.cached,
        )
        return payload, ev, charts

    def analyze_correlation(
        self,
        args: dict[str, Any],
        creator_ctx: ResolvedCreatorContext,
        *,
        evidence_seq: int | None = None,
    ) -> tuple[dict[str, Any], DataEvidence, list[dict[str, Any]]]:
        mx_in = str(args.get("metric_x") or "completion_rate")
        my_in = str(args.get("metric_y") or "follows_per_1000_plays")
        dim_in = str(args.get("dimension") or "video")
        tr = _parse_time_range(args.get("time_range"), default_days=int(args.get("days") or 30))
        spec = StructuredQuerySpec(
            metrics=[mx_in, my_in],
            dimensions=[dim_in],
            time_range=tr,
            filters=_parse_filters(args.get("filters")),
            exclude_video_ids=list(args.get("exclude_video_ids") or []),
            limit=200,
            data_source=args.get("data_source", "auto"),
            scope=args.get("scope", "creator"),
        )
        payload, ev = self.qb.execute_query(
            spec, creator_ctx, evidence_seq=evidence_seq, operator_name="analyze_correlation"
        )
        mx = self.registry.resolve_metric(mx_in)
        my = self.registry.resolve_metric(my_in)
        d = self.registry.resolve_dimension(dim_in)
        rows = payload.get("rows") or []

        xs: list[float] = []
        ys: list[float] = []
        pts: list[dict[str, Any]] = []
        for r in rows:
            xv = r.get(mx.metric_id)
            yv = r.get(my.metric_id)
            if xv is None or yv is None:
                continue
            xs.append(float(xv))
            ys.append(float(yv))
            pts.append(
                {
                    "label": _display_label(r, d.dim_id),
                    "x": _scale_for_chart(mx, xv),
                    "y": _scale_for_chart(my, yv),
                    "group": str(r.get("category") or d.dim_id),
                }
            )
        corr = compute_pearson_spearman(xs, ys)
        payload["correlation"] = {
            "metric_x": mx.metric_id,
            "metric_y": my.metric_id,
            "dimension": d.dim_id,
            **corr,
        }
        meta = self._chart_meta(payload, ev)
        charts = (
            [
                build_scatter_chart_spec(
                    chart_id=f"scatter_{payload['query_id']}",
                    title=f"{mx.name} vs {my.name} 相关性散点图（Spearman ρ={corr.get('spearman_rho')}）",
                    x_label=mx.name,
                    y_label=my.name,
                    x_unit=mx.unit,
                    y_unit=my.unit,
                    points=pts[:80],
                    **meta,
                )
            ]
            if pts
            else []
        )
        if charts:
            ev = self._attach_chart_ids(ev, charts)
        return payload, ev, charts

    def analyze_content_categories(
        self,
        args: dict[str, Any],
        creator_ctx: ResolvedCreatorContext,
        *,
        evidence_seq: int | None = None,
    ) -> tuple[dict[str, Any], DataEvidence, list[dict[str, Any]]]:
        dim_in = str(args.get("dimension") or "category")
        metrics_in = list(args.get("metrics") or ["plays", "completion_rate", "like_rate", "follows_per_1000_plays"])
        tr = _parse_time_range(args.get("time_range"), default_days=int(args.get("days") or 30))
        spec = StructuredQuerySpec(
            metrics=metrics_in,
            dimensions=[dim_in],
            time_range=tr,
            comparison=ComparisonSpec(type="previous_period") if args.get("compare_previous") else None,
            filters=_parse_filters(args.get("filters")),
            having=_parse_filters(args.get("having")),
            exclude_video_ids=list(args.get("exclude_video_ids") or []),
            order_by=[OrderSpec(metric=metrics_in[0], direction="desc")],
            limit=int(args.get("limit") or 15),
            data_source=args.get("data_source", "auto"),
            scope=args.get("scope", "creator"),
        )
        payload, ev = self.qb.execute_query(
            spec, creator_ctx, evidence_seq=evidence_seq, operator_name="analyze_content_categories"
        )
        rows = payload.get("rows") or []
        d = self.registry.resolve_dimension(dim_in)
        m0 = self.registry.resolve_metric(metrics_in[0])
        meta = self._chart_meta(payload, ev)
        charts = self._auto_charts_for_query(spec, payload, ev)
        if rows and not m0.is_ratio:
            items = [
                {"name": str(r.get(d.dim_id) or "未知"), "value": float(r.get(m0.metric_id) or 0.0)}
                for r in rows[:8]
                if float(r.get(m0.metric_id) or 0.0) > 0
            ]
            if len(items) >= 2:
                charts.append(
                    build_share_chart_spec(
                        chart_id=f"share_{payload['query_id']}",
                        title=f"各{d.name} {m0.name}占比结构",
                        items=items,
                        unit=m0.unit,
                        **meta,
                    )
                )
        if charts:
            ev = self._attach_chart_ids(ev, charts)
        return payload, ev, charts

    def calculate_what_if(
        self,
        args: dict[str, Any],
        creator_ctx: ResolvedCreatorContext,
        *,
        evidence_seq: int | None = None,
    ) -> tuple[dict[str, Any], DataEvidence, list[dict[str, Any]]]:
        """
        Deterministic What-If sensitivity engine. Strictly tagged `user_hypothetical`
        and clearly declares assumptions and limitations so hypotheticals are never
        presented as realized operational data.
        """
        scenario = str(args.get("scenario_type") or "rate_recovery").strip()
        tr = _parse_time_range(args.get("time_range"), default_days=int(args.get("days") or 14))
        filters = _parse_filters(args.get("filters"))
        exclude_ids = list(args.get("exclude_video_ids") or [])

        if scenario == "exclude_outlier_impact":
            metrics_in = list(args.get("metrics") or ["plays", "new_follows", "completion_rate", "follows_per_1000_plays"])
            base_spec = StructuredQuerySpec(
                metrics=metrics_in,
                dimensions=[],
                time_range=tr,
                filters=filters,
                data_source=args.get("data_source", "auto"),
                scope=args.get("scope", "creator"),
            )
            base_res, base_ev = self.qb.execute_query(base_spec, creator_ctx, operator_name="what_if_base")
            target_excl = list(exclude_ids)
            auto_picked: str | None = None
            if not target_excl:
                # Automatically identify the single highest-play video in this window
                top_spec = StructuredQuerySpec(
                    metrics=["plays"],
                    dimensions=["video"],
                    time_range=tr,
                    filters=filters,
                    order_by=[OrderSpec(metric="plays", direction="desc")],
                    limit=1,
                    data_source=args.get("data_source", "auto"),
                    scope=args.get("scope", "creator"),
                )
                top_res, _ = self.qb.execute_query(top_spec, creator_ctx, operator_name="what_if_top")
                if top_res.get("rows"):
                    auto_picked = str(top_res["rows"][0]["video"])
                    target_excl = [auto_picked]
            excl_spec = base_spec.model_copy(update={"exclude_video_ids": target_excl})
            excl_res, _ = self.qb.execute_query(excl_spec, creator_ctx, operator_name="what_if_excluded")
            deltas: dict[str, Any] = {}
            for m_str in metrics_in:
                m = self.registry.resolve_metric(m_str)
                bv = (base_res.get("totals") or {}).get(m.metric_id)
                ev_val = (excl_res.get("totals") or {}).get(m.metric_id)
                deltas[m.metric_id] = {
                    "label": m.name,
                    "with_all": bv,
                    "with_all_formatted": m.format_value(bv),
                    "after_exclusion": ev_val,
                    "after_exclusion_formatted": m.format_value(ev_val),
                    **m.compute_delta(
                        float(ev_val) if ev_val is not None else None,
                        float(bv) if bv is not None else None,
                    ),
                }
            payload = {
                "scenario_type": "exclude_outlier_impact",
                "is_hypothetical": False,
                "data_source": base_ev.data_source,
                "time_range": base_res["time_range"],
                "excluded_video_ids": target_excl,
                "auto_selected_top_video": auto_picked,
                "sample_videos_before": base_res["sample_videos"],
                "sample_videos_after": excl_res["sample_videos"],
                "metric_comparison": deltas,
                "assumptions": ["在同一时间窗口与过滤条件下剔除指定视频后按原始分子分母重新聚合。"],
            }
            ev = DataEvidence(
                evidence_id=make_evidence_id(evidence_seq),
                data_source=base_ev.data_source,
                data_version=base_ev.data_version,
                query_id=f"wif_{base_ev.query_id}",
                operator="calculate_what_if",
                metric_definitions=base_ev.metric_definitions,
                time_range=base_res["time_range"],
                dimensions=[],
                filters=[f.model_dump() for f in filters],
                sample_size=int(excl_res["sample_videos"]),
                calculation_method="exact_reaggregation_after_video_exclusion",
                summary=payload,
                coverage=excl_res["coverage"],
                caveats=base_ev.caveats,
            )
            t_rows = [
                {
                    "metric": v["label"],
                    "before": v["with_all_formatted"],
                    "after": v["after_exclusion_formatted"],
                    "delta": v["formatted_change"],
                }
                for v in deltas.values()
            ]
            charts = [
                build_table_chart_spec(
                    chart_id=f"wif_excl_{base_ev.query_id}",
                    title=f"剔除视频 {','.join(target_excl)} 前后指标对比",
                    columns=[
                        {"key": "metric", "label": "指标"},
                        {"key": "before", "label": "剔除前（全部）"},
                        {"key": "after", "label": "剔除后"},
                        {"key": "delta", "label": "差异"},
                    ],
                    rows=t_rows,
                    time_range=base_res["time_range"],
                    data_source=base_ev.data_source,
                    evidence_id=ev.evidence_id,
                )
            ]
            return payload, self._attach_chart_ids(ev, charts), charts

        if scenario == "daily_pace_target":
            # Projection under explicit user assumptions (e.g., 10,000 plays/day for 30 days)
            current_value = float(args.get("current_value") or 0.0)
            target_value = float(args.get("target_value") or 100000.0)
            assumed_daily_gain = args.get("assumed_daily_gain")
            horizon_days = int(args.get("horizon_days") or 30)
            expiring_in_horizon = float(args.get("expiring_value") or 0.0)
            metric_label = str(args.get("metric_label") or "有效播放量")

            if assumed_daily_gain is None:
                # Derive recent 7-day daily pace deterministically from creator data
                pace_spec = StructuredQuerySpec(
                    metrics=["plays"],
                    dimensions=[],
                    time_range=TimeRangeSpec(type="relative", days=7),
                    data_source=args.get("data_source", "auto"),
                    scope=args.get("scope", "creator"),
                )
                pace_res, _ = self.qb.execute_query(pace_spec, creator_ctx, operator_name="what_if_pace")
                obs_days = max(1, int(pace_res["time_range"].get("observed_days") or 7))
                tot_p = float((pace_res.get("totals") or {}).get("plays") or 0.0)
                daily_rate = tot_p / obs_days
                pace_source = f"按近{obs_days}天实际日均播放量估算（{daily_rate:,.1f}/天）"
            else:
                daily_rate = float(assumed_daily_gain)
                pace_source = f"按用户假设增速计算（{daily_rate:,.1f}/天）"

            projected_gain = daily_rate * horizon_days
            projected_total = max(0.0, current_value - expiring_in_horizon + projected_gain)
            remaining_gap = max(0.0, target_value - projected_total)
            shortfall_now = max(0.0, target_value - current_value)
            days_needed = math.ceil(shortfall_now / daily_rate) if (daily_rate > 0 and shortfall_now > 0) else (0 if shortfall_now == 0 else None)

            payload = {
                "scenario_type": "daily_pace_target",
                "is_hypothetical": True,
                "metric_label": metric_label,
                "current_value": round(current_value, 2),
                "target_value": round(target_value, 2),
                "assumed_daily_gain": round(daily_rate, 2),
                "horizon_days": horizon_days,
                "expiring_value_assumed": round(expiring_in_horizon, 2),
                "projected_gross_gain": round(projected_gain, 2),
                "projected_net_total": round(projected_total, 2),
                "would_reach_target": projected_total >= target_value,
                "remaining_gap_after_horizon": round(remaining_gap, 2),
                "estimated_days_at_steady_pace": days_needed,
                "assumptions": [
                    pace_source,
                    f"测算窗口为 {horizon_days} 天，扣除假设滚动失效值 {expiring_in_horizon:,.0f}。",
                    "该测算为确定性算术推演（user_hypothetical），不构成平台流量承诺。",
                ],
                "model_limitations": [
                    "未考虑未来发布频率变化、爆款波动及滚动窗口逐日滑出效应（除非显式提供 expiring_value）。"
                ],
            }
            ev = DataEvidence(
                evidence_id=make_evidence_id(evidence_seq),
                data_source="user_hypothetical",
                data_version=creator_ctx.data_version,
                query_id=f"wif_pace_{horizon_days}d",
                operator="calculate_what_if",
                metric_definitions={"projected_total": f"假设测算：{metric_label}"},
                time_range={"horizon_days": horizon_days, "is_hypothetical": True},
                dimensions=[],
                filters=[],
                sample_size=1,
                calculation_method="deterministic_linear_what_if_projection",
                summary=payload,
                caveats=payload["assumptions"] + payload["model_limitations"],
            )
            return payload, ev, []

        # Default: rate_recovery (e.g., if completion_rate or follows_per_1000_plays recovers to previous period / target)
        target_metric_str = str(args.get("metric") or "follows_per_1000_plays")
        m = self.registry.resolve_metric(target_metric_str)
        if not m.is_ratio:
            raise ValueError(f"rate_recovery scenario requires a ratio metric, got '{m.metric_id}'.")
        base_spec = StructuredQuerySpec(
            metrics=["plays", m.metric_id],
            dimensions=[],
            time_range=tr,
            comparison=ComparisonSpec(type="previous_period"),
            filters=filters,
            exclude_video_ids=exclude_ids,
            data_source=args.get("data_source", "auto"),
            scope=args.get("scope", "creator"),
        )
        base_res, base_ev = self.qb.execute_query(base_spec, creator_ctx, operator_name="what_if_rate")
        totals = base_res.get("totals") or {}
        comp = (base_res.get("comparison") or {}).get("metric_changes") or {}
        plays_curr = float(totals.get("plays") or 0.0)
        rate_curr = totals.get(m.metric_id)
        target_rate = args.get("target_rate")
        if target_rate is None:
            target_rate = comp.get(m.metric_id, {}).get("previous")
            target_desc = "上一周期实际水平"
        else:
            target_rate = float(target_rate)
            target_desc = f"用户指定目标值（{m.format_value(target_rate)}）"

        if rate_curr is None or target_rate is None or plays_curr <= 0:
            payload = {
                "scenario_type": "rate_recovery",
                "is_hypothetical": True,
                "computable": False,
                "reason": "当前周期播放量、当前指标或目标对比基准缺失，无法完成假设测算。",
            }
        else:
            rc = float(rate_curr)
            rt = float(target_rate)
            div = m.multiplier if m.multiplier > 0 else 1.0
            actual_num = plays_curr * (rc / div)
            hypo_num = plays_curr * (rt / div)
            delta_num = hypo_num - actual_num
            payload = {
                "scenario_type": "rate_recovery",
                "is_hypothetical": True,
                "computable": True,
                "metric": m.metric_id,
                "metric_name": m.name,
                "base_plays_held_constant": round(plays_curr),
                "current_rate": round(rc, 6),
                "current_rate_formatted": m.format_value(rc),
                "target_rate": round(rt, 6),
                "target_rate_formatted": m.format_value(rt),
                "target_source": target_desc,
                "current_implied_count": round(actual_num, 1),
                "hypothetical_implied_count": round(hypo_num, 1),
                "hypothetical_delta_count": round(delta_num, 1),
                "assumptions": [
                    f"保持当前周期播放量（{round(plays_curr):,} 次）不变，仅假设 {m.name} 变化至 {target_desc}。",
                    "该测算为假设推演（user_hypothetical），未建模推荐算法因指标改善带来的二次曝光放大效应。",
                ],
            }
        ev = DataEvidence(
            evidence_id=make_evidence_id(evidence_seq),
            data_source="user_hypothetical",
            data_version=base_ev.data_version,
            query_id=f"wif_rate_{base_ev.query_id}",
            operator="calculate_what_if",
            metric_definitions={m.metric_id: f"假设恢复测算：{m.name}"},
            time_range=base_res["time_range"],
            dimensions=[],
            filters=[f.model_dump() for f in filters],
            sample_size=int(base_res["sample_videos"]),
            calculation_method="deterministic_ceteris_paribus_rate_recovery",
            summary=payload,
            coverage=base_res["coverage"],
            caveats=list(payload.get("assumptions") or []),
        )
        return payload, ev, []

    @staticmethod
    def _attach_chart_ids(ev: DataEvidence, charts: list[dict[str, Any]]) -> DataEvidence:
        return DataEvidence(
            evidence_id=ev.evidence_id,
            data_source=ev.data_source,
            data_version=ev.data_version,
            query_id=ev.query_id,
            operator=ev.operator,
            metric_definitions=ev.metric_definitions,
            time_range=ev.time_range,
            dimensions=ev.dimensions,
            filters=ev.filters,
            sample_size=ev.sample_size,
            calculation_method=ev.calculation_method,
            summary=ev.summary,
            coverage=ev.coverage,
            caveats=ev.caveats,
            chart_ids=[str(c.get("chart_id") or "") for c in charts if c.get("chart_id")],
            cached=ev.cached,
        )
