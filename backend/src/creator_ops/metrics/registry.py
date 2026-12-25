"""Declarative Metric & Dimension Semantic Registry with alias resolution and formatting."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True, slots=True)
class DimensionSpec:
    dim_id: str
    name: str
    aliases: tuple[str, ...]
    sources: tuple[str, ...]
    description: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "dim_id": self.dim_id,
            "name": self.name,
            "aliases": list(self.aliases),
            "sources": list(self.sources),
            "description": self.description,
        }


@dataclass(frozen=True, slots=True)
class MetricSpec:
    metric_id: str
    name: str
    aliases: tuple[str, ...]
    group: str
    definition: str
    sources: tuple[str, ...]
    formula: str
    aggregation: str  # sum | sum_nullable | ratio_of_sums | ratio_of_sums_nullable | weighted_ratio | non_additive_daily_uv
    unit: str
    fmt: str  # int | float | pct | sec | rate_per_1000
    dimensions: tuple[str, ...]
    time_grains: tuple[str, ...]
    min_sample_size: int = 1
    numerator: str | None = None
    denominator: str | None = None
    multiplier: float = 1.0
    zero_denominator: Any = None
    missing_policy: str = ""
    caveats: tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_ratio(self) -> bool:
        return self.aggregation in {
            "ratio_of_sums",
            "ratio_of_sums_nullable",
            "weighted_ratio",
        }

    @property
    def is_percentage(self) -> bool:
        return self.fmt == "pct"

    def format_value(self, value: float | int | None) -> str:
        if value is None:
            return "N/A（缺失/不可计算）"
        v = float(value)
        if self.fmt == "int":
            return f"{round(v):,}{self.unit}"
        if self.fmt == "pct":
            return f"{v * 100.0:.2f}%"
        if self.fmt == "sec":
            return f"{v:.2f}秒"
        if self.fmt == "rate_per_1000":
            return f"{v:.3f} {self.unit}"
        return f"{v:,.2f}{self.unit}"

    def compute_delta(self, curr: float | None, prev: float | None) -> dict[str, Any]:
        """Compute absolute delta, relative % change, and (for pct metrics) percentage-point delta."""
        if curr is None or prev is None:
            return {
                "delta_abs": None,
                "delta_pct": None,
                "delta_pp": None,
                "formatted_change": "N/A",
            }
        diff = curr - prev
        delta_pct = round((diff / prev) * 100.0, 2) if abs(prev) > 1e-12 else None
        if self.is_percentage:
            delta_pp = round(diff * 100.0, 2)
            sign_pp = "+" if delta_pp > 0 else ""
            pct_part = (
                f"（相对 {'+' if (delta_pct or 0) > 0 else ''}{delta_pct:.2f}%）"
                if delta_pct is not None
                else ""
            )
            fmt = f"{sign_pp}{delta_pp:.2f}个百分点{pct_part}"
            return {
                "delta_abs": round(diff, 6),
                "delta_pct": delta_pct,
                "delta_pp": delta_pp,
                "formatted_change": fmt,
            }
        sign = "+" if diff > 0 else ""
        pct_part = (
            f"（{'+' if (delta_pct or 0) > 0 else ''}{delta_pct:.2f}%）"
            if delta_pct is not None
            else ""
        )
        if self.fmt == "int":
            fmt = f"{sign}{round(diff):,}{self.unit}{pct_part}"
        elif self.fmt == "rate_per_1000":
            fmt = f"{sign}{diff:.3f} {self.unit}{pct_part}"
        else:
            fmt = f"{sign}{diff:.2f}{self.unit}{pct_part}"
        return {
            "delta_abs": round(diff, 6),
            "delta_pct": delta_pct,
            "delta_pp": None,
            "formatted_change": fmt,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_id": self.metric_id,
            "name": self.name,
            "aliases": list(self.aliases),
            "group": self.group,
            "definition": self.definition,
            "sources": list(self.sources),
            "formula": self.formula,
            "aggregation": self.aggregation,
            "numerator": self.numerator,
            "denominator": self.denominator,
            "multiplier": self.multiplier,
            "unit": self.unit,
            "format": self.fmt,
            "dimensions": list(self.dimensions),
            "time_grains": list(self.time_grains),
            "min_sample_size": self.min_sample_size,
            "zero_denominator": self.zero_denominator,
            "missing_policy": self.missing_policy,
            "caveats": list(self.caveats),
        }


class MetricRegistry:
    """Central semantic catalog for resolving, validating, and documenting analytics metrics."""

    def __init__(self, yaml_path: Path | None = None) -> None:
        path = yaml_path or (Path(__file__).resolve().parent / "definitions.yaml")
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        self.version: str = str(raw.get("version") or "1.0")
        self._metrics: dict[str, MetricSpec] = {}
        self._metric_aliases: dict[str, str] = {}
        self._dimensions: dict[str, DimensionSpec] = {}
        self._dim_aliases: dict[str, str] = {}

        for did, cfg in (raw.get("dimensions") or {}).items():
            dspec = DimensionSpec(
                dim_id=str(did),
                name=str(cfg["name"]),
                aliases=tuple(str(a) for a in (cfg.get("aliases") or [])),
                sources=tuple(str(s) for s in (cfg.get("sources") or [])),
                description=str(cfg.get("description") or ""),
            )
            self._dimensions[dspec.dim_id] = dspec
            self._dim_aliases[dspec.dim_id.lower()] = dspec.dim_id
            self._dim_aliases[dspec.name.lower()] = dspec.dim_id
            for alias in dspec.aliases:
                self._dim_aliases[alias.lower()] = dspec.dim_id

        for mid, cfg in (raw.get("metrics") or {}).items():
            mspec = MetricSpec(
                metric_id=str(mid),
                name=str(cfg["name"]),
                aliases=tuple(str(a) for a in (cfg.get("aliases") or [])),
                group=str(cfg.get("group") or "general"),
                definition=str(cfg.get("definition") or ""),
                sources=tuple(str(s) for s in (cfg.get("sources") or [])),
                formula=str(cfg.get("formula") or ""),
                aggregation=str(cfg.get("aggregation") or "sum"),
                unit=str(cfg.get("unit") or ""),
                fmt=str(cfg.get("format") or "float"),
                dimensions=tuple(str(d) for d in (cfg.get("dimensions") or [])),
                time_grains=tuple(str(g) for g in (cfg.get("time_grains") or [])),
                min_sample_size=int(cfg.get("min_sample_size") or 1),
                numerator=cfg.get("numerator"),
                denominator=cfg.get("denominator"),
                multiplier=float(cfg.get("multiplier") or 1.0),
                zero_denominator=cfg.get("zero_denominator"),
                missing_policy=str(cfg.get("missing_policy") or ""),
                caveats=tuple(str(c) for c in (cfg.get("caveats") or [])),
            )
            self._metrics[mspec.metric_id] = mspec
            self._metric_aliases[mspec.metric_id.lower()] = mspec.metric_id
            self._metric_aliases[mspec.name.lower()] = mspec.metric_id
            for alias in mspec.aliases:
                self._metric_aliases[alias.lower()] = mspec.metric_id

    def resolve_metric(self, name_or_alias: str) -> MetricSpec:
        key = name_or_alias.strip().lower()
        mid = self._metric_aliases.get(key)
        if mid is None:
            raise KeyError(
                f"Unknown metric '{name_or_alias}'. Use list_metrics() to inspect registered metrics."
            )
        return self._metrics[mid]

    def resolve_dimension(self, name_or_alias: str) -> DimensionSpec:
        key = name_or_alias.strip().lower()
        did = self._dim_aliases.get(key)
        if did is None:
            raise KeyError(
                f"Unknown dimension '{name_or_alias}'. Use list_dimensions() to inspect supported dimensions."
            )
        return self._dimensions[did]

    def list_metrics(
        self,
        *,
        source: str | None = None,
        group: str | None = None,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in self._metrics.values():
            if source and source not in m.sources:
                continue
            if group and m.group != group:
                continue
            out.append(
                {
                    "metric_id": m.metric_id,
                    "name": m.name,
                    "group": m.group,
                    "unit": m.unit,
                    "aggregation": m.aggregation,
                    "sources": list(m.sources),
                    "aliases": list(m.aliases[:4]),
                    "definition": m.definition,
                }
            )
        return out

    def describe_metric(self, name_or_alias: str) -> dict[str, Any]:
        return self.resolve_metric(name_or_alias).to_dict()

    def list_dimensions(self, *, source: str | None = None) -> list[dict[str, Any]]:
        return [
            d.to_dict()
            for d in self._dimensions.values()
            if not source or source in d.sources
        ]

    def validate_compatibility(
        self,
        metrics: list[MetricSpec],
        dimensions: list[DimensionSpec],
        *,
        data_source: str,
    ) -> list[str]:
        """Return blocking compatibility errors for (metrics, dimensions, data_source)."""
        errors: list[str] = []
        for m in metrics:
            if data_source not in m.sources:
                alt = "（KuaiRec 中请改用 play_to_show_ratio 播放曝光比）" if m.metric_id == "ctr" else ""
                errors.append(
                    f"指标 '{m.metric_id}'（{m.name}）不支持数据源 '{data_source}'{alt}。"
                )
            for d in dimensions:
                if d.dim_id not in m.dimensions:
                    errors.append(
                        f"指标 '{m.metric_id}' 不支持按维度 '{d.dim_id}' 分组。"
                    )
        for d in dimensions:
            if data_source not in d.sources:
                errors.append(
                    f"维度 '{d.dim_id}'（{d.name}）不支持数据源 '{data_source}'。"
                )
        return errors


@lru_cache(maxsize=1)
def get_metric_registry() -> MetricRegistry:
    return MetricRegistry()
