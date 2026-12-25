"""Typed structured query protocol for safe, deterministic Data Agent queries (no raw SQL)."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

FilterOperator = Literal["eq", "neq", "gt", "gte", "lt", "lte", "in", "not_in", "contains"]
TimeRangeType = Literal["relative", "absolute", "all", "lifecycle"]
ComparisonType = Literal["none", "previous_period", "author_baseline", "category_baseline"]
DataSourcePreference = Literal["auto", "kuairec_real", "platform_simulated"]
QueryScope = Literal["creator", "public_benchmark"]


class TimeRangeSpec(BaseModel):
    """Unified historical-aware time window specification."""

    type: TimeRangeType = "relative"
    days: int | None = Field(default=30, ge=1, le=365)
    start_date: str | None = Field(default=None, description="Inclusive ISO date YYYY-MM-DD")
    end_date: str | None = Field(default=None, description="Inclusive ISO date YYYY-MM-DD")
    min_lifecycle_day: int | None = Field(default=None, ge=0, le=3650)
    max_lifecycle_day: int | None = Field(default=None, ge=0, le=3650)

    @field_validator("start_date", "end_date")
    @classmethod
    def _clean_date(cls, v: str | None) -> str | None:
        if v is None:
            return None
        s = v.strip()
        if not s:
            return None
        if len(s) == 8 and s.isdigit():
            return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
        return s


class ComparisonSpec(BaseModel):
    """Optional comparison mode aligned to equal window length or peer baseline."""

    type: ComparisonType = "none"
    baseline_days: int | None = Field(default=None, ge=1, le=365)


class FilterSpec(BaseModel):
    """Single safe whitelisted filter predicate (pre-aggregation or post-aggregation HAVING)."""

    field: str = Field(min_length=1, max_length=64)
    operator: FilterOperator = "eq"
    value: Any


class OrderSpec(BaseModel):
    """Ordering directive on a requested metric or dimension."""

    metric: str = Field(min_length=1, max_length=64)
    direction: Literal["asc", "desc"] = "desc"


class StructuredQuerySpec(BaseModel):
    """
    Declarative query contract emitted by Data Agent and validated/compiled
    into parameterized SQL exclusively by the deterministic SafeQueryBuilder.
    """

    metrics: list[str] = Field(min_length=1, max_length=16)
    dimensions: list[str] = Field(default_factory=list, max_length=4)
    time_range: TimeRangeSpec = Field(default_factory=TimeRangeSpec)
    comparison: ComparisonSpec | None = None
    filters: list[FilterSpec] = Field(default_factory=list, max_length=16)
    having: list[FilterSpec] = Field(default_factory=list, max_length=10)
    exclude_video_ids: list[str] = Field(default_factory=list, max_length=100)
    order_by: list[OrderSpec] = Field(default_factory=list, max_length=4)
    limit: int = Field(default=20, ge=1, le=200)
    data_source: DataSourcePreference = "auto"
    scope: QueryScope = "creator"

    @field_validator("exclude_video_ids", mode="before")
    @classmethod
    def _coerce_video_ids(cls, v: Any) -> list[str]:
        if not v:
            return []
        return [str(x).strip() for x in v if str(x).strip()]

    def canonical_fingerprint(
        self,
        *,
        resolved_source: str,
        data_version: str,
        metric_version: str,
        scope_identity: str,
        resolved_start: str | None,
        resolved_end: str | None,
    ) -> str:
        """Stable SHA256 fingerprint for exact numerical query caching."""
        payload = {
            "source": resolved_source,
            "data_version": data_version,
            "metric_version": metric_version,
            "scope_identity": scope_identity,
            "resolved_start": resolved_start,
            "resolved_end": resolved_end,
            "spec": self.model_dump(mode="json"),
        }
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()
