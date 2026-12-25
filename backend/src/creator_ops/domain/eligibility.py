"""Deterministic eligibility evaluation and rolling-window gap analysis domain engine."""

from __future__ import annotations

import operator
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from typing import Any

from creator_ops.platform import PlatformRepository

_OPS: dict[str, Any] = {
    ">=": operator.ge,
    "<=": operator.le,
    ">": operator.gt,
    "<": operator.lt,
    "==": operator.eq,
    "!=": operator.ne,
}

VALID_ELIGIBILITY_RULES: tuple[str, ...] = (
    "creator_incentive_v2",
    "creator_incentive_v1",
    "brand_collab_v1",
    "scheduled_publish_v1",
    "custom_cover_v1",
)


def compare_metric(actual: Any, op: str, threshold: Any) -> bool:
    return bool(_OPS.get(op, operator.eq)(actual, threshold))


def derive_user_role(profile: dict[str, Any]) -> str:
    """Derive trusted hierarchical KB `user_role` from authenticated creator record."""
    if profile.get("tier") == "partner" and profile.get("is_incentive_enabled"):
        return "partner"
    if profile.get("is_incentive_enabled"):
        return "incentive_enabled"
    if profile.get("is_real_name_verified"):
        return "verified_creator"
    return "creator"


@dataclass(frozen=True, slots=True)
class CriterionResult:
    """Single evaluated criterion comparing live SQL metric against policy threshold."""

    metric: str
    label: str
    op: str
    threshold: int | float | bool | str
    actual: int | float | bool | str
    passed: bool
    gap: int | float | None
    unit: str
    window_days: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class SeriesMomentum:
    """Recent series/topic performance inside the creator's own catalog."""

    series_name: str
    topic_cluster: str
    video_count: int
    views_last_30d: int
    views_last_7d: int
    avg_ctr_24h: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class EligibilityAssessment:
    """Full deterministic eligibility assessment + rolling-window forecast."""

    creator_id: str
    creator_name: str
    rule_id: str
    program_name: str
    version: str
    rule_status: str
    policy_doc_ref: str
    as_of_date: str
    window_start_30d: str
    window_end_30d: str
    overall_eligible: bool
    passed_count: int
    total_count: int
    criteria: tuple[CriterionResult, ...]
    views_last_7d: int
    avg_daily_views_7d: float
    expiring_views_next_3d: int
    views_shortfall: int | None
    estimated_days_to_target: int | None
    top_series: tuple[SeriesMomentum, ...] = ()
    active_blockers: tuple[str, ...] = ()
    markdown_table: str = ""
    extra_verified_numbers: tuple[int, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "creator_id": self.creator_id,
            "creator_name": self.creator_name,
            "rule_id": self.rule_id,
            "program_name": self.program_name,
            "version": self.version,
            "rule_status": self.rule_status,
            "policy_doc_ref": self.policy_doc_ref,
            "as_of_date": self.as_of_date,
            "window_start_30d": self.window_start_30d,
            "window_end_30d": self.window_end_30d,
            "overall_eligible": self.overall_eligible,
            "passed_count": self.passed_count,
            "total_count": self.total_count,
            "criteria": [c.to_dict() for c in self.criteria],
            "views_last_7d": self.views_last_7d,
            "avg_daily_views_7d": self.avg_daily_views_7d,
            "expiring_views_next_3d": self.expiring_views_next_3d,
            "views_shortfall": self.views_shortfall,
            "estimated_days_to_target": self.estimated_days_to_target,
            "top_series": [s.to_dict() for s in self.top_series],
            "active_blockers": list(self.active_blockers),
            "markdown_table": self.markdown_table,
        }

    def verified_integers(self) -> set[int]:
        nums: set[int] = {
            self.passed_count,
            self.total_count,
            self.views_last_7d,
            self.expiring_views_next_3d,
            round(self.avg_daily_views_7d),
            *self.extra_verified_numbers,
        }
        if self.views_shortfall is not None:
            nums.add(self.views_shortfall)
        if self.estimated_days_to_target is not None:
            nums.add(self.estimated_days_to_target)
        for c in self.criteria:
            if isinstance(c.actual, int) and not isinstance(c.actual, bool):
                nums.add(c.actual)
            if isinstance(c.threshold, int) and not isinstance(c.threshold, bool):
                nums.add(c.threshold)
            if isinstance(c.gap, int):
                nums.add(abs(c.gap))
        for s in self.top_series:
            nums.add(s.views_last_30d)
            nums.add(s.views_last_7d)
            nums.add(s.video_count)
        return nums


def _fmt_value(val: int | float | bool | str, unit: str) -> str:
    if isinstance(val, bool):
        return "已完成" if val else "未完成"
    if isinstance(val, int):
        return f"{val:,}{unit}" if unit else f"{val:,}"
    if isinstance(val, float):
        return f"{val:,.2f}{unit}"
    if val == "active":
        return "正常"
    if val == "restricted":
        return "受限"
    return str(val)


def _fmt_requirement(op: str, threshold: int | float | bool | str, unit: str) -> str:
    if isinstance(threshold, bool):
        return "已完成" if threshold else "未完成"
    if isinstance(threshold, int) and op == "==" and threshold == 0:
        return "0"
    if isinstance(threshold, str):
        return "正常" if threshold == "active" else threshold
    return f"{op}{_fmt_value(threshold, '')}" if not unit else f"{op}{threshold:,}{unit}"


def _fetch_top_series(
    repo: PlatformRepository,
    creator_id: str,
    window_start_30d: str,
    window_end_30d: str,
    *,
    limit: int = 3,
) -> tuple[SeriesMomentum, ...]:
    start_7d = (date.fromisoformat(window_end_30d) - timedelta(days=6)).isoformat()
    rows = repo.conn.execute(
        """
        SELECT v.series_name,
               v.topic_cluster,
               COUNT(DISTINCT v.video_id) AS video_count,
               COALESCE(SUM(d.views), 0) AS views_30d,
               COALESCE(SUM(CASE WHEN d.metric_date >= ? THEN d.views ELSE 0 END), 0) AS views_7d,
               AVG(COALESCE(s.ctr, 0.0)) AS avg_ctr_24h
        FROM platform_videos v
        JOIN video_daily_metrics d ON d.video_id = v.video_id
        LEFT JOIN video_snapshots_24h s ON s.video_id = v.video_id
        WHERE v.creator_id = ?
          AND v.is_original = 1
          AND v.visibility = 'public'
          AND d.metric_date BETWEEN ? AND ?
        GROUP BY v.series_name, v.topic_cluster
        ORDER BY views_7d DESC, views_30d DESC
        LIMIT ?
        """,
        (start_7d, creator_id, window_start_30d, window_end_30d, limit),
    ).fetchall()
    return tuple(
        SeriesMomentum(
            series_name=str(r["series_name"] or r["topic_cluster"]),
            topic_cluster=str(r["topic_cluster"]),
            video_count=int(r["video_count"]),
            views_last_30d=int(r["views_30d"]),
            views_last_7d=int(r["views_7d"]),
            avg_ctr_24h=round(float(r["avg_ctr_24h"] or 0.0), 4),
        )
        for r in rows
    )


def evaluate_eligibility(
    repo: PlatformRepository,
    creator_id: str,
    *,
    rule_id: str = "creator_incentive_v2",
    as_of_date: str | None = None,
) -> EligibilityAssessment:
    """Evaluate a creator against a stored platform eligibility rule deterministically."""
    profile = repo.get_creator_profile(creator_id)
    if profile is None:
        raise KeyError(f"Creator '{creator_id}' not found.")

    all_rules = repo.list_eligibility_rules(status=None)
    rule = next((r for r in all_rules if r["rule_id"] == rule_id), None)
    if rule is None:
        raise KeyError(f"Eligibility rule '{rule_id}' not found.")

    end_iso = as_of_date or repo.get_anchor_date()
    rolling = repo.get_creator_rolling_stats(creator_id, window_days=30, as_of_date=end_iso)

    metrics: dict[str, int | float | bool | str] = {
        "follower_count": int(profile["follower_count"]),
        "rolling_30d_valid_views": int(rolling["rolling_valid_views"]),
        "rolling_30d_original_uploads": int(rolling["original_uploads"]),
        "is_real_name_verified": bool(profile["is_real_name_verified"]),
        "active_high_violations_90d": int(rolling["active_high_violations_90d"]),
        "account_status": str(profile["account_status"]),
    }

    evaluated: list[CriterionResult] = []
    blockers: list[str] = []
    views_shortfall: int | None = None

    for crit in rule["criteria"]:
        metric_name = str(crit["metric"])
        op_str = str(crit["op"])
        threshold = crit["threshold"]
        label = str(crit["label"])
        unit = str(crit.get("unit") or "")
        w_days = crit.get("window_days")
        actual = metrics.get(metric_name)
        if actual is None:
            passed = False
            gap: int | float | None = None
            blockers.append(f"{label}（缺少指标 {metric_name}）")
        else:
            passed = compare_metric(actual, op_str, threshold)
            if (
                not passed
                and isinstance(actual, int)
                and not isinstance(actual, bool)
                and isinstance(threshold, int)
                and not isinstance(threshold, bool)
            ):
                if op_str in (">=", ">"):
                    gap = threshold - actual
                    if metric_name == "rolling_30d_valid_views":
                        views_shortfall = gap
                elif op_str in ("<=", "<", "=="):
                    gap = actual - threshold
                else:
                    gap = None
            else:
                gap = None
            if not passed:
                if (
                    op_str == "=="
                    and isinstance(threshold, int)
                    and threshold == 0
                    and gap is not None
                ):
                    blockers.append(f"{label}存在 {actual:,}{unit}（要求 0{unit}）")
                elif gap is not None and gap > 0:
                    blockers.append(f"{label}差 {gap:,}{unit}")
                else:
                    blockers.append(f"{label}未满足（当前：{_fmt_value(actual, unit)}）")

        evaluated.append(
            CriterionResult(
                metric=metric_name,
                label=label,
                op=op_str,
                threshold=threshold,
                actual=actual if actual is not None else "unknown",
                passed=passed,
                gap=gap,
                unit=unit,
                window_days=int(w_days) if w_days is not None else None,
            )
        )

    passed_count = sum(1 for c in evaluated if c.passed)
    total_count = len(evaluated)
    overall = passed_count == total_count

    views_7d = int(rolling["views_last_7d"])
    avg_daily_7d = round(views_7d / 7.0, 1)
    expiring_3d = int(rolling["expiring_views_next_3d"])
    est_days: int | None = None
    if views_shortfall is not None and views_shortfall > 0 and avg_daily_7d > 0:
        est_days = max(1, int((views_shortfall + avg_daily_7d - 1) // avg_daily_7d))

    top_series = _fetch_top_series(
        repo,
        creator_id,
        str(rolling["window_start"]),
        str(rolling["window_end"]),
        limit=3,
    )

    md_lines = [
        "| 开通条件 | 要求 | 当前数据 | 状态 |",
        "|---|---:|---:|:---:|",
    ]
    for c in evaluated:
        status_icon = "✅" if c.passed else "❌"
        md_lines.append(
            f"| {c.label} | {_fmt_requirement(c.op, c.threshold, c.unit)} | "
            f"{_fmt_value(c.actual, c.unit)} | {status_icon} |"
        )

    return EligibilityAssessment(
        creator_id=creator_id,
        creator_name=str(profile["display_name"]),
        rule_id=str(rule["rule_id"]),
        program_name=str(rule["program_name"]),
        version=str(rule["version"]),
        rule_status=str(rule["status"]),
        policy_doc_ref=str(rule.get("policy_doc_ref") or ""),
        as_of_date=end_iso,
        window_start_30d=str(rolling["window_start"]),
        window_end_30d=str(rolling["window_end"]),
        overall_eligible=overall,
        passed_count=passed_count,
        total_count=total_count,
        criteria=tuple(evaluated),
        views_last_7d=views_7d,
        avg_daily_views_7d=avg_daily_7d,
        expiring_views_next_3d=expiring_3d,
        views_shortfall=views_shortfall,
        estimated_days_to_target=est_days,
        top_series=top_series,
        active_blockers=tuple(blockers),
        markdown_table="\n".join(md_lines),
        extra_verified_numbers=(
            int(profile["follower_count"]),
            int(rolling["rolling_valid_views"]),
        ),
    )
