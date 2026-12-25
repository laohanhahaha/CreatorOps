"""Typed domain models for the CreatorOps simulated video platform (M7)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any, Literal

SEED_VERSION = "creator_ops_platform_v1"
DEFAULT_ANCHOR_DATE = date(2026, 12, 18)
DEFAULT_WINDOW_DAYS = 90
DEFAULT_CREATOR_COUNT = 100
DEFAULT_VIDEO_COUNT = 3000
DEFAULT_RANDOM_SEED = 42

CreatorCategory = Literal[
    "ai_tech", "coding", "gaming", "lifestyle", "knowledge", "design", "finance"
]
CreatorTier = Literal["emerging", "growing", "established", "partner"]
ClientPlatform = Literal["web", "ios", "android", "desktop_win", "desktop_mac"]
AccountStatus = Literal["active", "restricted", "under_review"]
CoverStyle = Literal[
    "demo_screenshot",
    "face_reaction",
    "text_heavy",
    "minimal_diagram",
    "split_compare",
    "product_closeup",
]
TrafficChannel = Literal["recommend", "search", "following", "external", "other"]
WindowType = Literal["first_24h", "total_90d"]
ScenarioType = Literal[
    "ctr_drop",
    "traffic_collapse",
    "retention_hook_drop",
    "retention_mid_drop",
    "follower_churn_spike",
    "eligibility_near_miss",
    "eligibility_violation_blocked",
    "eligibility_unverified",
    "viral_outlier",
    "search_evergreen",
    "schedule_drop_offpeak",
    "healthy_control",
]

ALL_CATEGORIES: tuple[CreatorCategory, ...] = (
    "ai_tech",
    "coding",
    "gaming",
    "lifestyle",
    "knowledge",
    "design",
    "finance",
)
ALL_CHANNELS: tuple[TrafficChannel, ...] = (
    "recommend",
    "search",
    "following",
    "external",
    "other",
)
ALL_COVER_STYLES: tuple[CoverStyle, ...] = (
    "demo_screenshot",
    "face_reaction",
    "text_heavy",
    "minimal_diagram",
    "split_compare",
    "product_closeup",
)
ALL_CLIENT_PLATFORMS: tuple[ClientPlatform, ...] = (
    "web",
    "ios",
    "android",
    "desktop_win",
    "desktop_mac",
)
CLIENT_VERSIONS: dict[ClientPlatform, tuple[str, ...]] = {
    "web": ("4.12.0", "4.11.4", "4.10.0"),
    "ios": ("4.12.1", "4.11.0", "4.9.8"),
    "android": ("4.12.0", "4.10.2", "4.9.5"),
    "desktop_win": ("3.28.1", "3.27.0"),
    "desktop_mac": ("3.28.1", "3.27.0"),
}


@dataclass(frozen=True, slots=True)
class EligibilityCriterion:
    """Single deterministic rule condition evaluated in M9."""

    metric: str
    op: Literal[">=", "<=", ">", "<", "==", "!="]
    threshold: int | float | bool | str
    label: str
    window_days: int | None = None
    unit: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class EligibilityRule:
    """Versioned platform growth/feature eligibility rule."""

    rule_id: str
    program_name: str
    version: str
    status: Literal["current", "superseded"]
    effective_from: str
    effective_to: str | None
    description: str
    criteria: tuple[EligibilityCriterion, ...]
    policy_doc_ref: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "program_name": self.program_name,
            "version": self.version,
            "status": self.status,
            "effective_from": self.effective_from,
            "effective_to": self.effective_to,
            "description": self.description,
            "criteria": [c.to_dict() for c in self.criteria],
            "policy_doc_ref": self.policy_doc_ref,
        }


@dataclass(frozen=True, slots=True)
class SeedResult:
    """Summary returned after seeding the simulated platform dataset."""

    seeded: bool
    skipped_existing: bool
    seed_version: str
    anchor_date: str
    window_days: int
    random_seed: int
    creators: int
    videos: int
    video_daily_rows: int
    creator_daily_rows: int
    traffic_source_rows: int
    retention_rows: int
    audience_segment_rows: int
    account_event_rows: int
    rule_rows: int
    scenario_rows: int
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ReconciliationReport:
    """Results of deterministic accounting & data-integrity checks."""

    ok: bool
    checks: dict[str, bool]
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
