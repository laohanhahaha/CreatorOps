"""Framework-independent deterministic business domain services."""

from .analytics import (
    compute_audience_retention,
    compute_content_strategy_insights,
    compute_conversion_funnel,
    compute_follower_trends,
    compute_similar_videos_comparison,
    compute_traffic_sources,
    compute_video_metrics,
)
from .comment_rules import is_commercial_escalation_comment
from .eligibility import (
    VALID_ELIGIBILITY_RULES,
    CriterionResult,
    EligibilityAssessment,
    SeriesMomentum,
    compare_metric,
    derive_user_role,
    evaluate_eligibility,
)

__all__ = [
    "VALID_ELIGIBILITY_RULES",
    "CriterionResult",
    "EligibilityAssessment",
    "SeriesMomentum",
    "compare_metric",
    "compute_audience_retention",
    "compute_content_strategy_insights",
    "compute_conversion_funnel",
    "compute_follower_trends",
    "compute_similar_videos_comparison",
    "compute_traffic_sources",
    "compute_video_metrics",
    "derive_user_role",
    "evaluate_eligibility",
    "is_commercial_escalation_comment",
]
