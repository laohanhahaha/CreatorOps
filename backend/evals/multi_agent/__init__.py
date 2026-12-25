"""Multi-Agent Special Evaluation Suite (18 complexity/failure cases + 8 acceptance scenarios + 6-way ablation)."""

from .cases import ACCEPTANCE_SCENARIOS, MULTI_AGENT_EVAL_CASES, MultiAgentEvalCase
from .metrics import CaseEvalScore, SuiteEvalSummary, aggregate_suite_metrics

__all__ = [
    "ACCEPTANCE_SCENARIOS",
    "MULTI_AGENT_EVAL_CASES",
    "CaseEvalScore",
    "MultiAgentEvalCase",
    "SuiteEvalSummary",
    "aggregate_suite_metrics",
]
