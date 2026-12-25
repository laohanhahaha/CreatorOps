"""Deterministic domain rules for comment commercial/refund red-line detection."""

from __future__ import annotations

_ESCALATION_KEYWORDS: tuple[str, ...] = (
    "退款",
    "退钱",
    "重复扣款",
    "发票",
    "增值税",
    "商用",
    "商业授权",
    "商业推广",
    "接私单",
    "接单",
    "商单",
    "商务合作",
    "报价",
    "档期",
)


def is_commercial_escalation_comment(comment: str) -> bool:
    """Detect payment, refund, licensing, invoice, or commercial sponsorship red lines."""
    lowered = comment.casefold()
    return any(kw in lowered for kw in _ESCALATION_KEYWORDS)
