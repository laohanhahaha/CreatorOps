"""Check requested fields in retrieved excerpts. No intent classification or tool selection."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from .types import PlatformCitation

# Require an actual value in the requested unit. A different limit on the same page
# (e.g. pinned comments vs blocked words) does not substantiate the question.
_FIELDS = (
    (
        r"百分之几|多少[%％]|置信度|几个点|几成",
        r"\d+(?:\.\d+)?[%％]|百分之[一二三四五六七八九十百]+",
        "百分比",
    ),
    (
        r"(?:多少|几|上限|大小)\s*(?:[kmgt]b|兆|吉)|文件大小",
        r"\d+(?:\.\d+)?\s*(?:[kmgt]b|兆|吉)",
        "文件大小",
    ),
    (r"多少钱|(?:多少|几)\s*(?:块|元)|单价|最低提现金额", r"\d+(?:\.\d+)?\s*(?:元|块)", "金额"),
    (r"(?:几|多少)号|每月.{0,5}哪天", r"\d+\s*(?:日|号)", "日期"),
    (
        r"多久|多长时间|(?:几|多少)(?:个)?(?:自然日|工作日|天|分钟|小时|秒|周|个月)",
        r"\d+\s*(?:个)?(?:自然日|工作日|天|分钟|小时|秒|周|个月)|次日|当天|立即|实时|随时",
        "时限",
    ),
    (r"(?:多少|几)(?:个)?粉|粉丝.{0,6}(?:门槛|多少人)", r"[\d,]+万?\s*(?:人|粉)", "粉丝数量"),
    (
        r"(?:几|多少)\s*(?:个|次|名|条|张|人|套|份|位|部|段|篇|封|台|种)|数量上限",
        r"[\d,]+万?\s*(?:个|次|名|条|张|人|套|份|位|部|段|篇|封|台|种)|不限数量",
        "数量",
    ),
)
# Normalize synonyms at the field level, including cases where unrelated numeric
# constraints coexist in a single article. More specific fields take precedence.
_SUBJECTS = (
    r"置信度|显著性",
    r"屏蔽词|关键词|违禁词|敏感词",
    r"附件|截图|证明材料",
    r"邀请链接|邀请函|邀请有效期",
    r"每千|千次|单价|千播",
    r"置顶",
    r"协作者|协作人",
    r"定时|预约",
    r"提现",
    r"账单|出账",
    r"改标题|更换标题",
    r"替换|换源文件|更换成片",
    r"复审|快速审核",
    r"封面",
    r"字幕",
    r"原创投稿|原创作品",
)


@dataclass(frozen=True, slots=True)
class Gap:
    question: str
    field: str

    def focus(self) -> str:
        return self.question.strip("？? ") + " " + self.field


def _overlap(part: str, text: str) -> bool:
    # Only require topical overlap for multi-part inputs. For colloquial single
    # questions rely on the cross-encoder for semantics, not a lexical threshold.
    return any(
        token[i : i + 2] in text
        for token in re.findall(r"[\w]+", part)
        for i in range(len(token) - 1)
    )


def specific_field_gap(question: str, texts: Sequence[str]) -> str | None:
    """Keep neighboring thresholds and review times from satisfying a different field."""
    checks = []
    if re.search(r"保证金|押金", question) and re.search(r"金额|多少钱|多少元|几元|交多少|缴纳多少", question):
        checks.append(("保证金金额", r"保证金|押金", r"\d[\d,.]*\s*(?:元|块)|免缴|无需缴|不收取"))
    if re.search(r"冷却|(?:等待|等多久).{0,14}(?:重提|重新提交|再次提交)", question) and re.search(
        r"多久|多长时间|(?:几|多少)\s*个?\s*(?:小时|分钟|天|日)", question
    ):
        checks.append((
            "重新提交的等待时长", r"冷却|等待|间隔|再(?:次)?提交|重新提交|重提",
            r"\d+\s*个?\s*(?:小时|分钟|天|日)(?:后|内|冷却|间隔|才)|(?:需等|等待|冷却|间隔).{0,5}\d+\s*个?\s*(?:小时|分钟|天|日)|立即|无需等待|无冷却期",
        ))
    for label, subject, value in checks:
        if not any(
            re.search(subject, clause) and re.search(value, clause)
            for text in texts
            for clause in re.split(r"[。；;，\n]|(?<!\d),|,(?!\d)", text)
        ):
            return label
    return None


def evidence_gaps(query: str, citations: Sequence[PlatformCitation]) -> list[Gap]:
    parts = [p.strip() for p in re.split(r"[？?；;]+", query) if p.strip()]
    gaps = []
    for part in parts:
        texts = [
            c.parent_content
            for c in citations
            if len(parts) == 1 or _overlap(part, c.doc_title + c.parent_content)
        ]
        if missing := specific_field_gap(part, texts):
            gaps.append(Gap(part, missing))
            continue
        spec = next(
            ((value, label) for ask, value, label in _FIELDS if re.search(ask, part, re.I)), None
        )
        if spec is None:
            if not texts:
                gaps.append(Gap(part, "相关原文"))
            continue
        value, label = spec
        subject = next((s for s in _SUBJECTS if re.search(s, part)), None)
        if label == "粉丝数量":
            subject = "粉丝"
        if not any(
            re.search(value, clause, re.I) and (not subject or re.search(subject, clause))
            for text in texts
            for clause in re.split(r"[。；\n]", text)
        ):
            gaps.append(Gap(part, label))
    return gaps
