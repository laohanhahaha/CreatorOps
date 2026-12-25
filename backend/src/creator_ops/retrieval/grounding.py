"""Deterministic verification for explicit threshold premises, time boundaries, and inline refs."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from creator_ops.domain.eligibility import compare_metric
from creator_ops.platform_kb.types import PlatformCitation

_INLINE = re.compile(r"(?<![a-zA-Z0-9])P\d+-C\d+(?![a-zA-Z0-9])")
_DIGITS = "零一二三四五六七八九"
_NUM = re.compile(
    r"(?<![\d.])[零一二三四五六七八九十百千万两]+(?=分钟|(?:个|名|位)?粉|人|名|位|个|能|够|可以|达标|还差|[，。？！；、,?]|$)"
)


def _chinese(m: re.Match[str]) -> str:
    word = m.group().replace("两", "二")
    if not any(ch in word for ch in "十百千万"):
        return "".join(str(_DIGITS.index(ch)) for ch in word)
    value = part = current = 0
    for ch in word:
        if ch in _DIGITS:
            current = _DIGITS.index(ch)
        elif ch == "万":
            value += (part + current or 1) * 10000
            part = current = 0
        else:
            part += (current or 1) * {"十": 10, "百": 100, "千": 1000}[ch]
            current = 0
    return str(value + part + current)


def normalize(text: str) -> str:
    text = re.sub(r"[\s*_\x60]", "", text)
    text = re.sub(r"(?<=\d)[,，](?=\d{3}(?!\d))", "", text)
    text = re.sub(
        r"(?<![\d.])(\d{1,7})(?:\.(\d{1,4}))?万",
        lambda m: str(int(m[1]) * 10000 + int((m[2] or "").ljust(4, "0"))),
        text,
    )
    return _NUM.sub(_chinese, text)


def mentioned_refs(answer: str) -> list[str]:
    return list(dict.fromkeys(_INLINE.findall(answer)))


def follower_input(question: str) -> int | None:
    """Extract an explicit hypothetical total follower count from the user's question."""
    text = normalize(question)
    if re.search(
        r"(?:还?差|再|多|少|流失了|减了|增了|增加|减少|涨了?|掉了?|新增|流失|增加了|还需|增长|取关|下降|超过|不到|至少|最多|不足|满|不满|门槛(?:为|是)?|要求(?:是|为)?)\d+(?:名|位|个)?粉|增粉|涨粉|掉粉|新增|取关|粉丝增|粉丝少了|差了|下降|减少|增加|[0-9][~–至到-][0-9]",
        text,
    ):
        return None
    hits = set(re.findall(r"(?<![\d.])([0-9]{1,10})(?:个|名|位)?粉(?:丝)?", text))
    hits.update(
        re.findall(
            r"粉丝(?:数量|数)?(?:假设|按|只有|仅有|目前|现在|是|达|有|为|刚好|到|才|仅|还剩){0,4}([0-9]{1,10})(?![\d.天次条日周元个月])",
            text,
        )
    )
    return int(next(iter(hits))) if len(hits) == 1 else None


@dataclass(frozen=True, slots=True)
class Premise:
    subject: str
    value: int
    unit: str
    operator: str
    threshold: int

    @property
    def passed(self) -> bool:
        return compare_metric(self.value, self.operator, self.threshold)

    @property
    def gap(self) -> int | None:
        if self.unit != "人":
            return None
        return max(0, self.threshold + int(self.operator == ">") - self.value)

    def explain(self) -> str:
        status = "满足这一项" if self.passed else "不满足这一项"
        if self.unit == "分钟":
            return (
                f"距原定发布时间还剩 {self.value} 分钟，要求 {self.operator} {self.threshold} 分钟，"
                f"{status}。直接说明现在能否操作，不要将严格的时间边界换算为整数分钟缺口。"
            )
        if not self.passed:
            status += f"，还差 {self.gap} {self.unit}"
        return (
            f"按题设的{self.subject} {self.value} {self.unit}，要求 {self.operator} {self.threshold} {self.unit}，"
            f"{status}。应先回答这个条件，再区分当前账号，不推断其他条件。"
        )


def assess_followers(question: str, assessment: dict[str, Any]) -> Premise | None:
    value = follower_input(question)
    if value is None:
        return None
    for c in assessment.get("criteria") or []:
        if c.get("metric") == "follower_count" and c.get("op") in (">=", ">"):
            return Premise("粉丝数", value, "人", str(c["op"]), int(c["threshold"]))
    return None


def _deadline(refs: Iterable[PlatformCitation]) -> tuple[str, int] | None:
    rules: set[tuple[str, int]] = set()
    for c in refs:
        m = re.search(r"距原定发布时间\s*(超过|至少)\s*(\d+)\s*分钟", c.parent_content)
        if m:
            rules.add((">" if m[1] == "超过" else ">=", int(m[2])))
    return rules.pop() if len(rules) == 1 else None


def deadline_error(question: str, answer: str, refs: Iterable[PlatformCitation]) -> str | None:
    if not re.search("取消|修改|改时间|改期|撤销|撤回|改约|调整", question):
        return None
    rule = _deadline(refs)
    if (
        rule
        and rule[0] == ">"
        and re.search(
            rf"(?<!\d){rule[1]}分钟(?:及)?以上|(?:≥|>=|不少于|至少){rule[1]}分钟",
            normalize(answer),
        )
    ):
        return (
            f"请直接使用引用原文的严格条件，距原定发布时间须超过 {rule[1]} 分钟，恰好相等不满足。"
        )
    return None


def time_condition(question: str, refs: Iterable[PlatformCitation]) -> Premise | None:
    text = normalize(question)
    if not re.search("定时|预约|原定", text) or not re.search(
        "取消|修改|改时间|改期|撤销|撤回|改约|调整", text
    ):
        return None
    if re.search(r"\d+分钟?\d+秒|\d+小时\d+分钟|\d+分钟半", text):
        return None
    values = set(
        re.findall(r"(?:还剩|只剩|剩下|剩余|提前|还有|剩|倒计时|正好|刚好)(\d{1,5})分钟", text)
    )
    if len(values) != 1:
        return None
    rule = _deadline(refs)
    if rule:
        return Premise("距原定发布时间", int(next(iter(values))), "分钟", *rule)
    return None


_DENIED = r"(?:不能|无法|不允许|不可以)(?:自行|再)?(?:取消|修改|撤销|改期)"
_ALLOWED = r"(?<![不未])(?:可以|允许)(?:自行|立即)?(?:取消|修改|撤销|改期)"


def violation(p: Premise, answer: str, question: str) -> str | None:
    text = normalize(_INLINE.sub("", answer))
    heading_verdict = False
    if p.unit == "分钟":
        if p.operator == ">" and re.search(r"(?:还差|差距(?:为|是)?|差)\d+分钟", text):
            return "没有规定时间精度，不能给出整数分钟缺口。" + p.explain()
        heading = normalize(answer.strip().splitlines()[0]) if answer.strip() else ""
        if re.search(r"(?:超过|大于|少于|小于|[><])\d+分钟", heading):
            heading = ""
        if re.search(_DENIED if p.passed else _ALLOWED, heading):
            return "开头的判断与剩余时间冲突。" + p.explain()
        heading_verdict = bool(re.search(_ALLOWED if p.passed else _DENIED, heading))

    value = re.compile(rf"(?<![\d.]){p.value}(?![\d.])")
    parts = [s for s in re.split(r"[。！？?；\n]", _INLINE.sub("", answer)) if s.strip()]
    clauses = [normalize(s) for s in parts if value.search(normalize(s))]
    if not clauses:
        return "请明确写出题设的数值与判断。" + p.explain()
    if p.unit == "分钟":
        scenario = rf"(?<![\d.><])(?<!超过)(?<!少于)(?<!大于)(?<!小于){p.value}分钟(?:时|后)?[，,：:]?(?:现在|仍然|仍|已经|已)?"
        conflict = re.compile(scenario + (_DENIED if p.passed else _ALLOWED))
        if any(conflict.search(clause) for clause in clauses):
            return "正文判断与剩余时间冲突。" + p.explain()

    negative = r"未达|不达|不够|不足|还差[1-9]|差距为[1-9]|[不未]满足|[不未]符合|不可以|不能|不允许|无法|不支持|不行|不可|不具备|(?<!不)低于|没达到|不通过|不及|未超过|不超过|❌"
    positive = r"满足|达标|符合|足够|够了|可以|允许|能取消|能改|达到|通过|✅"

    def valid(clause: str) -> bool:
        primary = re.split(
            r"(?:但|不过|至于|而|[，,])(?:你|您|当前|实际|该账号|还需|仍需)", clause
        )[0]
        if not value.search(primary):
            return False
        if not p.passed:
            if re.search(
                r"(?:仍然|依然|也|就|已|完全)?(?<![未不没])(?:可以(?:修改|取消|撤销|开启)|已达标|已满足|满足门槛)",
                primary,
            ):
                return False
            return bool(
                re.search(negative, primary) or re.search(r"差\d+(?:个|名|位)?[人粉]", primary)
            )
        return bool(re.search(positive, primary)) and not re.search(negative, primary)

    if not heading_verdict and not any(valid(c) for c in clauses):
        first = normalize("。".join(parts[:2]))
        if not (value.search(first) and valid(first)):
            return "将题设数值和能否达标的判断写在同一句。" + p.explain()
    if (
        p.unit == "人"
        and not p.passed
        and re.search("还差|差多少|还需|缺多少", question)
        and not re.search(rf"(?<![\d.]){p.gap}(?![\d.])", text)
    ):
        return "请说明假设条件下的粉丝差额。" + p.explain()
    return None
