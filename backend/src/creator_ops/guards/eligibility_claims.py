"""Check explicitly stated eligibility figures against structured rule-engine output."""

from __future__ import annotations

import contextlib
import re
from typing import Any

from creator_ops.retrieval import assess_followers, normalize

_VIEWS = "rolling_30d_valid_views"
_FANS = "follower_count"
_UPLOADS = "rolling_30d_original_uploads"
_STRIKES = "active_high_violations_90d"
_METRICS = {"播放": _VIEWS, "粉丝": _FANS, "投稿": _UPLOADS, "原创作品": _UPLOADS, "违规": _STRIKES}
_METRIC = re.compile("|".join(_METRICS))
_QUANTITY = re.compile(
    r"(?<![\d./a-zA-Z])(-?\d+(?:\.\d+)?)(?![\d./%％])(?:个)?(次|人|名|位|粉丝?|条|部|天|日|项|元|小时|分钟|张|份)?"
)
_GAP = re.compile(r"还差|还缺|尚差|相差|差额|缺口|差距|还需(?:要)?|差(?=[:：为约(（]*$)")
_TARGET = re.compile(r"门槛|阈值|要求|至少|不低于|不少于|需达到|≥|>=|目标")
_ACTUAL = re.compile(r"当前|目前|现有|实际|已有|累计|合计|只有")
_UNIT_METRIC = {
    "人": _FANS,
    "名": _FANS,
    "位": _FANS,
    "粉": _FANS,
    "粉丝": _FANS,
    "条": _UPLOADS,
    "部": _UPLOADS,
    "次": _VIEWS,
}


def _field(prefix: str) -> str:
    markers = [
        (m.start(), name)
        for name, pattern in (("gap", _GAP), ("threshold", _TARGET), ("actual", _ACTUAL))
        for m in pattern.finditer(prefix)
    ]
    return max(markers)[1] if markers else "actual"


def _metric(before: str, after: str, unit: str, question: str) -> str | None:
    suffix = re.match(r"(?:有效|原创)?(播放|粉丝|投稿|原创作品|违规)", after)
    if suffix:
        return _METRICS[suffix[1]]
    metrics = _METRIC.findall(before)
    if metrics:
        return _METRICS[metrics[-1]]
    if unit in _UNIT_METRIC:
        return _UNIT_METRIC[unit]
    asked = set(_METRIC.findall(question))
    return _METRICS[asked.pop()] if len(asked) == 1 else None


def _valid_for_rule(
    question: str,
    answer: str,
    assessment: dict[str, Any],
    *,
    kb_allowed: set[float] | None = None,
) -> bool:
    criteria = {c["metric"]: c for c in assessment["criteria"]}
    premise = assess_followers(question, assessment)
    for passed, total in re.findall(r"(\d+)/(\d+)项", answer):
        if (int(passed), int(total)) != (assessment["passed_count"], assessment["total_count"]):
            return False
    # Explicit account wording ends the hypothetical context, even mid-sentence.
    actual_account = False
    is_version_row = bool(_VERSION_COMPARE_RE.search(answer))
    for clause in re.split(r"[，,、|]", answer):
        actual_account |= bool(re.search(r"当前账号|实际账号|现在账号|账号实际|你的账号", clause))
        window = re.search(r"(?:近|最近|过去|未来|接下来|后续)(\d+)(?:天|日)", clause)
        previous = 0
        for match in _QUANTITY.finditer(clause):
            raw, unit = match[1], match[2] or ""
            before = clause[previous : match.start()]
            after = clause[match.end() :]
            if unit in ("天", "日", "项") or re.match(r"^(?:年|月|号|版)", after):
                continue
            previous = match.end()
            field = _field(before)
            if not (
                _METRIC.search(before)
                or _GAP.search(before)
                or _TARGET.search(before)
                or (window and unit == "次")
                or _ACTUAL.search(before)
                or re.match(r"(?:有效)?播放|粉丝", after)
                or unit.startswith("粉")
            ):
                continue
            val_f = float(raw)
            if (
                kb_allowed
                and is_version_row
                and field != "gap"
                and val_f in kb_allowed
                and not re.search(r"当前账号|实际账号|你的账号|现有|目前|实际|已有", before)
            ):
                continue
            metric = _metric(before, after, unit, question)
            if not metric or metric not in criteria:
                if field == "gap":
                    return False
                continue
            row = criteria[metric]
            if unit and unit != row["unit"] and _UNIT_METRIC.get(unit) != metric:
                return False
            expected = row.get(field)
            days = row.get("window_days")
            if metric == _FANS and premise and not actual_account:
                if field == "gap":
                    expected = premise.gap
                elif field == "actual" and not _ACTUAL.search(before.replace("只有", "")):
                    expected = premise.value
            if (
                window
                and re.search(r"未来|接下来|后续", clause)
                and not re.search(r"过期|失效|移出|滚出", clause)
            ):
                return False
            if metric == _VIEWS and field == "actual":
                if re.search(r"过期|失效|移出|滚出", clause):
                    expected, days = assessment["expiring_views_next_3d"], 3
                elif window and window[1] == "7":
                    expected, days = assessment["views_last_7d"], 7
            if window and (not days or int(window[1]) != days):
                return False
            if field == "gap" and row.get("passed") and expected is None:
                expected = 0
            if expected is None or val_f != expected:
                return False
    return True


_HIST_VERSION_RE = re.compile(r"v1\b|旧版|原版|历史版本|原规则|调整前|旧规则|2025", re.I)
_VERSION_COMPARE_RE = re.compile(
    r"v1\b|v2\b|旧版|新版|历史版本|现行版本|版本(?:对比|变化|调整|升级)|(?:从|由).{0,12}(?:调整|提高|上调|降至|变为|改为)",
    re.I,
)


def _kb_grounded_numbers(cited: list[Any] | None) -> set[float]:
    nums: set[float] = set()
    if not cited:
        return nums
    for src in cited:
        text = normalize(f"{getattr(src, 'title', '')} {getattr(src, 'parent_content', '')}")
        for m in _QUANTITY.finditer(text):
            with contextlib.suppress(ValueError):
                nums.add(float(m[1]))
    return nums


def check_eligibility_claims(
    question: str,
    answer: str,
    rule_ids: set[str],
    assessments: list[dict[str, Any]],
    cited: list[Any] | None = None,
) -> str | None:
    """A value from another metric, time window or program cannot prove this claim."""
    selected = {a["rule_id"]: a for a in assessments if not rule_ids or a["rule_id"] in rule_ids}
    required = {"创作激励": "creator_incentive_", "商单": "brand_collab_"}
    requested = [prefix for term, prefix in required.items() if term in question]
    if len(requested) == 1 and not any(key.startswith(requested[0]) for key in selected):
        return "请按用户明确询问的项目核算资格，不能用其他项目的评估结果代替。"
    kb_nums = _kb_grounded_numbers(cited)
    # Also allow exact deltas between two cited KB threshold numbers during version comparison.
    kb_deltas = {abs(a - b) for a in kb_nums for b in kb_nums if a != b}
    kb_allowed = kb_nums | kb_deltas

    for sentence in re.split(r"[。！？；\n]", answer):
        named = [
            a
            for k, a in selected.items()
            if k in sentence or (a.get("program_name") and a["program_name"] in sentence)
        ]
        # Match explicit v1 / v2 shorthand when multiple versions exist in selected assessments
        if not named and len(selected) > 1:
            if re.search(r"\bv1\b|旧版|历史版本", sentence, re.I):
                named = [a for k, a in selected.items() if k.endswith("_v1")]
            elif re.search(r"\bv2\b|新版|现行", sentence, re.I):
                named = [a for k, a in selected.items() if k.endswith("_v2")]
        normalized = normalize(re.sub(r"\[?P\d+-C\d+\]?", "", sentence))
        # When comparing historical/current policy versions grounded in KB citations,
        # do not reject historical KB thresholds or version deltas as unverified current-account eligibility figures.
        if (
            kb_allowed
            and _VERSION_COMPARE_RE.search(sentence)
            and not re.search(r"当前账号|实际账号|你的账号|还差|缺口|差距", sentence)
        ):
            sent_nums = [float(m[1]) for m in _QUANTITY.finditer(normalized) if (m[2] or "") not in ("天", "日", "项")]
            if sent_nums and all(n in kb_allowed for n in sent_nums):
                continue
        if named:
            if not any(_valid_for_rule(question, normalized, a, kb_allowed=kb_allowed) for a in named):
                return "请逐项对照 evaluate_eligibility 返回的规则、指标、统计窗口、单位及 actual / threshold / gap，区分题设与真实账号。"
        elif selected and not any(
            _valid_for_rule(question, normalized, a, kb_allowed=kb_allowed)
            for a in selected.values()
        ):
            # If this sentence discusses historical v1 policy grounded in KB docs alongside current account check
            if kb_allowed and _HIST_VERSION_RE.search(sentence):
                sent_nums = [
                    float(m[1])
                    for m in _QUANTITY.finditer(normalized)
                    if (m[2] or "") not in ("天", "日", "项")
                ]
                if sent_nums and all(n in kb_allowed for n in sent_nums):
                    continue
            return "请逐项对照 evaluate_eligibility 返回的规则、指标、统计窗口、单位及 actual / threshold / gap，区分题设与真实账号。"
    return None
