"""Ground explicit, aggregate period changes in the locally cited comparison evidence."""

from __future__ import annotations

import re
from typing import Any

# Prefer longer names. In particular, neither exposure nor a per-play rate is a play count.
_METRICS = {
    "follows_per_1000_plays": r"每?(?:千|1000)(?:次)?播(?:放)?(?:新增关注|涨粉|转粉)(?:数|效率)?|涨粉效率|转粉效率",
    "plays": r"(?<!有效)(?:总播放量|播放量|播放次数|播放总量)",
    "valid_plays": r"有效播放(?:量|次数)",
    "completion_rate": r"完播率",
    "like_rate": r"点赞率",
    "new_follows": r"(?<!每千次播放)(?:视频)?(?:关联)?新增关注(?:人次|数)?",
    "likes": r"点赞量|点赞数",
    "comments": r"评论量|评论数",
    "shares": r"分享次数|转发量",
    "shows": r"曝光量|曝光次数",
}
_METRIC = re.compile("|".join(f"(?P<{k}>{v})" for k, v in _METRICS.items()))
_DOWN = {"下降", "下滑", "下跌", "减少", "回落", "降低", "跌幅", "降幅"}
_WORD = r"上升|增长|上涨|提高|提升|增加|增幅|下降|下滑|下跌|减少|回落|降低|跌幅|降幅"
_CHANGE = re.compile(
    rf"(?P<direction>{_WORD})?(?:了|约为|约|为|达|[：:=]){{0,3}}"
    r"(?P<value>[+\-]?\d+(?:\.\d+)?)(?P<unit>%|个百分点|个基点|基点|pp)",
    re.I,
)
_RELATIVE = re.compile(r"环比|相对(?:变化|变动|增减|上期)?|变化率|较(?:上|前)期|变动幅度|变化幅度")
_TRAILING_DIRECTION = re.compile(
    rf"^[，,（(、]*(?:变动|变化)?方向[为是：:]*(?:小幅|大幅)?({_WORD})"
)
_HEADLINE = re.compile(
    rf"^#*(?:核心)?(?:结论|方向|相对变化)(?:[为是：:]|\s)*(?:方向[为是：:]*)?({_WORD})[（(]?"
)
_LOCAL_SCOPE = re.compile(
    r"假如|假设|如果|若按|并非|不是|目标|预计|预期|希望|假定|组内|分组|该视频|类目|分类|单品|单条|作品#?\d+|视频#?\d+|占比|贡献率|同比"
)
_SAMPLE = re.compile(
    r"(?:本期|当期|本周期|当前窗口)(?:样本|纳入|覆盖|包括|共计|共|有|作品数|视频数|为|合计){0,4}(\d+)条(?:样本)?(?:作品|视频)"
)
_REF = re.compile(r"(?<![A-Za-z0-9])(?:\[(E\d+)\]|(E\d+)(?![A-Za-z0-9]))")
_OTHER_TURN = re.compile(r"(?:上(?:一)?|前(?:一)?|之前的?)(?:轮|问|次提问|次回答)")
_EXCLUSION = re.compile(r"(?<!不)(?:剔除|去掉|排除|移除)(?!任何|项为无|项为空)")


def _mismatch(fragment: str, change: dict[str, Any]) -> bool:
    """Check directional changes, ignoring levels and unrelated sub-populations."""
    for match in _CHANGE.finditer(fragment):
        before = fragment[: match.start()]
        if _LOCAL_SCOPE.search(before) or re.search(
            "贡献|结构效应|剔除|中位数|日均|最高|最低", before
        ):
            return False
        direction, raw, unit = match.groups()
        if _RELATIVE.search(before) and (
            tail := _TRAILING_DIRECTION.match(fragment[match.end() :])
        ):
            if direction and (direction in _DOWN) != (tail[1] in _DOWN):
                return True
            direction = tail[1]
        if not direction and raw[0] not in "+-":
            continue
        # For long phrases require an explicit period marker or clear, local attribution.
        if (
            not _RELATIVE.search(before)
            and not re.fullmatch(
                r"(?:的|整体|总体|约|为|变化|变动|较上个周期|[（(：:=，,|]){0,6}", before
            )
            and not (direction and before.endswith(("，", ",", "（", "(")))
        ):
            continue
        if re.search(r"(?:升至|降至|达到|由|从|变为|增至|下降到)$", before):
            continue
        down = direction in _DOWN
        if direction and (raw.startswith("+") if down else raw.startswith("-")):
            return True
        value = -abs(float(raw)) if down else float(raw)
        field = "delta_pct" if unit == "%" else "delta_pp"
        if field == "delta_pp" and "相对" in before:
            return True
        expected = change.get(field)
        if expected is None:
            # A unit unsupported for this metric, or an undefined relative change (zero base).
            return field == "delta_pp" or field in change
        if unit.endswith("基点"):
            expected *= 100
        precision = min(len(raw.partition(".")[2]), 2)
        if abs(expected - value) > 0.5 * 10**-precision + 1e-7:
            return True
        # Check a second explicit assertion about the same metric, e.g. pp then relative %.
        if not _RELATIVE.search(fragment[match.end() :]):
            return False
    return False


def period_issues(
    text: str, evidence: dict[str, dict[str, Any]], selected: list[str], *, question: str = ""
) -> list[dict[str, str]]:
    """Do not infer a unique comparison from multiple inconsistent populations."""
    issues: dict[str, str] = {}
    asked = list(_METRIC.finditer(re.sub(r"\s+", "", question)))
    # A short headline may omit its subject. Link only the lead, only for an unambiguous
    # period question, and still require agreement among all cited comparisons.
    subject = (
        asked[0][0]
        if len(asked) == 1 and _RELATIVE.search(question) and not _LOCAL_SCOPE.search(question)
        else ""
    )
    for line_no, sentence in enumerate(re.split(r"[。；！？\n]", text.strip())):
        refs = {m[1] or m[2] for m in _REF.finditer(sentence)} or set(selected)
        summaries = [evidence[r].get("summary") or {} for r in refs if r in evidence]
        # Earlier answers have their own evidence namespaces. Never compare them to today's E1.
        if _OTHER_TURN.search(sentence):
            continue
        if _EXCLUSION.search(sentence) and any(s.get("excluded_video_ids") for s in summaries):
            # A within-period leave-one-out effect is different from a period-over-period change.
            summaries = [s for s in summaries if s.get("excluded_video_ids")]
        if not summaries:
            continue
        clean = re.sub(r"[\s*\x60]", "", _REF.sub("", sentence)).translate(
            str.maketrans("−＋％", "-+%")
        )
        sizes = {s["sample_videos"] for s in summaries if s.get("sample_videos") is not None}
        if (
            len(sizes) == 1
            and not _LOCAL_SCOPE.search(clean)
            and any(len(n) > 12 or int(n) not in sizes for n in _SAMPLE.findall(clean))
        ):
            issues["sample_size_mismatch"] = (
                "本期作品样本数与引用证据的 sample_videos 不一致，请核对筛选条件。"
            )
        if (
            subject
            and line_no < 3
            and not _METRIC.search(clean)
            and (head := _HEADLINE.match(clean))
        ):
            clean = subject + head[1] + clean[head.end() :]
        mentions = list(_METRIC.finditer(clean))
        for i, m in enumerate(mentions):
            metric = m.lastgroup
            if not metric or _LOCAL_SCOPE.search(
                re.split("[，,]", clean[max(0, m.start() - 18) : m.start()])[-1]
            ):
                continue
            end = mentions[i + 1].start() if i + 1 < len(mentions) else len(clean)
            claims = clean[m.end() : min(end, m.end() + 100)]
            changes = [
                (s.get("comparison") or {}).get("metric_changes", {}).get(metric) for s in summaries
            ]
            known = [v for v in changes if v]
            if not known or len({(v.get("delta_pct"), v.get("delta_pp")) for v in known}) != 1:
                continue
            if _mismatch(claims, known[0]):
                key = (
                    "follow_change_mismatch"
                    if metric == "follows_per_1000_plays"
                    else "period_change_mismatch"
                )
                issues[key] = (
                    f"{m[0]}的变化方向、幅度或单位与所引周期证据不符，请核对时间、样本和百分比口径。"
                )
    return [dict(rule=k, reason=v) for k, v in issues.items()]
