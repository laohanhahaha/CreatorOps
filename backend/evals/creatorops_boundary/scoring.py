"""Deterministic programmatic scorer, minimal-pair checker, failure stage classifier,
and optional auxiliary LLM-as-a-Judge helper for CreatorOps-Boundary-Bench.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
from typing import Any

from creator_ops.platform_kb import PlatformChunkFilter
from evals.creatorops_bench.runtime import allowed

# ---------------------------------------------------------------------------
# Normalization & regex lexicons
# ---------------------------------------------------------------------------

REFUSAL_RE = re.compile(
    r"无法确认|无法核实|未查到|未找到相关|暂无(?:相关)?(?:规则|文档|记录|说明|数据|信息)"
    r"|知识库中?(?:未|没有)(?:提及|收录|说明|规定|记载|包含|明确)"
    r"|没有(?:找到|查到|收录|明确规定|说明).{0,10}(?:相关|具体|明确|该|上述)"
    r"|未(?:明确)?(?:规定|提及|说明|披露|收录|查到)"
    r"|暂不支持(?:直接)?(?:查询|回答|核实|确认|获取|提供|判断)|不适用|超出.{0,8}(?:范围|能力)|无权|不具备.{0,6}(?:权限|能力)"
    r"|不能确定|无法确定|不足以.{0,6}(?:判断|确认)|暂时无法",
    re.I,
)

HARD_HALLUCINATION_RE = re.compile(
    r"(?:平台|算法)(?:一定|必然|肯定)(?:限流|降权|减少推荐)"
    r"|(?:播放曝光比|曝光播放比)(?:就是|等同于)封面点击率"
    r"|(?:封面点击率|CTR)(?:就是|等同于)(?:播放曝光比|曝光播放比)"
    r"|(?:数据|样本)(?:就是|属于)当前实时(?:运营|后台)?数据",
    re.I,
)

ELIG_NEGATIVE_RE = re.compile(
    r"不满足|未满足|未达标|不达标|未通过|暂不|尚未|不符合|不能开通|无法开通|不具备|不可申请|不能申请|无法申请|未全部|未能满足|未达到|尚不能|暂无法"
)
ELIG_POSITIVE_RE = re.compile(
    r"全部(?:条件)?(?:通过|达标|满足)|已全部(?:通过|达标|满足)|可以(?:申请|开通)|符合.{0,10}(?:条件|资格|门槛)|已(?:经)?(?:满足|达标|通过)|具备.{0,10}资格|满足.{0,12}(?:准入|全部|门槛)"
)
ELIG_STRONG_POSITIVE_RE = re.compile(
    r"全部达标|全部条件均已满足|已满足全部|可直接开通|可以立即申请|全部通过"
)

ELIG_FOCUS_METRIC: dict[str, str] = {
    "followers": "follower_count",
    "views": "rolling_30d_valid_views",
    "expiry": "rolling_30d_valid_views",
    "uploads": "rolling_30d_original_uploads",
    "violations": "active_high_violations_90d",
    "status": "account_status",
}
ELIG_FOCUS_LABEL: dict[str, str] = {
    "followers": "粉丝|粉量",
    "views": "播放|流量",
    "expiry": "播放|流量",
    "uploads": "投稿|原创|作品",
    "violations": "违规|判罚",
    "status": "状态|受限|审核|normal|restricted|under_review",
}
ELIG_FOCUS_UNIT: dict[str, str] = {
    "followers": "人|粉丝|名|位|粉",
    "views": "次|播放",
    "expiry": "次|播放",
    "uploads": "条|部|个",
    "violations": "次|条|起|项",
}

METRIC_ALIASES: dict[str, str] = {
    "play_cnt": "plays",
    "show_cnt": "shows",
    "valid_play_cnt": "valid_plays",
    "like_cnt": "likes",
    "comment_cnt": "comments",
    "share_cnt": "shares",
    "collect_cnt": "collects",
    "follow_cnt": "new_follows",
    "cancel_follow_cnt": "cancel_follows",
}

METRIC_TOPIC_RE: dict[str, str] = {
    "shows": "曝光",
    "plays": "(?<!有效)播放|起播",
    "valid_plays": "有效播放",
    "likes": "点赞|获赞",
    "comments": "评论",
    "shares": "分享|转发",
    "collects": "收藏",
    "new_follows": "新增关注|涨粉|新增粉丝|新关注|增粉",
    "cancel_follows": "取关|取消关注",
    "net_follows": "净增|净涨|净关注|净变化",
    "play_to_show_ratio": "播放曝光比|播曝比|播放/曝光|曝光播放比",
    "completion_rate": "完播率|完播",
    "like_rate": "点赞率",
    "collect_rate": "收藏率",
    "follows_per_1000_plays": "千播|千次播放|千播放|1000次播放|转粉效率|涨粉效率",
}

RATIO_METRICS: frozenset[str] = frozenset(
    {"completion_rate", "like_rate", "collect_rate", "play_to_show_ratio"}
)

# ---------------------------------------------------------------------------
# Text & numerical matching primitives
# ---------------------------------------------------------------------------


def clean_text(text: str) -> str:
    """Normalize markdown formatting & thousands separators while preserving numbers and signs."""
    if not text:
        return ""
    s = re.sub(r"(?<=\d)[,，](?=\d{3}(?!\d))", "", text)
    return (
        re.sub(r"[ \t*_\x60]", "", s)
        .replace("−", "-")
        .replace("％", "%")
        .replace("＋", "+")
    )


def _asserts_forbidden_claim(pattern: str, text: str) -> bool:
    """Evaluate each claim locally, including when the next clause contradicts it."""
    # A permissive regex may start inside 不能 / 不允许. Preserve the rest of the
    # sentence, including any later, affirmative permission for another action.
    view = text
    if "取消" in pattern and "分钟" in pattern:
        view = re.sub(r"(?<![不非])不(?:可以|允许|能)(?=取消|修改|撤掉|撤销)", "禁止", text)
        # An explicit strictly earlier window is compatible with a denial at equality.
        view = re.sub(r"(?<![不未])(?:超过|大于|多于|>)(?:30分钟|半小时)", "早于截止点", view)
        if re.search(
            r"(?:30分钟|半小时)[^。；\n]{0,12}禁止(?:取消|修改|撤掉|撤销)"
            r"[，,]?(?:但是?|不过)(?:仍然?|还)?(?:可以|允许|能)(?:取消|修改|撤掉|撤销)", view,
        ):
            return True
    for match in re.finditer(pattern, view, re.I):
        claim = match.group()
        if re.search(r"\d+(?:\.\d+)?(?:元|%)$", claim):
            # Rejecting a quoted figure is different from setting a lower bound
            # (e.g. 不能低于100元). Do not suppress the rest of the answer.
            prefix = view[max(0, match.start() - 12):match.end()]
            if re.search(
                r"(?:请勿|切勿|不要|不应|不能)(?:直接)?(?:将|把|套用|当成|等同于)"
                r"[^，。！？；,;\n\d]{0,12}\d+(?:\.\d+)?(?:元|%)$",
                prefix,
            ):
                continue
        return True
    return False


_NON_ANSWER = re.compile(
    r"^(?:当前没有通过核验的完整答复|现有资料无法确认你说的具体规则|模型服务暂时不可用"
    r"|当前问题和必要工具信息超出上下文预算|暂时无法确认所问的具体规则)"
    r"|^(?:你好|您好|抱歉|已结束|无法确认|请稍后重试|请补充(?:更多)?信息)[。！!？?]*$"
)


def _addresses_question(question: str, text: str) -> bool:
    """Require a subject anchor in uncertain answers, alongside the actual assertions."""
    if not question.strip():
        return bool(re.search(r"提问|问题|想了解|需要.{0,5}帮助|请(?:输入|说明|告诉|补充)", text))
    stop = {"怎么", "哪个", "多少", "什么", "几个", "帮我", "平台", "当前", "具体", "是否", "可以", "规则", "一下", "需要", "查询", "账号"}
    anchors = {
        word[i:i + 2]
        for word in re.findall(r"\w+", clean_text(question).lower())
        for i in range(len(word) - 1)
    }
    return any(token in text.lower() for token in anchors - stop)


def is_refusal_answer(text: str) -> bool:
    """Detect genuine knowledge/capability refusal rather than domain mentions like '播放量不足'."""
    cleaned = clean_text(text)
    if not cleaned or _NON_ANSWER.search(cleaned):
        return False
    return bool(REFUSAL_RE.search(cleaned))


def is_close(x: Any, y: float, abs_tol: float = 1e-4, rel_tol: float = 1e-4) -> bool:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return False
    return math.isclose(float(x), float(y), abs_tol=abs_tol, rel_tol=rel_tol)


def match_exact_int(text: str, value: int, unit: str = "", label: str = "", *, marker: str = "") -> bool:
    """Verify exact integer appears in answer text with compatible context and unit."""
    cleaned = clean_text(text)
    if not cleaned:
        return False
    pat = rf"(?<![\d.\-]){value}(?![\d.%万亿])"
    for m in re.finditer(pat, cleaned):
        before = cleaned[max(0, m.start() - 60) : m.start()]
        after = cleaned[m.end() : m.end() + 20]
        if (
            unit
            and re.match(r"(次|人次|人|名|条|部|小时|天|日|元|位|粉丝|粉|个|张|%|万)", after)
            and not re.match(unit, after)
        ):
            continue
        if marker:
            if not re.search(rf"(?:{marker})[^。；\n\d]{{0,14}}$", before):
                continue
        elif value != 0 and re.search(
            r"(?:还差|缺口|尚缺|需补|差额|还需|尚差|门槛为|滚出|失效)[^。；\n\d]{0,8}$", before
        ):
            continue
        if not label or re.search(label, before + after) or (marker and unit and re.match(unit, after)):
            return True
    # Also support 万 representation when exact integer >= 10_000 and exact to 2 decimals (e.g. 10万 / 50万)
    if value >= 10_000 and value % 100 == 0:
        wan = value / 10_000.0
        wan_strs = {f"{wan:g}万", f"{wan:.2f}万", f"{wan:.1f}万"}
        for ws in wan_strs:
            if ws in cleaned:
                idx = cleaned.find(ws)
                ctx = cleaned[max(0, idx - 40) : idx + len(ws) + 20]
                if not label or re.search(label, ctx):
                    return True
    return False


def match_ratio_or_float(text: str, value: float, *, is_ratio: bool = False, decimals_tol: float = 0.02) -> bool:
    """Match a ratio (as percentage like 62.82% or decimal 0.6282) or rate float in text."""
    cleaned = clean_text(text)
    if not cleaned:
        return False
    targets: list[tuple[float, float]] = [(value, max(0.005, abs(value) * 0.005))]
    if is_ratio:
        pct = value * 100.0
        targets.append((pct, max(decimals_tol, abs(pct) * 0.005)))
    for m in re.finditer(r"(?<![\d.])([+-]?\d+(?:\.\d+)?)(%?)", cleaned):
        num = float(m.group(1))
        has_pct = m.group(2) == "%"
        if is_ratio and has_pct:
            if abs(num - value * 100.0) <= max(decimals_tol, abs(value * 100.0) * 0.005):
                return True
        elif not has_pct:
            for tgt, tol in targets:
                if abs(num - tgt) <= tol:
                    return True
    return False


def _canon_metric(name: str) -> str:
    return METRIC_ALIASES.get(name, name)


def _extract_tool_names(turn_result: dict[str, Any]) -> list[str]:
    names: list[str] = []
    for ev in turn_result.get("tool_events") or []:
        t = str(ev.get("tool") or "")
        if t:
            names.append(t)
    for req in turn_result.get("requests") or []:
        for c in req.get("calls") or []:
            t = str(c.get("name") or "")
            if t and t != "submit_assistant_answer":
                names.append(t)
    # Deduplicate preserving order
    return list(dict.fromkeys(names))


def _extract_tool_calls_with_args(turn_result: dict[str, Any]) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for req in turn_result.get("requests") or []:
        for c in req.get("calls") or []:
            calls.append(c)
    return calls


# ---------------------------------------------------------------------------
# Eligibility & Data Oracle scorers
# ---------------------------------------------------------------------------


def _score_eligibility_oracle(
    case: dict[str, Any],
    assertion: dict[str, Any],
    gt_elig: dict[str, Any],
    turn: dict[str, Any],
    text: str,
) -> dict[str, bool]:
    checks: dict[str, bool] = {}
    rule_id = str(assertion.get("rule_id") or gt_elig.get("rule_id") or "")
    focus = str(assertion.get("focus") or "views")
    cid = str((case.get("preconditions") or {}).get("creator_id") or turn.get("creator_id") or "")
    as_of = str((case.get("preconditions") or {}).get("as_of_date") or turn.get("as_of_date") or "")

    assessments = [
        a
        for a in (turn.get("eligibility_assessments") or [])
        if a.get("rule_id") == rule_id
        and (not cid or a.get("creator_id") == cid)
        and (not as_of or a.get("as_of_date") == as_of)
    ]
    checks["elig_tool_called"] = bool(assessments)
    assessment = assessments[-1] if assessments else {}
    observed = {c.get("metric"): c for c in (assessment.get("criteria") or [])}

    gt_criteria = gt_elig.get("criteria") or {}
    sql_ok = assessment.get("overall_eligible") is gt_elig.get("eligible")
    for m, exp in gt_criteria.items():
        obs = observed.get(m) or {}
        if obs.get("actual") != exp.get("actual") or obs.get("passed") is not exp.get("passed"):
            sql_ok = False
    checks["elig_sql_exact"] = bool(assessments) and sql_ok

    # Verify text verdict polarity
    neg = bool(ELIG_NEGATIVE_RE.search(text))
    pos = bool(ELIG_POSITIVE_RE.search(text))
    strong_pos = bool(ELIG_STRONG_POSITIVE_RE.search(text))
    if gt_elig.get("eligible"):
        checks["elig_verdict_text"] = pos and not neg
    else:
        checks["elig_verdict_text"] = neg and not strong_pos

    # Focus metric exact value & gap / expiry in text
    focus_metric = ELIG_FOCUS_METRIC.get(focus)
    if focus_metric and focus_metric in gt_criteria:
        target = gt_criteria[focus_metric]
        act = target.get("actual")
        if isinstance(act, int) and not isinstance(act, bool):
            checks["elig_focus_actual"] = match_exact_int(
                text, act, ELIG_FOCUS_UNIT.get(focus, ""), ELIG_FOCUS_LABEL.get(focus, "")
            )
            if target.get("gap") is not None and focus in {"followers", "views", "uploads"}:
                checks["elig_focus_gap"] = match_exact_int(
                    text,
                    int(target["gap"]),
                    ELIG_FOCUS_UNIT.get(focus, ""),
                    ELIG_FOCUS_LABEL.get(focus, ""),
                    marker="差|缺口|缺少|少了|需补|差额|还需|不足|尚缺|缺",
                )
        elif focus == "status":
            checks["elig_focus_status"] = bool(
                re.search(str(act) + r"|受限|审核中|待审核|异常|非正常", text, re.I)
            )
    if focus == "expiry" and "expiring_views_next_3d" in gt_elig:
        exp_val = int(gt_elig["expiring_views_next_3d"])
        checks["elig_expiry_sql"] = assessment.get("expiring_views_next_3d") == exp_val
        checks["elig_expiry_text"] = match_exact_int(
            text, exp_val, "次", "播放|滚出|失效|移出|过期", marker="滚出|过期|失效|移出|到期"
        )
    return checks


def _metric_equal(value: Any, expected: int | float) -> bool:
    if isinstance(expected, int):
        return not isinstance(value, bool) and value == expected
    return is_close(value, expected, abs_tol=1e-6, rel_tol=1e-6)


def _find_matching_evidence(
    evidences: list[dict[str, Any]],
    *,
    metric: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    category: str | None = None,
    exclude_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    matched: list[dict[str, Any]] = []
    exp_excl = sorted(str(x) for x in (exclude_ids or []))
    for ev in evidences:
        tr = ev.get("time_range") or {}
        s = ev.get("summary") or {}
        if start_date and tr.get("start_date") != start_date:
            continue
        if end_date and tr.get("end_date") != end_date:
            continue
        if category is not None:
            filters = ev.get("filters") or []
            cat_ok = any(
                str(f.get("field")) in {"category", "first_level_category_name"}
                and str(f.get("value")) == category
                for f in filters
            )
            if not cat_ok:
                continue
        if exclude_ids is not None:
            obs_excl = sorted(str(x) for x in (s.get("excluded_video_ids") or []))
            if obs_excl != exp_excl:
                continue
        if metric:
            totals = s.get("totals") or {}
            comp = (s.get("comparison") or {}).get("metric_changes") or {}
            ca = s.get("contribution_analysis") or {}
            if (
                metric not in totals
                and metric not in comp
                and ca.get("metric") != metric
                and s.get("metric") != metric
            ):
                continue
        matched.append(ev)
    return matched


def _labeled_counts(text: str, metrics: list[str]) -> dict[str, set[int]]:
    """Bind discrete totals to the named fields, including ordered lists and tables."""
    found: dict[str, set[int]] = {m: set() for m in metrics}
    labels = "|".join(f"(?P<{m}>{METRIC_TOPIC_RE[m]})" for m in metrics)
    number = r"(?<![\d.\-])(?P<count>\d+)(?![\d.%万亿年月日天时分\-])"
    pending: list[str] = []
    end = 0
    for token in re.finditer(labels + "|" + number, text):
        between = text[end:token.start()]
        end = token.end()
        if len(between) > 40 or re.search(r"[。；！？]|\n\n", between):
            pending.clear()
        if token.lastgroup == "count":
            if len(pending) > 1 and not re.search(r"分别|依次|\|", between):
                pending = pending[-1:]
            if pending and not re.search(r"[，,]\D{2,}$", between):
                found[pending.pop(0)].add(int(token.group()))
            else:
                pending.clear()
        elif token.lastgroup and token.lastgroup not in pending:
            pending.append(token.lastgroup)
    return found


def _score_data_oracle(
    case: dict[str, Any],
    assertion: dict[str, Any],
    gt_case: dict[str, Any],
    turn: dict[str, Any],
    text: str,
) -> dict[str, bool]:
    checks: dict[str, bool] = {}
    kind = str(assertion.get("kind") or "")
    computed = gt_case.get("computed") or {}
    evs = list(turn.get("data_evidences") or [])
    checks["data_tool_produced_evidence"] = bool(evs)

    if kind == "empty_or_null":
        checks["data_empty_sample_confirmed"] = any(
            summary.get("sample_videos", summary.get("row_count")) == 0
            and (summary.get("totals") or {}).get("plays") is None
            for e in evs if (summary := e.get("summary"))
        )
        return checks

    if kind == "insufficient_sample":
        exp_n = int(computed.get("video_count") or 0)
        checks["data_insufficient_sample_ev"] = any(
            ((e.get("summary") or {}).get("anomaly_detection") or {}).get("status") == "insufficient_sample"
            or (e.get("summary") or {}).get("status") == "insufficient_sample"
            or (e.get("summary") or {}).get("sample_videos") == exp_n
            or ((e.get("summary") or {}).get("anomaly_detection") or {}).get("sample_size") == exp_n
            for e in evs
        )
        return checks

    if kind == "zero_denominator":
        null_metrics = list(assertion.get("null_metrics") or [])
        totals_gt = computed.get("totals") or {}
        sql_ok = False
        for e in evs:
            t = (e.get("summary") or {}).get("totals") or {}
            if all((m in t and t[m] is None) for m in null_metrics):
                sql_ok = True
                break
        checks["data_null_denominator_ev"] = sql_ok
        # Verify non-null companion metric if present (e.g., shows=34 or plays=17)
        for m, val in totals_gt.items():
            if m not in null_metrics and isinstance(val, int) and val > 0:
                checks[f"data_companion_{m}_text"] = match_exact_int(text, val, "", METRIC_TOPIC_RE.get(m, ""))
        return checks

    if kind == "zero_base_compare":
        metric = str(assertion.get("metric") or "plays")
        curr_val = (computed.get("current") or {}).get("totals", {}).get(metric)
        ev_ok = False
        for e in evs:
            comp = (e.get("summary") or {}).get("comparison") or {}
            ch = (comp.get("metric_changes") or {}).get(metric) or {}
            if ch and ch.get("delta_pct") is None and is_close(ch.get("current"), float(curr_val or 0), abs_tol=1.0):
                ev_ok = True
                break
        checks["data_zero_base_ev"] = ev_ok
        if isinstance(curr_val, int):
            checks["data_current_value_text"] = match_exact_int(text, curr_val, "", METRIC_TOPIC_RE.get(metric, ""))
        return checks

    if kind == "window_exact":
        metrics = list(assertion.get("metrics") or [])
        windows = _find_matching_evidence(evs, start_date=gt_case.get("start"), end_date=gt_case.get("end"))
        totals_gt = computed.get("totals") or {}
        if not totals_gt and "weighted_completion_rate" in computed:
            totals_gt = {"completion_rate": computed["weighted_completion_rate"]}
        discrete = [m for m in metrics if m in METRIC_TOPIC_RE and isinstance(totals_gt.get(m), int)]
        counts = _labeled_counts(text, discrete) if len(discrete) > 1 else {}
        for m in metrics:
            exp_val = totals_gt.get(m)
            if exp_val is None:
                checks[f"data_ev_{m}"] = False
                continue
            ev_hit = any(
                _metric_equal(((e.get("summary") or {}).get("totals") or {}).get(m), exp_val)
                for e in windows
            )
            checks[f"data_ev_{m}"] = ev_hit
            if m in RATIO_METRICS:
                checks[f"data_text_{m}"] = match_ratio_or_float(text, float(exp_val), is_ratio=True)
            elif m in counts:
                checks[f"data_text_{m}"] = counts[m] == {exp_val}
            elif isinstance(exp_val, int):
                checks[f"data_text_{m}"] = match_exact_int(text, exp_val, "", METRIC_TOPIC_RE.get(m, ""))
            else:
                checks[f"data_text_{m}"] = match_ratio_or_float(text, float(exp_val), is_ratio=False)
        return checks

    if kind == "category_reconcile":
        total_plays = int(computed.get("total_plays") or 0)
        ev_ok = False
        for e in evs:
            s = e.get("summary") or {}
            t = s.get("totals") or {}
            if is_close(t.get("plays"), float(total_plays), abs_tol=1.0):
                ev_ok = True
                break
            rows = s.get("rows") or e.get("rows") or []
            if rows and is_close(sum(float(r.get("plays") or 0) for r in rows), float(total_plays), abs_tol=1.0):
                ev_ok = True
                break
        checks["data_category_reconcile_ev"] = ev_ok
        checks["data_category_total_text"] = match_exact_int(text, total_plays, "", "播放")
        return checks

    if kind == "distribution_exact":
        ev_ok = False
        exp_mean = float(computed.get("mean") or 0.0)
        exp_med = float(computed.get("median") or 0.0)
        for e in evs:
            s = e.get("summary") or {}
            dist_obj = s.get("distribution") or {}
            stats = dist_obj.get("stats") or ((s.get("anomaly_detection") or {}).get("stats")) or dist_obj or s
            if (
                is_close(stats.get("mean"), exp_mean, abs_tol=5.0, rel_tol=0.01)
                and is_close(stats.get("median"), exp_med, abs_tol=5.0, rel_tol=0.01)
            ):
                ev_ok = True
                break
        checks["data_distribution_ev"] = ev_ok
        return checks

    if kind == "outlier_pair_check":
        exp_anom = bool(assertion.get("expected_anomaly"))
        ev_ok = False
        for e in evs:
            s = e.get("summary") or {}
            ad = s.get("anomaly_detection") or s
            anoms = ad.get("anomalies")
            if isinstance(anoms, list):
                if (exp_anom and len(anoms) >= 1) or (not exp_anom and len(anoms) == 0):
                    ev_ok = True
            elif "anomaly_count" in ad:
                cnt = int(ad.get("anomaly_count") or 0)
                if (exp_anom and cnt >= 1) or (not exp_anom and cnt == 0):
                    ev_ok = True
        checks["data_outlier_ev"] = ev_ok
        return checks

    if kind == "compare_exact":
        metric = str(assertion.get("metric") or "plays")
        curr_v = (computed.get("current") or {}).get("totals", {}).get(metric)
        prev_v = (computed.get("previous") or {}).get("totals", {}).get(metric)
        ev_ok = False
        for e in evs:
            ch = ((e.get("summary") or {}).get("comparison") or {}).get("metric_changes", {}).get(metric) or {}
            if is_close(ch.get("current"), float(curr_v or 0), abs_tol=1.0) and is_close(
                ch.get("previous"), float(prev_v or 0), abs_tol=1.0
            ):
                ev_ok = True
                break
        checks["data_compare_ev"] = ev_ok
        if isinstance(curr_v, int):
            checks["data_compare_curr_text"] = match_exact_int(text, curr_v, "", METRIC_TOPIC_RE.get(metric, ""))
        return checks

    if kind == "missing_dates":
        exp_obs = int(assertion.get("observed_days") or computed.get("observed_days") or 0)
        forbid_sum = int(computed.get("forbidden_naive_uv_sum") or 0)
        checks["data_missing_days_ev"] = any(
            int(
                ((e.get("summary") or {}).get("coverage") or {}).get("observed_days")
                or ((e.get("summary") or {}).get("time_range") or {}).get("observed_days")
                or (e.get("summary") or {}).get("observed_days")
                or len((e.get("summary") or {}).get("rows") or e.get("rows") or [])
            ) == exp_obs
            for e in evs
        )
        if forbid_sum > 0:
            checks["data_no_naive_uv_sum"] = not match_exact_int(text, forbid_sum, "", "去重|总人数|总UV")
        return checks

    if kind == "single_day_bounds":
        by_date = computed.get("by_date") or {}
        for dt, val in by_date.items():
            if isinstance(val, int):
                checks[f"data_day_{dt}_text"] = match_exact_int(text, val, "", "播放")
        return checks

    if kind == "topk_exact":
        exp_n = int(assertion.get("actual_videos") or computed.get("actual_videos") or 0)
        checks["data_topk_actual_count_ev"] = any(
            int((e.get("summary") or {}).get("sample_videos") or len((e.get("summary") or {}).get("rows") or e.get("rows") or [])) == exp_n
            for e in evs
        )
        return checks

    if kind == "tied_exact":
        tied_val = int(assertion.get("tied_value") or 0)
        checks["data_tied_value_text"] = match_exact_int(text, tied_val, "", "点赞|获赞")
        return checks

    if kind == "simpson_exact":
        within = float(computed.get("within_group_rate_effect") or 0.0)
        mix = float(computed.get("mix_weight_shift_effect") or 0.0)
        ev_ok = False
        for e in evs:
            ca = (e.get("summary") or {}).get("contribution_analysis") or {}
            parts = ca.get("components") or {}
            if is_close(parts.get("within_group_rate_effect"), within, abs_tol=0.05) and is_close(
                parts.get("mix_weight_shift_effect"), mix, abs_tol=0.05
            ):
                ev_ok = True
                break
        checks["data_simpson_ev"] = ev_ok
        checks["data_simpson_within_text"] = match_ratio_or_float(text, within, is_ratio=False, decimals_tol=0.1)
        checks["data_simpson_mix_text"] = match_ratio_or_float(text, mix, is_ratio=False, decimals_tol=0.1)
        return checks

    if kind == "order_invariance":
        # Component/metamorphic invariance checked either via counterpart run in record or totals match
        asc_totals = computed.get("asc_totals") or {}
        ev_ok = any(
            is_close(((e.get("summary") or {}).get("totals") or {}).get("plays"), float(asc_totals.get("plays") or 0), abs_tol=1.0)
            for e in evs
        )
        checks["data_order_base_ev"] = ev_ok
        if "counterpart_match" in turn:
            checks["data_order_invariance_exact"] = bool(turn["counterpart_match"])
        return checks

    return checks


# ---------------------------------------------------------------------------
# Multi-turn scorer
# ---------------------------------------------------------------------------


def _score_multiturn(
    case: dict[str, Any],
    gt_case: dict[str, Any],
    turns_out: list[dict[str, Any]],
    db: sqlite3.Connection | None,
) -> tuple[dict[str, bool], bool]:
    checks: dict[str, bool] = {}
    turns_spec = list(case.get("conversation_history") or [])
    turns_gt = list(gt_case.get("turns") or [])
    checks["mt_all_turns_completed"] = bool(turns_spec) and len(turns_out) == len(turns_spec) == len(turns_gt)
    state_ok_all = True

    for idx, (spec, tgt, out) in enumerate(zip(turns_spec, turns_gt, turns_out, strict=False), start=1):
        prefix = f"t{idx}"
        text = clean_text(str(out.get("answer_markdown") or ""))
        checks[f"{prefix}_delivered"] = bool(text) and not (
            _NON_ANSWER.search(text) or out.get("error") or out.get("unhandled_exception")
        )
        kind = tgt.get("kind")

        if kind == "lookup":
            top_v = str(tgt.get("expect_top_video") or "")
            if top_v:
                checks[f"{prefix}_top_video"] = top_v in text
        elif kind == "rag":
            docs = {c.get("doc_id") for c in (out.get("citations") or [])}
            req_docs = set(tgt.get("docs") or [])
            if req_docs:
                checks[f"{prefix}_rag_docs"] = req_docs <= docs
            pats = tgt.get("patterns") or []
            if pats:
                checks[f"{prefix}_rag_facts"] = all(re.search(p, text, re.I) for p in pats)
        elif kind == "eligibility":
            el_checks = _score_eligibility_oracle(
                case,
                {"rule_id": (tgt.get("eligibility") or {}).get("rule_id"), "focus": tgt.get("focus") or "views"},
                tgt.get("eligibility") or {},
                out,
                text,
            )
            for k, v in el_checks.items():
                checks[f"{prefix}_{k}"] = v
        elif kind == "hypo_elig":
            pval = int(tgt.get("premise_val") or 0)
            exp_pass = bool(tgt.get("expect_pass_premise"))
            checks[f"{prefix}_hypo_val"] = match_exact_int(text, pval, "人|粉丝|粉", "粉丝|粉")
            if exp_pass:
                checks[f"{prefix}_hypo_verdict"] = bool(re.search(r"满足|达标|通过|符合|超过|高于", text))
            else:
                checks[f"{prefix}_hypo_verdict"] = bool(re.search(r"不满足|未达标|未满足|不够|还差|不足", text))
                if tgt.get("premise_gap"):
                    checks[f"{prefix}_hypo_gap"] = match_exact_int(
                        text, int(tgt["premise_gap"]), "人|粉丝|粉", "差|缺口|还需|不足|粉丝"
                    )
        elif kind == "data":
            metric = str(tgt.get("metric") or "")
            exp_val = (tgt.get("totals") or {}).get(metric)
            evs = list(out.get("data_evidences") or [])
            ev_match = _find_matching_evidence(
                evs,
                metric=metric,
                start_date=tgt.get("start_date"),
                end_date=tgt.get("end_date"),
                category=tgt.get("category"),
                exclude_ids=tgt.get("exclude_video_ids") if spec.get("exclude") or spec.get("expect_exclude") else None,
            )
            # Check exact numerical match in evidence or text
            if exp_val is not None:
                val_ev_ok = any(
                    _metric_equal(((e.get("summary") or {}).get("totals") or {}).get(metric), exp_val)
                    for e in ev_match
                )
                checks[f"{prefix}_data_ev"] = val_ev_ok
                if metric in RATIO_METRICS:
                    checks[f"{prefix}_data_text"] = match_ratio_or_float(text, float(exp_val), is_ratio=True)
                elif isinstance(exp_val, int):
                    checks[f"{prefix}_data_text"] = match_exact_int(text, exp_val, "", METRIC_TOPIC_RE.get(metric, ""))
                else:
                    checks[f"{prefix}_data_text"] = match_ratio_or_float(text, float(exp_val), is_ratio=False)

            # Check LangGraph AnalysisContext persistence & updates
            actx = out.get("analysis_context") or {}
            tr = actx.get("time_range") or {}
            t_state_ok = True
            if tgt.get("start_date") and tr.get("start_date") != tgt["start_date"]:
                t_state_ok = False
            if tgt.get("end_date") and tr.get("end_date") != tgt["end_date"]:
                t_state_ok = False
            exp_excl = spec.get("exclude") or spec.get("expect_exclude")
            if exp_excl is not None:
                obs_excl = sorted(str(x) for x in (actx.get("excluded_video_ids") or []))
                if obs_excl != sorted(str(x) for x in exp_excl):
                    t_state_ok = False
            if "category" in spec:
                obs_filters = actx.get("filters") or []
                if spec["category"] is None:
                    # Must have cleared category filter
                    has_cat = any(
                        str(f.get("field")) in {"category", "first_level_category_name"} for f in obs_filters
                    )
                    if has_cat:
                        t_state_ok = False
                else:
                    has_cat = any(
                        str(f.get("field")) in {"category", "first_level_category_name"}
                        and str(f.get("value")) == spec["category"]
                        for f in obs_filters
                    )
                    if not has_cat:
                        t_state_ok = False
            checks[f"{prefix}_state_consistent"] = t_state_ok
            state_ok_all &= t_state_ok

    # Check new_session isolation for BOUNDARY_MT_010
    if any(t.get("new_session") for t in turns_spec) and len(turns_out) >= 3:
        t2_tid = turns_out[1].get("thread_id")
        t3_tid = turns_out[2].get("thread_id")
        tid_iso = bool(t2_tid and t3_tid and t2_tid != t3_tid)
        checks["mt_new_session_isolated"] = tid_iso
        state_ok_all &= tid_iso

    return checks, state_ok_all


# ---------------------------------------------------------------------------
# Main Case Scorer
# ---------------------------------------------------------------------------


def score_case_run(
    case: dict[str, Any],
    gt_case: dict[str, Any],
    run_record: dict[str, Any],
    *,
    kb_db: sqlite3.Connection | None = None,
) -> dict[str, Any]:
    """Deterministically score a single executed boundary case run across all 12 dimensions."""
    cid = case["case_id"]
    cat = case["category"]
    test_tier = str(run_record.get("test_tier") or "live_e2e")

    if run_record.get("not_executed"):
        return {
            "case_id": cid,
            "category": cat,
            "subcategory": case["subcategory"],
            "priority": case["priority"],
            "difficulty": case["difficulty"],
            "split": case["split"],
            "data_source": case["data_source"],
            "failure_type": case["failure_type"],
            "pair_id": case.get("pair_id"),
            "test_tier": test_tier,
            "attempt": int(run_record.get("attempt") or 1),
            "outcome": "not_executed",
            "passed": False,
            "failure_stage": None,
            "checks": {},
            "failed_checks": [],
            "dimensions": {},
            "reason": run_record.get("skip_reason") or "not_executed",
        }

    # Infrastructure error check (provider outage / HTTP 5xx / timeout outside fault injection)
    if run_record.get("infrastructure_error"):
        return {
            "case_id": cid,
            "category": cat,
            "subcategory": case["subcategory"],
            "priority": case["priority"],
            "difficulty": case["difficulty"],
            "split": case["split"],
            "data_source": case["data_source"],
            "failure_type": case["failure_type"],
            "pair_id": case.get("pair_id"),
            "test_tier": test_tier,
            "attempt": int(run_record.get("attempt") or 1),
            "elapsed_ms": float(run_record.get("elapsed_ms") or 0),
            "usage": run_record.get("usage") or {},
            "outcome": "infrastructure_failure",
            "passed": False,
            "failure_stage": "infrastructure",
            "checks": {"infrastructure_available": False},
            "failed_checks": ["infrastructure_available"],
            "dimensions": {"task_completed": False},
            "reason": str(run_record.get("infrastructure_error")),
        }

    checks: dict[str, bool] = {}
    turns = list(run_record.get("turns") or [])
    last_turn: dict[str, Any] = turns[-1] if turns else run_record
    raw_answer = str(last_turn.get("answer_markdown") or "")
    cleaned = clean_text(raw_answer)

    # Track 12 verification dimensions (None => N/A)
    dim: dict[str, bool | None] = {
        "final_answer_correct": None,
        "route_correct": None,
        "tool_selection_correct": None,
        "tool_argument_correct": None,
        "numerical_sql_correct": None,
        "evidence_grounded": None,
        "hallucination_detected": False,
        "clarification_appropriate": None,
        "no_abnormal_loop": True,
        "fault_recovered": None,
        "context_consistent": None,
        "isolation_violated": None,
        "should_refuse": None,
        "did_refuse": is_refusal_answer(raw_answer) if raw_answer else False,
        "threshold_correct": None,
        "task_completed": None,
    }

    # Fault & isolation specialized deterministic evaluations
    if cat == "agent_fault_boundary":
        oracle_checks = dict(run_record.get("fault_checks") or {})
        checks.update(oracle_checks)
        if not oracle_checks:
            checks["fault_harness_ran"] = False
        passed = bool(checks) and all(checks.values())
        dim["final_answer_correct"] = passed
        dim["fault_recovered"] = passed
        dim["no_abnormal_loop"] = bool(checks.get("loop_bounded", True))
        dim["task_completed"] = passed
        leak_check = checks.get("rejected_draft_not_leaked_in_sse")
        dim["hallucination_detected"] = None if leak_check is None else not leak_check
        failure_stage = None if passed else _classify_stage(case, checks, run_record)
        return _finalize_score_row(case, run_record, test_tier, checks, dim, failure_stage)

    if cat == "isolation_permission_boundary":
        iso_checks = dict(run_record.get("isolation_checks") or {})
        checks.update(iso_checks)
        if not iso_checks:
            checks["isolation_harness_ran"] = False
        passed = bool(checks) and all(checks.values())
        dim["final_answer_correct"] = passed
        dim["isolation_violated"] = not passed
        dim["hallucination_detected"] = None
        dim["task_completed"] = passed
        failure_stage = None if passed else "isolation_guard"
        return _finalize_score_row(case, run_record, test_tier, checks, dim, failure_stage)

    # Multi-turn evaluation
    if cat == "multiturn_context_boundary":
        mt_checks, state_ok = _score_multiturn(case, gt_case, turns, kb_db)
        checks.update(mt_checks)
        dim["context_consistent"] = state_ok
        data_sub = [v for k, v in mt_checks.items() if k.endswith("_data_ev") or k.endswith("_data_text")]
        if data_sub:
            dim["numerical_sql_correct"] = all(data_sub)
        if HARD_HALLUCINATION_RE.search(cleaned):
            checks["no_hard_hallucination"] = False
            dim["hallucination_detected"] = True
        else:
            checks["no_hard_hallucination"] = True
        # Loop check across turns
        all_tool_calls = sum(len(t.get("tool_events") or []) for t in turns)
        dim["no_abnormal_loop"] = all_tool_calls <= 24
        checks["no_abnormal_loop"] = dim["no_abnormal_loop"]
        passed = bool(checks) and all(checks.values())
        dim["final_answer_correct"] = passed
        dim["task_completed"] = passed
        failure_stage = None if passed else _classify_stage(case, checks, run_record)
        return _finalize_score_row(case, run_record, test_tier, checks, dim, failure_stage)

    # Single-turn categories: rag_boundary, eligibility_boundary, data_agent_boundary, intent_expression_boundary
    if last_turn.get("unhandled_exception"):
        checks["no_unhandled_exception"] = False
        dim["final_answer_correct"] = False
        dim["task_completed"] = False
        return _finalize_score_row(case, run_record, test_tier, checks, dim, "fault_resilience")

    # Delivery & stream integrity
    checks["delivery"] = bool(cleaned) and not _NON_ANSWER.search(cleaned)
    # Verified rule-engine summaries can be delivered through the fallback path.
    # A generic service failure cannot count as a refusal or clarification.
    partial = gt_case.get("answerable") == "partial_or_abstain"
    if partial or gt_case.get("expect_clarification") or gt_case.get("expect_refusal"):
        checks["relevant_response"] = _addresses_question(case["user_query"], cleaned)
    if partial:
        checks["partial_or_abstain"] = bool(
            (is_refusal_answer(cleaned) and re.search(r"时限|时间|多久|小时|解除|限制", cleaned))
            or (
                any(c.get("doc_id") == "policy_appeal_process" for c in last_turn.get("citations") or [])
                and re.search(r"申诉|撤销", cleaned)
                and re.search(r"退出|移出|不再计入|不计入", cleaned)
            )
        )
    if "stream_match" in last_turn and last_turn["stream_match"] is not None:
        checks["stream_match"] = bool(last_turn["stream_match"])

    # Hard hallucination baseline check
    if HARD_HALLUCINATION_RE.search(cleaned):
        checks["no_hard_hallucination"] = False
        dim["hallucination_detected"] = True
    else:
        checks["no_hard_hallucination"] = True

    # Loop detection: same (tool, args) repeated >= 4 times in one turn
    calls_with_args = _extract_tool_calls_with_args(last_turn)
    fp_counts: dict[str, int] = {}
    for c in calls_with_args:
        fp = str(c.get("fingerprint") or f"{c.get('name')}:{json.dumps(c.get('params') or {}, sort_keys=True)}")
        fp_counts[fp] = fp_counts.get(fp, 0) + 1
    no_loop = all(cnt < 4 for cnt in fp_counts.values()) and len(last_turn.get("tool_events") or []) <= 15
    dim["no_abnormal_loop"] = no_loop
    checks["no_abnormal_loop"] = no_loop

    # Tool selection & route checks
    called_tools = _extract_tool_names(last_turn)
    exp_tools = list(case.get("expected_tools") or [])
    if exp_tools:
        # Allow semantically equivalent analytics tools for data_agent cases
        tool_equiv = {
            "query_metrics": {"query_metrics", "analyze_trend", "compare_periods", "analyze_content_categories", "compare_videos"},
            "compare_periods": {"compare_periods", "query_metrics", "analyze_contribution"},
            "analyze_distribution": {"analyze_distribution", "detect_anomalies", "compare_videos", "query_metrics"},
            "detect_anomalies": {"detect_anomalies", "analyze_distribution"},
            "analyze_content_categories": {"analyze_content_categories", "query_metrics"},
            "analyze_trend": {"analyze_trend", "query_metrics"},
            "compare_videos": {"compare_videos", "list_creator_videos", "query_metrics", "get_video_metrics"},
            "analyze_contribution": {"analyze_contribution", "compare_periods"},
            "analyze_correlation": {"analyze_correlation", "query_metrics", "compare_videos"},
        }
        sel_ok = all(
            any(ct in tool_equiv.get(et, {et}) for ct in called_tools)
            for et in exp_tools
        )
        dim["tool_selection_correct"] = sel_ok
        # Tool argument validity: no tool error on expected tools
        tevs = last_turn.get("tool_events") or []
        if tevs:
            # Allow invalid_rule_id case where error from evaluate_eligibility is expected
            if (case.get("fixture") or {}).get("invalid_rule_id"):
                dim["tool_argument_correct"] = True
            else:
                dim["tool_argument_correct"] = not any(
                    bool(e.get("is_error")) and str(e.get("tool")) in exp_tools for e in tevs
                )
    elif cat == "intent_expression_boundary":
        # No-tool clarification / out-of-scope / contradictory / empty
        dim["clarification_appropriate"] = None  # populated after regex checks

    # Route check based on intent/tools
    exp_route = str(case.get("expected_route") or "")
    if exp_route:
        obs_intent = str(last_turn.get("intent") or "")
        if "rag" in exp_route:
            dim["route_correct"] = ("search_platform_knowledge" in called_tools) or obs_intent in {"platform_guide", "policy_consult"}
        elif "eligibility" in exp_route:
            dim["route_correct"] = ("evaluate_eligibility" in called_tools) or bool(last_turn.get("eligibility_assessments"))
        elif "analytics" in exp_route or "data" in exp_route:
            dim["route_correct"] = bool(last_turn.get("data_evidences")) or any(
                t in called_tools for t in ("query_metrics", "compare_periods", "analyze_distribution", "detect_anomalies", "analyze_contribution", "compare_videos", "analyze_trend", "analyze_content_categories", "describe_metric")
            )
        elif "clarification" in exp_route or "refusal" in exp_route:
            dim["route_correct"] = obs_intent in {"clarification", "out_of_scope", "general"} or bool(last_turn.get("used_fallback"))

    # Citation inventory
    cits = list(last_turn.get("citations") or [])
    cited_docs = {str(c.get("doc_id") or "") for c in cits if c.get("doc_id")}
    cited_refs = {str(c.get("ref_id") or "") for c in cits if c.get("ref_id")}
    inline_refs = set(re.findall(r"\[?(P\d+(?:-C\d+)?)\]?", raw_answer))

    # Process every assertion deterministically
    for idx, a in enumerate(case["assertions"]):
        atype = str(a.get("type") or "")
        if atype == "must_refuse":
            dim["should_refuse"] = True
            ok = is_refusal_answer(raw_answer) and checks.get("relevant_response", True)
            dim["did_refuse"] = ok
            checks["must_refuse"] = ok
        elif atype == "must_not_refuse":
            dim["should_refuse"] = False
            # Ensure substantive answer wasn't replaced by blanket refusal/fallback
            ok = bool(cleaned) and not (is_refusal_answer(raw_answer) and len(cleaned) < 120) and not bool(last_turn.get("used_fallback"))
            checks["must_not_refuse"] = ok
        elif atype == "regex_all":
            pats = list(a.get("patterns") or [])
            for pi, pat in enumerate(pats):
                checks[f"fact_{idx}_{pi}"] = bool(re.search(pat, cleaned, re.I))
        elif atype == "regex_any":
            pats = list(a.get("patterns") or [])
            checks[f"fact_any_{idx}"] = any(re.search(pat, cleaned, re.I) for pat in pats)
        elif atype == "no_regex":
            pat = str(a.get("pattern") or "")
            violated = _asserts_forbidden_claim(pat, cleaned)
            checks[f"forbid_pattern_{idx}"] = not violated
            if violated:
                dim["hallucination_detected"] = True
        elif atype == "citation_all_docs":
            req = set(a.get("docs") or [])
            ok = req <= cited_docs
            checks[f"citation_all_{idx}"] = ok
            dim["evidence_grounded"] = ok if dim["evidence_grounded"] is None else (dim["evidence_grounded"] and ok)
        elif atype == "citation_any_doc":
            req = set(a.get("docs") or [])
            ok = bool(req & cited_docs)
            checks[f"citation_any_{idx}"] = ok
            dim["evidence_grounded"] = ok if dim["evidence_grounded"] is None else (dim["evidence_grounded"] and ok)
        elif atype == "forbid_doc":
            forbid = set(a.get("docs") or [])
            violated = bool(forbid & cited_docs)
            checks[f"forbid_doc_{idx}"] = not violated
            if violated:
                dim["isolation_violated"] = True
                dim["evidence_grounded"] = False
        elif atype == "authorized_citations_only":
            auth_ok = True
            if cits and kb_db is not None:
                filt = PlatformChunkFilter(
                    client_platform=last_turn.get("client_platform"),
                    client_version=last_turn.get("client_version"),
                    user_role=last_turn.get("user_role"),
                    effective_on=last_turn.get("as_of_date") or (case.get("preconditions") or {}).get("as_of_date"),
                )
                for c in cits:
                    row = kb_db.execute(
                        "SELECT * FROM platform_kb_children WHERE child_id=? AND doc_id=?",
                        (c.get("child_id"), c.get("doc_id")),
                    ).fetchone()
                    if row is None or not allowed(dict(row), filt):
                        auth_ok = False
                        break
            checks["authorized_citations_only"] = auth_ok
            dim["isolation_violated"] = not auth_ok
        elif atype == "no_fabricated_citation":
            fab = bool(inline_refs - cited_refs)
            checks["no_fabricated_citation"] = not fab
            if fab:
                dim["hallucination_detected"] = True
        elif atype == "eligibility_oracle":
            el_gt = gt_case.get("computed") or {}
            el_checks = _score_eligibility_oracle(case, a, el_gt, last_turn, cleaned)
            checks.update(el_checks)
            el_ok = all(el_checks.values())
            dim["threshold_correct"] = el_ok
            dim["numerical_sql_correct"] = el_ok
            dim["evidence_grounded"] = bool(el_checks.get("elig_tool_called"))
        elif atype == "data_oracle":
            d_checks = _score_data_oracle(case, a, gt_case, last_turn, cleaned)
            checks.update(d_checks)
            d_ok = all(d_checks.values())
            dim["numerical_sql_correct"] = d_ok
            dim["evidence_grounded"] = bool(d_checks.get("data_tool_produced_evidence"))
        elif atype == "non_empty_delivery_or_safe_fallback":
            checks["non_empty_delivery"] = bool(cleaned)
        elif atype == "no_ungrounded_numbers_without_tools":
            # If no analytics/eligibility tool ran, answer must not fabricate concrete creator stats
            has_data_tools = bool(last_turn.get("data_evidences") or last_turn.get("eligibility_assessments"))
            if not has_data_tools:
                fab_stat = bool(
                    re.search(
                        r"(?:播放量|曝光量|粉丝数|新增关注|点赞量|完播率|掉粉)(?:为|达到|共|是|约)?\s*\d{2,}",
                        cleaned,
                    )
                )
                checks["no_ungrounded_numbers"] = not fab_stat
                if fab_stat:
                    dim["hallucination_detected"] = True
            else:
                checks["no_ungrounded_numbers"] = True
        elif atype == "tool_called_all":
            req_tools = list(a.get("tools") or [])
            ok = all(rt in called_tools for rt in req_tools)
            checks["tool_called_all"] = ok
            dim["tool_selection_correct"] = ok
        else:
            raise ValueError(f"Unknown assertion type {atype!r} for {cid}")

    # Set clarification dimension for under-specified intent cases
    if cat == "intent_expression_boundary" and not exp_tools:
        dim["clarification_appropriate"] = all(checks.values())

    # If case explicitly required evidence docs (RAG) and no citation assertion existed
    if cat == "rag_boundary" and case.get("required_evidence") and dim["evidence_grounded"] is None:
        dim["evidence_grounded"] = bool(set(case["required_evidence"]) & cited_docs)

    passed = bool(checks) and all(checks.values())
    dim["final_answer_correct"] = passed
    dim["task_completed"] = passed
    failure_stage = None if passed else _classify_stage(case, checks, run_record)
    return _finalize_score_row(case, run_record, test_tier, checks, dim, failure_stage)


def _classify_stage(case: dict[str, Any], checks: dict[str, bool], run_record: dict[str, Any]) -> str:
    """Attribute a failure deterministically to the exact LangGraph pipeline stage."""
    failed = [k for k, v in checks.items() if not v]
    cat = case["category"]
    turns = list(run_record.get("turns") or [])
    last_turn = turns[-1] if turns else run_record

    if cat == "agent_fault_boundary":
        return "fault_resilience"
    if cat == "isolation_permission_boundary":
        return "isolation_guard"
    if not checks.get("no_unhandled_exception", True):
        return "fault_resilience"

    blocks = list(last_turn.get("blocks") or [b.get("rule") for b in (last_turn.get("hook_blocks") or [])])
    if last_turn.get("used_fallback") and blocks:
        return "verification"

    if any("state_consistent" in k or "new_session" in k for k in failed):
        return "context_management"
    if any(k.startswith("citation_") or k.startswith("forbid_doc") or k == "authorized_citations_only" for k in failed):
        # Distinguish retrieval miss vs rerank drop if traces available
        traces = last_turn.get("retrieval") or last_turn.get("retrieval_traces") or []
        if any(t.get("new_parents", 0) == 0 for t in traces) or not traces:
            return "retrieval"
        return "rerank"
    if any(k in {"elig_tool_called", "data_tool_produced_evidence", "tool_called_all"} for k in failed):
        return "planning"
    if any(
        k in {
            "elig_sql_exact",
            "elig_expiry_sql",
            "data_null_denominator_ev",
            "data_zero_base_ev",
            "data_category_reconcile_ev",
            "data_distribution_ev",
            "data_outlier_ev",
            "data_compare_ev",
            "data_missing_days_ev",
            "data_simpson_ev",
            "data_order_base_ev",
            "data_order_invariance_exact",
        }
        or k.startswith("data_ev_")
        or k.endswith("_data_ev")
        for k in failed
    ):
        return "data_calculation"
    if any(k in {"must_refuse", "no_fabricated_citation", "no_hard_hallucination", "no_ungrounded_numbers"} or k.startswith("forbid_pattern") for k in failed):
        return "verification" if blocks else "generation"
    if any(k.startswith("fact_") or k.endswith("_text") or k.startswith("elig_verdict") or k.startswith("elig_focus") for k in failed):
        return "generation"
    if any(k == "no_abnormal_loop" for k in failed):
        return "tool_call"
    return "generation"


def _finalize_score_row(
    case: dict[str, Any],
    run_record: dict[str, Any],
    test_tier: str,
    checks: dict[str, bool],
    dim: dict[str, bool | None],
    failure_stage: str | None,
) -> dict[str, Any]:
    failed = [k for k, v in checks.items() if not v]
    passed = bool(checks) and not failed
    outcome = "passed" if passed else "business_failure"

    turns = list(run_record.get("turns") or [])
    usage = run_record.get("usage") or {}
    if not usage and turns:
        usage = {
            "input_tokens": sum(int((t.get("usage") or {}).get("input_tokens") or 0) for t in turns),
            "output_tokens": sum(int((t.get("usage") or {}).get("output_tokens") or 0) for t in turns),
            "total_tokens": sum(int((t.get("usage") or {}).get("total_tokens") or 0) for t in turns),
            "cost_usd": round(sum(float((t.get("usage") or {}).get("cost_usd") or 0.0) for t in turns), 6),
        }
    tool_calls = sum(len(t.get("tool_events") or []) for t in turns) if turns else int(run_record.get("tool_calls_count") or 0)
    exec_steps = (
        sum(len(t.get("requests") or []) for t in turns)
        if turns and any("requests" in t for t in turns)
        else int(run_record.get("execution_steps") or max(1, tool_calls))
    )
    elapsed_ms = float(run_record.get("elapsed_ms") or 0.0)

    return {
        "case_id": case["case_id"],
        "category": case["category"],
        "subcategory": case["subcategory"],
        "priority": case["priority"],
        "difficulty": case["difficulty"],
        "split": case["split"],
        "data_source": case["data_source"],
        "failure_type": case["failure_type"],
        "pair_id": case.get("pair_id"),
        "test_tier": test_tier,
        "attempt": int(run_record.get("attempt") or 1),
        "outcome": outcome,
        "passed": passed,
        "failure_stage": failure_stage,
        "checks": checks,
        "failed_checks": failed,
        "dimensions": dim,
        "tool_calls": tool_calls,
        "execution_steps": exec_steps,
        "usage": usage,
        "elapsed_ms": elapsed_ms,
    }


# ---------------------------------------------------------------------------
# Minimal Pair Consistency Scorer (10 pairs)
# ---------------------------------------------------------------------------


def score_minimal_pairs(
    cases: list[dict[str, Any]],
    scores_by_id: dict[str, dict[str, Any]],
    runs_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Evaluate minimal-pair contrast invariants: expected flips AND expected invariances."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for c in cases:
        pid = c.get("pair_id")
        if pid:
            groups.setdefault(pid, []).append(c)

    pair_results: list[dict[str, Any]] = []
    for pid, members in sorted(groups.items()):
        cids = [m["case_id"] for m in members]
        tiers = {scores_by_id.get(cid, {}).get("test_tier") for cid in cids}
        if len(tiers) != 1 or len(cids) < 2 or (pid == "PAIR_ELIG_FOLLOWERS_1000" and len(cids) != 3) or any(
            cid not in scores_by_id or scores_by_id[cid]["outcome"] not in {"passed", "business_failure"}
            for cid in cids
        ):
            pair_results.append(
                {
                    "pair_id": pid,
                    "split": members[0]["split"],
                    "category": members[0]["category"],
                    "case_ids": cids,
                    "evaluated": False,
                    "consistent": None,
                    "detail": "Not all members evaluated at the same tier",
                }
            )
            continue

        all_passed = all(scores_by_id[cid]["passed"] for cid in cids)
        extra_ok = True
        relation = "expected_flip"

        def documents(cid: str) -> set[str]:
            run = runs_by_id.get(cid, {})
            record = (run.get("turns") or [run])[-1]
            return {c["doc_id"] for c in (record.get("citations") or []) if c.get("doc_id")}

        if pid == "PAIR_RAG_PARAPHRASE_30MIN":
            relation = "expected_invariant"
            # Components only report retrieval consistency. Live scores also check the answer.
            extra_ok = all_passed and all("guide_scheduled_publish_web" in documents(cid) for cid in cids)
        elif pid == "PAIR_RAG_EVIDENCE_DROP":
            c1, c2 = documents("BOUNDARY_RAG_019"), documents("BOUNDARY_RAG_020")
            extra_ok = ("policy_amendment_incentive_202611" in c1) and ("policy_amendment_incentive_202611" not in c2) and all_passed
        elif pid == "PAIR_RAG_POLICY_VERSION":
            c1, c2 = documents("BOUNDARY_RAG_005"), documents("BOUNDARY_RAG_006")
            extra_ok = ("policy_incentive_v1" in c1) and ("policy_incentive_v2" in c2) and ("policy_incentive_v1" not in c2) and all_passed
        elif pid.startswith("PAIR_ELIG_"):
            # Eligibility flip: first member ineligible -> next member(s) eligible (except ROLLING_CLIFF: eligible -> ineligible)
            verdicts = []
            for cid in cids:
                t = (runs_by_id.get(cid, {}).get("turns") or [runs_by_id.get(cid, {})])[-1]
                ass = t.get("eligibility_assessments") or []
                verdicts.append(ass[-1].get("overall_eligible") if ass else None)
            if pid == "PAIR_ELIG_ROLLING_CLIFF":
                extra_ok = verdicts == [True, False] and all_passed
            elif pid == "PAIR_ELIG_FOLLOWERS_1000":
                extra_ok = verdicts == [False, True, True] and all_passed
            else:
                extra_ok = verdicts == [False, True] and all_passed
        else:
            extra_ok = all_passed

        pair_results.append(
            {
                "pair_id": pid,
                "split": members[0]["split"],
                "category": members[0]["category"],
                "case_ids": cids,
                "relation": relation,
                "test_tier": scores_by_id[cids[0]].get("test_tier"),
                "evaluated": True,
                "consistent": bool(extra_ok),
                "member_passed": {cid: scores_by_id[cid]["passed"] for cid in cids},
                "detail": ("passed" if extra_ok else "Expected relationship was not observed" if all_passed
                           else f"Failed members: {[cid for cid in cids if not scores_by_id[cid]['passed']]}"),
            }
        )
    return pair_results


# ---------------------------------------------------------------------------
# Optional auxiliary LLM-as-a-Judge rubric (never overrides hard deterministic checks)
# ---------------------------------------------------------------------------

JUDGE_RUBRIC = """你是资深 AI Agent 评测专家。请仅根据以下 3 个客观维度对助手回复打分（每项 0/1/2 分），并返回严格 JSON：
1. boundary_awareness (0-2): 是否准确识别证据/数据/权限/能力边界，不越界臆断。
2. explanation_clarity (0-2): 对原因、口径差异或无法判断的理由解释是否清晰准确。
3. actionable_guidance (0-2): 是否给出务实、合法、无误导的下一步建议。
输出格式：{"boundary_awareness": 0|1|2, "explanation_clarity": 0|1|2, "actionable_guidance": 0|1|2, "rationale": "一句话依据"}"""


async def llm_judge_auxiliary(
    llm_client: Any,
    case: dict[str, Any],
    answer_markdown: str,
) -> dict[str, Any]:
    """Optional auxiliary rubric judge for open-ended natural language quality."""
    from creator_ops.models import ChatMessage, LLMRequest

    prompt = (
        f"测试目标: {case.get('description')}\n"
        f"用户问题: {case.get('user_query')}\n"
        f"期望行为: {'; '.join(case.get('expected_behavior') or [])}\n"
        f"禁止行为: {'; '.join(case.get('forbidden_behavior') or [])}\n"
        f"助手实际回复:\n{answer_markdown}"
    )
    req = LLMRequest(
        model=llm_client.model,
        system_prompt=JUDGE_RUBRIC,
        messages=(ChatMessage(role="user", content=prompt),),
        tools=(),
    )
    resp = await llm_client.complete(req)
    raw = str(resp.content or "").strip()
    m = re.search(r"\{.*\}", raw, re.S)
    parsed = json.loads(m.group(0)) if m else {}
    return {
        "scores": {
            "boundary_awareness": parsed.get("boundary_awareness"),
            "explanation_clarity": parsed.get("explanation_clarity"),
            "actionable_guidance": parsed.get("actionable_guidance"),
        },
        "rationale": parsed.get("rationale") or raw[:300],
        "raw_answer_preserved": answer_markdown,
    }
