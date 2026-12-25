"""Deterministic DataEvidence, metric semantics, source boundary, and non-causality verifier."""

from __future__ import annotations

import json
import re
from typing import Any

from creator_ops.state import extract_integers

from .period_claims import period_issues

_INLINE_EVIDENCE_RE = re.compile(r"\[E(\d+)\]")

_REALTIME_CONFLATION_RE = re.compile(
    r"(?:今日|今天|目前|当前)(?:实时|最新实时)(?:后台|运营)?数据"
)
_SIM_AS_KUAIREC_RE = re.compile(
    r"(?:模拟(?:账号|数据|平台)|cr_\d+).{0,18}(?:是|属于|来自).{0,10}KuaiRec(?:原始)?真实"
)
_CTR_ON_KUAIREC_RE = re.compile(
    r"(?:播放曝光比|play_to_show_ratio)(?P<link>[^，,。；！？\n]{0,12}?)"
    r"(?:就是|是|即|等同于|等于|属于)(?:封面)?(?:点击率|CTR)", re.I,
)
_CTR_DENIAL = re.compile(
    r"(?:不|并非|不可|不能|无法|不应|不可以|不宜|严禁|禁止|切勿)(?:直接|简单|完全|就|将其|把它|被|理解为){0,3}$"
)
_UV_SUM_CONFLATION_RE = re.compile(
    r"(?:多日|周期|7天|14天|30天)(?:累计|总计|相加).{0,8}(?:去重播放人数|去重用户数|周期去重人数)"
)
_EXPANDED_CAUSAL_OVERCLAIM_RE = re.compile(
    r"(?:封面|标题|视频时长|内容分类|发布时间|封面文字|标签)[^，,。！？；]{0,10}?(?<!不)(?:一定|肯定|必然|直接导致平台(?:限流|减少推荐|降权))"
    r"|(?:相关性|正相关|负相关).{0,8}(?:证明|说明|直接推导).{0,6}(?:因果|必然导致)"
    r"|平台(?:一定|肯定|已经)修改了推荐算法(?:从而|直接)?导致.{0,12}(?:播放|流量)(?:下降|暴跌)"
)
_HYPO_FRAMING_RE = re.compile(
    r"假设|假如|如果|若按|测算|推演|预估|预计|模拟情景|情景|what[- ]?if",
    re.I,
)
_SIGNIFICANT_OVERCLAIM_RE = re.compile(
    r"(?:具有|呈现)?(?:统计)?显著(?:异常|正相关|负相关|相关性|下降|上升)"
)
_LIMITATION_NOTE_RE = re.compile(
    r"样本(?:量)?(?:不足|较少|仅|偏小)|无法(?:得出|确认|验证)|不足以|局限|仅供参考|不可推断因果|时间范围不同|历史样本|数据来源不同"
)


_HISTORY_DISCLAIMER = re.compile(
    r"(?:不代表|并非|不是|而非|不属于|不等于|不能代表|非|无|没有|缺少|不含)(?:该账号的?|你的?|平台)?[\s*「『“]*$"
)
_NEGATED_CAUSE = re.compile(r"(?:不能|无法|不足以|难以|不可|没有证据)(?:据此|直接|就此)?(?:断定|确认|证明|推断|判断|认定|说明|说)(?:是|为)?[「『“\s]*$")


def asserts_cause(pattern: re.Pattern[str], text: str) -> bool:
    """Negating the quoted explanation does not affirm it. Check every later clause as well."""
    return any(not _NEGATED_CAUSE.search(text[:m.start()]) for m in pattern.finditer(text))


def _extract_evidence_integers(evidences: list[dict[str, Any]]) -> set[int]:
    nums: set[int] = set()
    for ev in evidences:
        nums.update(extract_integers(json.dumps(ev.get("summary") or {}, ensure_ascii=False)))
        nums.update(extract_integers(json.dumps(ev.get("time_range") or {}, ensure_ascii=False)))
    return nums


def check_data_evidence_claims(
    *,
    question: str,
    submission: dict[str, Any],
    data_evidences: list[dict[str, Any]],
    hypotheses: list[dict[str, Any]],
    has_kb_citations: bool,
    verified_numbers: set[int],
    active_data_source: str = "platform_simulated",
    known_unified_evidence_ids: set[str] | None = None,
) -> list[dict[str, str]]:
    """
    Deterministic verification of Data Agent outputs:
      1. Evidence ID existence (both `evidence_ids` field and inline `[E#]` markers)
      2. Real historical (KuaiRec) vs realtime vs simulated vs hypothetical source integrity
      3. Metric semantic guards (play_to_show_ratio != CTR, daily UV != period deduped UV)
      4. Sample sufficiency guard (no statistical significance claims on insufficient samples)
      5. Expanded causal overclaim blocking
      6. Cross-source temporal boundary check when combining 2020 KuaiRec with simulated platform KB
      7. Hypothetical projection framing check
    """
    del hypotheses  # Available for future hypothesis-status cross-checks
    issues: list[dict[str, str]] = []
    answer_md = str(submission.get("answer_markdown") or "").strip()
    if not answer_md:
        return issues

    ev_by_id = {
        str(ev.get("evidence_id") or ""): ev
        for ev in data_evidences
        if ev.get("evidence_id")
    }
    submitted_eids = [
        str(e).strip() for e in (submission.get("evidence_ids") or []) if str(e).strip()
    ]

    # 1. Evidence ID existence (accept real DataEvidences E# plus verified unified KB/rule/comment IDs)
    valid_eids = set(ev_by_id.keys()) | set(known_unified_evidence_ids or ())
    unknown_eids = [eid for eid in submitted_eids if eid not in valid_eids]
    if unknown_eids:
        issues.append(
            {
                "rule": "unknown_evidence_id",
                "reason": (
                    f"提交了不存在的数据证据编号 {unknown_eids}。"
                    f"仅允许引用本轮真实生成的证据：{sorted(valid_eids)}。"
                ),
            }
        )
    inline_eids = [f"E{m}" for m in _INLINE_EVIDENCE_RE.findall(answer_md)]
    unknown_inline = [eid for eid in inline_eids if eid not in ev_by_id]
    if unknown_inline:
        issues.append(
            {
                "rule": "unknown_inline_evidence_id",
                "reason": (
                    f"正文引用了不存在的数据证据编号 {sorted(set(unknown_inline))}。"
                    f"有效编号：{sorted(ev_by_id)}。"
                ),
            }
        )

    sources_used = {str(ev.get("data_source") or "") for ev in data_evidences}
    is_kuairec = ("kuairec_real" in sources_used) or (active_data_source == "kuairec_real")
    has_hypothetical = "user_hypothetical" in sources_used
    has_simulated = ("platform_simulated" in sources_used) or (
        active_data_source == "platform_simulated"
    )

    issues.extend(period_issues(answer_md, ev_by_id, submitted_eids, question=question))

    # 2. Historical KuaiRec vs realtime conflation
    if is_kuairec and any(
        not _HISTORY_DISCLAIMER.search(answer_md[:m.start()])
        for m in _REALTIME_CONFLATION_RE.finditer(answer_md)
    ):
        issues.append(
            {
                "rule": "historical_data_as_realtime",
                "reason": (
                    "KuaiRec 为 2020-07-05 至 2020-09-05 历史公开数据集，"
                    "严禁将其描述为“今天/当前实时运营数据”，请明确实际数据日期范围。"
                ),
            }
        )

    # Simulated data mislabeled as KuaiRec real
    if has_simulated and _SIM_AS_KUAIREC_RE.search(answer_md):
        issues.append(
            {
                "rule": "simulated_as_kuairec_real",
                "reason": "严禁将模拟平台业务数据描述为快手 KuaiRec 真实原始数据，请明确区分数据来源。",
            }
        )

    # 3. Hypothetical What-If framed as realized actual
    if has_hypothetical and not _HYPO_FRAMING_RE.search(answer_md):
        issues.append(
            {
                "rule": "hypothetical_as_actual",
                "reason": (
                    "本轮包含假设测算（user_hypothetical），正文必须明确标注假设条件与“测算/假设/预估”口径，"
                    "不得将假设结果表述为已发生的实际运营数据。"
                ),
            }
        )

    # 4. Metric semantic guards
    if is_kuairec and any(
        not _CTR_DENIAL.search(m["link"])
        for m in _CTR_ON_KUAIREC_RE.finditer(re.sub(r"[ \t*]", "", answer_md))
    ):
        issues.append(
            {
                "rule": "metric_conflation_ctr",
                "reason": "KuaiRec 中播放曝光比（play_cnt/show_cnt）受自动播放与复播影响，严禁将其等同为封面点击率（CTR）。",
            }
        )
    if _UV_SUM_CONFLATION_RE.search(answer_md):
        issues.append(
            {
                "rule": "metric_conflation_uv",
                "reason": "日播放用户数（play_user_num）不可跨日期直接相加并解释为周期去重人数，请改用日均值或明确口径。",
            }
        )

    # 5. Expanded causal overclaim check
    if asserts_cause(_EXPANDED_CAUSAL_OVERCLAIM_RE, answer_md):
        issues.append(
            {
                "rule": "causal_overclaim_blocked",
                "reason": (
                    "严禁将观测相关性或单因素变化断言为确定的平台推荐算法因果关系。"
                    "请明确区分：数据事实、数学贡献度、统计相关性、可能原因与待验证假设。"
                ),
            }
        )

    # 6. Insufficient sample guard
    has_insufficient = False
    for ev in data_evidences:
        summ = ev.get("summary") or {}
        if isinstance(summ, dict):
            ad = summ.get("anomaly_detection") or {}
            corr = summ.get("correlation") or {}
            if ad.get("status") == "insufficient_sample" or corr.get("strength") == "insufficient_sample":
                has_insufficient = True
    if (
        has_insufficient
        and _SIGNIFICANT_OVERCLAIM_RE.search(answer_md)
        and not _LIMITATION_NOTE_RE.search(answer_md)
    ):
        issues.append(
            {
                "rule": "insufficient_sample_overclaim",
                "reason": "工具返回显示有效样本量不足，不得强行输出“统计显著异常/显著相关”结论，请如实说明样本限制。",
            }
        )

    # 7. Cross-source RAG (2026 simulated platform policy) + KuaiRec (2020 historical data) boundary
    if is_kuairec and has_kb_citations:
        direct_rule_caused_drop = re.search(
            r"(?:平台|官方)(?:规则|政策)(?:调整|修改|变更)(?:直接|必然|确实)?导致.{0,12}(?:播放|流量|涨粉)(?:下降|暴跌|下滑)",
            answer_md,
        )
        if direct_rule_caused_drop and not _LIMITATION_NOTE_RE.search(answer_md):
            issues.append(
                {
                    "rule": "cross_source_causal_conflict",
                    "reason": (
                        "KuaiRec 历史数据（2020年）与模拟平台政策知识库来源及时间范围不同，"
                        "不得直接将平台规则变更归因为该历史数据波动的原因，请明确区分数据来源与时间边界。"
                    ),
                }
            )

    # 8. Large fabricated number check strictly for pure Data Agent runs (no KB/eligibility conflicts)
    if data_evidences and not has_kb_citations:
        ev_nums = _extract_evidence_integers(data_evidences) | verified_numbers | extract_integers(question)
        # Allow calendar years (2000..2035) and round milestone units (1000, 10000, 100000)
        allowed_common = set(range(2000, 2036)) | {1000, 10000, 100000}
        answer_big = {n for n in extract_integers(answer_md) if n >= 10000}
        # Only flag if there are large ungrounded figures AND evidence actually produced numbers
        if ev_nums and answer_big:
            unmatched = [
                n
                for n in sorted(answer_big)
                if n not in ev_nums
                and n not in allowed_common
                and not any(abs(n - ref) <= max(2, int(ref * 0.005)) for ref in ev_nums)
            ]
            # Allow 万-unit conversions (e.g. 123.45万 -> 1234500 if 12345xx exists)
            still_unmatched = [
                n
                for n in unmatched
                if not any(abs(n - ref) <= max(100, int(ref * 0.01)) for ref in ev_nums)
            ]
            if len(still_unmatched) >= 2:
                issues.append(
                    {
                        "rule": "ungrounded_data_number",
                        "reason": (
                            f"正文中出现未在本轮数据证据中查到的大额数值 {still_unmatched[:3]}，"
                            "请严格依据已返回的 DataEvidence 数值修正正文，严禁自行估算或编造。"
                        ),
                    }
                )

    return issues
