"""Structured deterministic fact-checking and evidence verifier for Studio answers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from creator_ops.platform_kb.evidence import evidence_gaps
from creator_ops.platform_kb.types import PlatformCitation
from creator_ops.retrieval import (
    QA_INTENTS,
    REWRITE_ADVICE,
    assess_followers,
    check_conditional_answer,
    check_field_gap,
    check_partial_answer_error,
    deadline_error,
    detect_partial_gaps,
    detect_single_evidence_gap,
    format_gap_advice,
    is_recheck_ready,
    is_rewrite_only,
    mentioned_refs,
    split_subquestions,
    time_condition,
    violation,
)
from creator_ops.state import VALID_ASSISTANT_INTENTS

from .citation_claims import check_cited_claims
from .data_evidence_claims import asserts_cause, check_data_evidence_claims
from .eligibility_claims import check_eligibility_claims

_CAUSAL_OVERCLAIM_RE = re.compile(
    r"(?:封面|标题)(?:一定|肯定|必然)(?:有问题|不好|不行|太差|是.{0,6}原因|导致)"
)


@dataclass(frozen=True, slots=True)
class VerificationViolation:
    """Single structured verification failure with machine-readable rule and guidance."""

    rule: str
    reason: str
    severity: str = "blocking"  # 'blocking' | 'abstain'


@dataclass(frozen=True, slots=True)
class VerificationVerdict:
    """Outcome emitted by VerificationSubgraph controlling Main Graph conditional edges."""

    passed: bool
    outcome: str  # 'approved' | 'scoped_abstain' | 'clarify' | 'revise' | 'targeted_retrieve'
    violations: tuple[VerificationViolation, ...] = ()
    feedback: str = ""
    sanitized_submission: dict[str, Any] | None = None
    abstention: dict[str, str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "outcome": self.outcome,
            "violations": [
                {"rule": v.rule, "reason": v.reason, "severity": v.severity}
                for v in self.violations
            ],
            "feedback": self.feedback,
            "sanitized_submission": self.sanitized_submission,
            "abstention": self.abstention,
        }


def check_citations_and_rewrite(
    *,
    question: str,
    submission: dict[str, Any],
    citations_map: dict[str, PlatformCitation],
    supported_refs: set[str],
    rewrite_refs: set[str],
) -> list[dict[str, str]]:
    """Stage 1: verify citation IDs exist, match inline references, and respect rewrite framing."""
    issues: list[dict[str, str]] = []
    intent = str(submission.get("intent") or "").strip()
    answer_md = str(submission.get("answer_markdown") or "").strip()
    cids = [str(c).strip() for c in (submission.get("citation_ids") or []) if str(c).strip()]

    if intent not in VALID_ASSISTANT_INTENTS:
        issues.append({"rule": "invalid_intent", "reason": "Unsupported answer intent."})
        return issues
    if not answer_md:
        issues.append({"rule": "empty_answer", "reason": "answer_markdown must be non-empty."})
        return issues

    unknown = [cid for cid in cids if cid not in citations_map]
    if unknown:
        valid = sorted(citations_map)
        issues.append(
            {
                "rule": "fabricated_citation_id",
                "reason": (
                    f"Unknown citation_ids. Only cite IDs returned in this session: {valid}."
                ),
            }
        )
        return issues

    if (
        (is_rewrite_only(supported_refs, rewrite_refs) or bool(rewrite_refs.intersection(cids)))
        and not (intent == "clarification" and not cids)
        and not check_conditional_answer(
            question=question,
            citation_ids=cids,
            answer_markdown=answer_md,
            retrieved_citations=citations_map,
            rewrite_refs=rewrite_refs,
        )
    ):
        issues.append({"rule": "rewrite_condition", "reason": REWRITE_ADVICE})

    inline = mentioned_refs(answer_md)
    absent = [key for key in inline if key not in cids]
    if absent:
        issues.append(
            {
                "rule": "inline_reference_mismatch",
                "reason": "正文含未在 citation_ids 中提交的编号，请核对原文并同步编号或删去无效引用。",
            }
        )
    return issues


# These are postconditions only. The graph remains free to choose its tools.
_DIAGNOSIS = re.compile(
    r"(?:视频|作品|这期|本期|那期|播放量?|点击率|留存).{0,15}(?:下降|下滑|低迷|低(?!于|限|保)|惨淡|掉得|变差|诊断|为什么|怎么了)|诊断.{0,8}(?:视频|作品)"
)
_GOAL = re.compile(
    r"(?:开通|激励|商单|资格).{0,18}(?:还差|达标|缺口|差距|能否申请)|还差.{0,12}(?:播放|粉丝|开通|激励|投稿)"
)
_TRENDS = re.compile(r"掉粉|涨粉|净增粉|粉丝(?:趋势|流失|变化)")
_STRATEGY = re.compile(r"选题建议|内容策略|下期拍什么|下期做什么")
_LIMITATION = re.compile(
    r"无法(?:确认|判断|诊断|分析|核实|评估)|缺少|暂无(?:数据|依据)|请补充|需要补充|尚未核实"
)


def _requires_tool(question: str, answer: str, trigger: re.Pattern[str], topic: str) -> bool:
    """Allow explicitly scoped partial replies, never ignore an unanswered second task."""
    sentences = re.split(r"[。！？；\n]", answer)
    if any(trigger.search(s) and not _LIMITATION.search(s) for s in sentences):
        return True
    return bool(trigger.search(question)) and not any(
        re.search(topic, s) and _LIMITATION.search(s) for s in sentences
    )


def check_evidence_and_tool_preconditions(
    *,
    question: str,
    submission: dict[str, Any],
    citations_map: dict[str, PlatformCitation],
    supported_refs: set[str],
    rewrite_refs: set[str],
    retrieval_traces: list[dict[str, Any]],
    search_rounds: int,
    max_search_rounds: int,
    eligibility_assessments: list[dict[str, Any]],
    diagnosis_reports: list[dict[str, Any]],
    charts: list[dict[str, Any]],
    analytics_counters: dict[str, int],
    active_data_source: str = "platform_simulated",
) -> tuple[list[dict[str, str]], dict[str, str] | None, bool]:
    """Stage 2: check QA evidence sufficiency, scoped abstention, and mandatory analytical tools."""
    issues: list[dict[str, str]] = []
    abstention_gap: dict[str, str] | None = None
    clarify_required = False

    intent = str(submission.get("intent") or "").strip()
    answer_md = str(submission.get("answer_markdown") or "").strip()
    cids = [str(c).strip() for c in (submission.get("citation_ids") or []) if str(c).strip()]

    if intent in QA_INTENTS:
        if is_rewrite_only(supported_refs, rewrite_refs) and intent == "clarification" and not cids:
            clarify_required = True
            return issues, abstention_gap, clarify_required

        gap = detect_single_evidence_gap(
            question=question,
            retrieved_citations=citations_map,
            supported_refs=supported_refs,
            has_retrieval_traces=bool(retrieval_traces),
            has_domain_outputs=bool(eligibility_assessments or diagnosis_reports or charts),
        )
        if gap is not None:
            if not is_recheck_ready(len(retrieval_traces), max_search_rounds):
                clean_clarify = (
                    intent == "clarification"
                    and not cids
                    and gap.reason == "rewrite_unverified"
                    and bool(
                        re.search(
                            r"无法确认|无法确定|没有说明|未说明|暂无依据|证据不足|请补充",
                            answer_md,
                        )
                    )
                    and not re.search(
                        r"\d+(?:\.\d+)?\s*(?:元|条|个|张|套|次|%|MB|GB|小时|分钟|天)",
                        answer_md,
                        re.I,
                    )
                )
                if clean_clarify:
                    return issues, None, False
                issues.append(
                    {
                        "rule": "verify_missing_field",
                        "reason": format_gap_advice(
                            gap,
                            question=question,
                            retrieval_rounds=len(retrieval_traces),
                            max_search_rounds=max_search_rounds,
                        ),
                    }
                )
                return issues, None, False
            # Ready for deterministic scoped abstention: discard unverified claims/paths/numbers.
            abstention_gap = gap.to_dict()
            return issues, abstention_gap, False

        refs = [citations_map[k] for k in cids if k in citations_map]
        p_gaps = detect_partial_gaps(question, refs, has_retrieval_traces=bool(retrieval_traces))
        if err := check_partial_answer_error(p_gaps, answer_md):
            issues.append({"rule": "unsupported_subquestion", "reason": err})

        if (
            len(split_subquestions(question)) == 1
            and check_field_gap(question, refs)
            and not check_field_gap(question, citations_map.values())
        ):
            issues.append(
                {
                    "rule": "missing_field_citation",
                    "reason": "请补上直接说明所问操作与限额的引用。",
                }
            )

        missing = evidence_gaps(question, refs)
        insufficient = not supported_refs.intersection(cids) or bool(missing)
        limitation = re.search(
            r"未(?:提及|说明|明确|提供|查询到|查到|检索到|给出)|没有(?:查到|找到|说明)|缺少|无法(?:确认|判断|确定|核实)|不能确定|不确定|暂无|无权|证据不足|不可见|请补充",
            answer_md,
        )
        requires_evidence = intent in {"platform_guide", "policy_consult"} or search_rounds > 0
        ungrounded_value = bool(
            missing
            and not refs
            and re.search(
                r"\d+(?:\.\d+)?\s*(?:元|条|个|张|套|次|%|MB|GB|小时|分钟|天)",
                answer_md,
                re.I,
            )
        )
        if insufficient and requires_evidence and (not limitation or ungrounded_value):
            issues.append(
                {
                    "rule": "insufficient_evidence",
                    "reason": (
                        "No reliable cited evidence for this question. State explicitly what cannot "
                        "be confirmed (无法确认), omit unsupported values, or retrieve supporting evidence first."
                    ),
                }
            )

    # Validate only deliverable submissions. Scoped abstention above discards the entire draft.
    cited = {cid: citations_map[cid] for cid in cids if cid in citations_map}
    if any(cid not in supported_refs for cid in cids):
        issues.append(
            {
                "rule": "unsupported_citation",
                "reason": "请逐条引用已核验的证据，候选文档不能作为直接依据。",
            }
        )
    if why := check_cited_claims(submission, cited, check_limits=intent in QA_INTENTS):
        issues.append({"rule": "unsupported_cited_claim", "reason": why})
    selected_rules = {str(k).strip() for k in submission.get("rule_ids") or [] if str(k).strip()}
    assessed = {a["rule_id"] for a in eligibility_assessments}
    allowed_rules = assessed or {c.rule_ref for c in cited.values() if c.rule_ref}
    if selected_rules - allowed_rules:
        issues.append(
            {
                "rule": "unverified_rule_id",
                "reason": "规则 ID 必须来自本轮资格评估，或在仅咨询规则时来自所引原文。",
            }
        )

    is_pure_general_chat = (
        intent == "general_chat"
        and not _GOAL.search(question)
        and not _DIAGNOSIS.search(question)
        and not _TRENDS.search(question)
        and not _STRATEGY.search(question)
        and not re.search(r"还差|多少|为什么|下降|下滑|播放量|涨粉|完播|资格|门槛", question)
    )
    is_policy_only_goal = (
        intent != "goal_assessment"
        and not _GOAL.search(question)
        and (
            active_data_source == "kuairec_real"
            or not re.search(
                r"当前账号|实际账号|你的账号|还差|缺口|差距|你已达标|你未达标|你目前(?:已|未)?达标",
                answer_md,
            )
            or bool(re.search(r"无权|越权|权限|仅限已开通|未开通.*不可见", answer_md))
        )
    )
    needs_goal = (
        False
        if (is_pure_general_chat or is_policy_only_goal)
        else (
            intent == "goal_assessment"
            or _requires_tool(question, answer_md, _GOAL, "开通|激励|商单|资格|差距")
        )
    )
    needs_video = (
        False
        if is_pure_general_chat
        else (
            intent == "video_diagnosis"
            or _requires_tool(question, answer_md, _DIAGNOSIS, "视频|作品|播放|点击率|留存|诊断")
        )
    )
    needs_trends = (
        False
        if is_pure_general_chat
        else (
            intent == "account_analysis"
            or _requires_tool(question, answer_md, _TRENDS, "掉粉|涨粉|粉丝")
        )
    )
    needs_strategy = (
        False
        if is_pure_general_chat
        else (
            intent == "content_strategy"
            or _requires_tool(question, answer_md, _STRATEGY, "选题|内容策略|下期")
        )
    )
    has_data_query = int(analytics_counters.get("data_query_called", 0)) > 0
    if needs_goal and not eligibility_assessments:
        issues.append(
            {
                "rule": "missing_eligibility_eval",
                "reason": (
                    "intent='goal_assessment' requires calling evaluate_eligibility(rule_id=...) "
                    "first so all metrics and shortfall numbers are computed deterministically."
                ),
            }
        )
    if (
        needs_video
        and int(analytics_counters.get("video_diagnosis_called", 0)) == 0
        and not has_data_query
    ):
        issues.append(
            {
                "rule": "missing_video_diagnosis_tool",
                "reason": (
                    "intent='video_diagnosis' requires calling analyze_conversion_funnel, "
                    "compare_similar_videos, or a Data Agent query/analysis tool first."
                ),
            }
        )
    if (
        needs_trends
        and int(analytics_counters.get("follower_trends_called", 0)) == 0
        and not has_data_query
    ):
        issues.append(
            {
                "rule": "missing_follower_trends_tool",
                "reason": "intent='account_analysis' requires calling get_follower_trends or a Data Agent trend/query tool first.",
            }
        )
    if (
        needs_strategy
        and int(analytics_counters.get("content_insights_called", 0)) == 0
        and not has_data_query
    ):
        issues.append(
            {
                "rule": "missing_content_insights_tool",
                "reason": "intent='content_strategy' requires calling get_content_insights or analyze_content_categories first.",
            }
        )
    if intent == "data_analysis" and not (
        has_data_query
        or int(analytics_counters.get("video_diagnosis_called", 0)) > 0
        or int(analytics_counters.get("follower_trends_called", 0)) > 0
        or int(analytics_counters.get("content_insights_called", 0)) > 0
    ):
        issues.append(
            {
                "rule": "missing_data_analysis_tool",
                "reason": "intent='data_analysis' requires executing at least one deterministic data query or analytical operator first.",
            }
        )

    return issues, abstention_gap, clarify_required


def check_grounding_numbers_and_claims(
    *,
    question: str,
    submission: dict[str, Any],
    citations_map: dict[str, PlatformCitation],
    eligibility_assessments: list[dict[str, Any]],
    verified_numbers: set[int],
    data_evidences: list[dict[str, Any]] | None = None,
    hypotheses: list[dict[str, Any]] | None = None,
    active_data_source: str = "platform_simulated",
    evidence_store: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    """Stage 3: check time boundaries, hypothetical premises, overclaims, eligibility & data evidences."""
    issues: list[dict[str, str]] = []
    answer_md = str(submission.get("answer_markdown") or "").strip()
    cids = [str(c).strip() for c in (submission.get("citation_ids") or []) if str(c).strip()]
    cited = [citations_map[k] for k in cids if k in citations_map]

    if why := deadline_error(question, answer_md, cited):
        issues.append({"rule": "time_condition", "reason": why})
    time_rule = time_condition(question, cited)
    if time_rule and (why := violation(time_rule, answer_md, question)):
        issues.append({"rule": "time_condition", "reason": why})

    premises = {assess_followers(question, a) for a in eligibility_assessments}
    premises.discard(None)
    if len(premises) == 1:
        premise = premises.pop()
        if premise and (why := violation(premise, answer_md, question)):
            issues.append({"rule": "hypothetical_condition", "reason": why})

    if asserts_cause(_CAUSAL_OVERCLAIM_RE, answer_md):
        issues.append(
            {
                "rule": "causal_overclaim_blocked",
                "reason": (
                    "Diagnosis policy prohibits asserting with certainty that cover or title "
                    "definitely caused a CTR drop. Separate data facts, possible causes, and "
                    "hypotheses to verify (e.g. via A/B testing)."
                ),
            }
        )

    if eligibility_assessments:
        rules = {str(r).strip() for r in submission.get("rule_ids") or [] if str(r).strip()}
        if why := check_eligibility_claims(
            question, answer_md, rules, eligibility_assessments, cited=cited
        ):
            issues.append({"rule": "unverified_eligibility_number", "reason": why})

    ev_list = list(data_evidences or [])
    known_unified = set(citations_map.keys()) | set((evidence_store or {}).keys())
    if ev_list or submission.get("evidence_ids") or active_data_source == "kuairec_real":
        issues.extend(
            check_data_evidence_claims(
                question=question,
                submission=submission,
                data_evidences=ev_list,
                hypotheses=list(hypotheses or []),
                has_kb_citations=bool(cited),
                verified_numbers=verified_numbers,
                active_data_source=active_data_source,
                known_unified_evidence_ids=known_unified,
            )
        )

    return issues
