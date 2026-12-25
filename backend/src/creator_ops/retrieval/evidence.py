"""Deterministic evidence sufficiency, field-gap detection, rewrite verification, and abstention."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from creator_ops.platform_kb.evidence import evidence_gaps, specific_field_gap
from creator_ops.platform_kb.types import PlatformCitation

from .planning import extract_terms, split_subquestions

QA_INTENTS: frozenset[str] = frozenset(
    {"platform_guide", "policy_consult", "clarification", "out_of_scope"}
)

_FIELDS: tuple[tuple[str, str, str], ...] = (
    (
        r"(?:人工|手动|客服).{0,6}(?:补回|恢复|找回|返还|回补)|(?:恢复|补回|找回|回补).{0,6}(?:播放|数据)",
        r"次",
        "人工恢复次数",
    ),
    (r"改稿|修改稿件|返修", r"轮|次", "改稿次数"),
    (r"截图|附件|证明材料", r"[kmg]b|兆", "附件大小上限"),
    (r"邀请(?:链接|函|码)", r"分钟|小时|天|日", "邀请有效期"),
    (r"原路退回|退款|退回到账|退回时间", r"分钟|小时|天|工作日", "款项退回时限"),
    (r"观看|看满|看够", r"秒|分钟", "观看时长要求"),
    (r"历史版本|版本记录|旧版本", r"份|个|版", "历史版本保留数量"),
    (r"看板|卡片", r"张|个", "看板卡片数量"),
    (r"协作者|协作人", r"人|名|个|位", "协作者人数上限"),
    (r"重提|重新提交|再次提交", r"次", "重新提交次数"),
    (r"替换|换源文件|更换成片", r"次", "替换次数"),
)
_NUM = r"(?:\d+(?:\.\d+)?|[一二两三四五六七八九十百]+)"

REWRITE_ADVICE = (
    "仅改写后的解释有依据。若与原问题相符，以‘如果你指的是…，’开头，明确写出原文中的适用对象，"
    "只引用核验通过的编号，并请用户确认。否则以 clarification 提交，不引用、不提供结论。"
)


@dataclass(frozen=True, slots=True)
class EvidenceGap:
    """Explicit operation/unit evidence gap; never infers a ban from missing documentation."""

    reason: str
    field: str

    def message(self) -> str:
        if self.reason == "rewrite_unverified":
            return (
                "现有资料无法确认你说的具体规则。请补充操作对象或页面名称，我可以按对应功能再核对。"
            )
        return (
            f"根据当前账号和客户端版本适用的资料，暂时无法确认{self.field}。"
            "建议向平台客服核实，或提供相关页面的提示文字，我可以再帮你核对。"
        )

    def to_dict(self) -> dict[str, str]:
        return {"reason": self.reason, "field": self.field}


def check_field_gap(part: str, citations: Iterable[PlatformCitation]) -> EvidenceGap | None:
    """Require the queried operation and its limit/unit in the same clause."""
    citations = tuple(citations)
    if missing := specific_field_gap(part, [c.parent_content for c in citations]):
        return EvidenceGap("missing_field", missing)
    for subject, units, label in _FIELDS:
        if not re.search(subject, part):
            continue
        if not re.search(
            rf"(?:几|多少)\s*(?:个)?(?:{units})|(?:次数|人数|大小|份数|轮数|有效期).{{0,5}}(?:上限|多久|多少|限制|几)",
            part,
            re.I,
        ):
            continue
        value = rf"{_NUM}\s*(?:个)?(?:{units})|不限次数|不设上限|无上限|无限次|不限量"
        ban = rf"(?:禁止|不得|不能|不支持|不允许|无法).{{0,6}}(?:{subject})|(?:{subject}).{{0,4}}(?:不被允许|已禁止)"
        for cit in citations:
            for clause in re.split(r"[。；;，,\n]", cit.parent_content):
                if re.search(subject, clause) and (
                    re.search(value, clause, re.I) or re.search(ban, clause)
                ):
                    return None
        return EvidenceGap("missing_field", label)
    return None


# Concrete objects should not match a different document via generic terms such as “支持”.
_OBJECTS = (
    r"字幕|\b(?:vtt|srt)\b",
    r"举报|删除评论",
    r"屏蔽词|关键词|敏感词",
    r"移除粉丝|移粉|移除关注者|移出粉丝",
    r"协作人|协作者",
    r"创作激励|激励计划",
    r"定时发布|预约上线",
    r"星火商单|商单合作",
)


def relevant_to_part(part: str, cit: PlatformCitation, *, semantic: bool = False) -> bool:
    source = cit.doc_title + " " + cit.parent_content
    objects = [pattern for pattern in _OBJECTS if re.search(pattern, part, re.I)]
    if objects:
        return any(re.search(pattern, source, re.I) for pattern in objects)
    # For a single conversational question the cross-encoder may be the only anchor.
    return semantic or bool(extract_terms(part) & extract_terms(source))


def compute_subquestion_coverage(
    question: str,
    citations: dict[str, PlatformCitation],
    *,
    supported_refs: set[str] | None = None,
    rewrite_refs: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Build structured per-subquestion coverage distinguishing candidate, supported, and rewrite refs."""
    sup = supported_refs or set()
    rew = rewrite_refs or set()
    parts = split_subquestions(question)
    matrix: list[dict[str, Any]] = []
    for part in parts:
        matched_refs: list[str] = []
        for cid, cit in citations.items():
            if not relevant_to_part(part, cit, semantic=len(parts) == 1 and cid in sup):
                continue
            if not evidence_gaps(part, [cit]):
                matched_refs.append(cid)
        grounded = [
            r for r in matched_refs if r in sup and not check_field_gap(part, [citations[r]])
        ]
        part_supported = [r for r in grounded if r not in rew]
        part_rewrite = [r for r in grounded if r in rew]
        gap = check_field_gap(part, [citations[r] for r in grounded])
        if gap is not None:
            status = "missing_field"
        elif part_supported:
            status = "supported"
        elif part_rewrite:
            status = "rewrite_only"
        elif matched_refs:
            status = "candidate_only"
        else:
            status = "insufficient"
        matrix.append(
            {
                "part": part,
                "refs": matched_refs,
                "supported_refs": part_supported,
                "rewrite_refs": part_rewrite,
                "missing_field": gap.field if gap else None,
                "status": status,
            }
        )
    return matrix


def detect_single_evidence_gap(
    *,
    question: str,
    retrieved_citations: dict[str, PlatformCitation],
    supported_refs: set[str],
    has_retrieval_traces: bool,
    has_domain_outputs: bool,
) -> EvidenceGap | None:
    """Detect whether a single-part knowledge query lacks verified direct evidence."""
    if not has_retrieval_traces or has_domain_outputs:
        return None
    parts = split_subquestions(question)
    weak_single = len(parts) == 1 and not supported_refs
    if not retrieved_citations or weak_single:
        field = (
            "所问功能的入口或操作步骤"
            if re.search("入口|页面|按键|按钮|在哪|哪里|怎么操作", question)
            else "所问的具体规则"
        )
        if len(parts) == 1:
            if detail := check_field_gap(parts[0], ()):
                field = detail.field
            elif re.search("移除|移粉|移出", question) and re.search("关注者|粉丝|移粉", question):
                field = "移除粉丝的操作入口"
        if weak_single and field == "所问的具体规则":
            return EvidenceGap("rewrite_unverified", field)
        return EvidenceGap("no_candidates" if not retrieved_citations else "missing_field", field)
    if len(parts) != 1 or re.search(
        r"以及|并且|另外|同时|还想|还有|顺便|[，,].{0,10}(?:怎么|如何|能否|可否|是否)",
        question,
    ):
        return None
    return check_field_gap(
        parts[0], [c for k, c in retrieved_citations.items() if k in supported_refs]
    )


def is_recheck_ready(retrieval_rounds: int, max_search_rounds: int) -> bool:
    return retrieval_rounds >= min(2, max_search_rounds)


def detect_partial_gaps(
    question: str,
    citations: Iterable[PlatformCitation],
    *,
    has_retrieval_traces: bool,
) -> list[EvidenceGap]:
    if not has_retrieval_traces:
        return []
    parts = split_subquestions(question)
    if len(parts) < 2:
        return []
    sources = tuple(citations)
    return [gap for part in parts if (gap := check_field_gap(part, sources))]


def check_partial_answer_error(gaps: list[EvidenceGap], answer: str) -> str | None:
    """Verify compound answers hedge unsupported subquestions without guessing or inferring bans."""
    cleaned = re.sub(r"[ \t*_]+", "", answer)
    for gap in gaps:
        subject, units, _ = next(spec for spec in _FIELDS if spec[2] == gap.field)
        clauses = [
            s
            for s in re.split(r"[。；;！？\n]", cleaned)
            if gap.field in s or re.search(subject, s)
        ]
        hedged = r"无法确认|无法确定|不能确认|不确定|查不到|未(?:明确|说明|给出|提及|查到|检索到|规定)|没有(?:查到|找到|说明|明确|提供|规定|写明)|缺少|暂无依据|证据不足"
        claim = rf"(?:{_NUM})(?:个)?(?:{units})|不支持|不允许|不能申请|禁止|不存在|没有.{{0,12}}(?:机制|渠道|入口)"
        if not any(re.search(hedged, c) for c in clauses) or any(
            re.search(claim, c, re.I) for c in clauses
        ):
            return (
                f"缺少{gap.field}的依据。保留其他有据的答案，单独写‘{gap.field}无法确认’，"
                "不要给出数字或断言禁止。"
            )
    return None


def verify_rewrite_support(question: str, ref: PlatformCitation) -> bool:
    """Validate that a rewritten query's hit preserves original units, object class, and anchor."""
    if check_field_gap(question, [ref]):
        return False
    for unit in re.findall(
        rf"(?:几|多少|{_NUM})\s*(?:个)?(次|名|人|位|张|套|份|台|轮|条|段|篇|封)", question
    ):
        units = "[名人位]" if unit in "名人位" else unit
        if not re.search(rf"{_NUM}\s*(?:个)?{units}|不限{units}数", ref.parent_content):
            return False
    if re.search(r"软件|插件|工具|AI\s*剪辑", question, re.I) and not re.search(
        r"软件|插件|工具|AI\s*剪辑", ref.doc_title + ref.parent_content, re.I
    ):
        return False
    return any(item["refs"] for item in compute_subquestion_coverage(question, {"candidate": ref}))


def is_rewrite_only(supported_refs: set[str], rewrite_refs: set[str]) -> bool:
    return bool(rewrite_refs) and not (supported_refs - rewrite_refs)


def check_conditional_answer(
    *,
    question: str,
    citation_ids: list[str],
    answer_markdown: str,
    retrieved_citations: dict[str, PlatformCitation],
    rewrite_refs: set[str],
) -> bool:
    """Require explicit conditional framing ('如果你指的是<原文对象>...') for rewrite-only hits."""
    if not citation_ids or not set(citation_ids) <= rewrite_refs:
        return False
    lead = re.match(
        r"(?:如果|若|假如)([^，,。！？\n]{2,90})[，,：:]",
        re.sub(r"[\s*_]+", "", answer_markdown),
    )
    if not lead:
        return False
    subject = re.sub(r"^(?:您|你)?(?:说|问|指)的(?:是)?", "", lead.group(1))
    terms = extract_terms(subject) - extract_terms(question)
    return any(
        cid in retrieved_citations
        and bool(terms & extract_terms(retrieved_citations[cid].parent_content))
        for cid in citation_ids
    )


def format_gap_advice(
    gap: EvidenceGap,
    *,
    question: str,
    retrieval_rounds: int,
    max_search_rounds: int,
) -> str:
    if not is_recheck_ready(retrieval_rounds, max_search_rounds):
        if len(split_subquestions(question)) == 1:
            return (
                f"尚缺{gap.field}的直接依据。请补查一次，将口语名称改写成平台业务术语作为主查询。"
                "保留操作和限制条件。名称有歧义时，换一个尚未验证的解释，不要只是同义改写。"
                "例如添加、邀请、授权的对象可能是团队协作者，开关、安装的对象可能是软件工具。"
                "用户已明确对象时不可切换。新解释仍需用户确认。"
            )
        return f"尚缺{gap.field}的直接依据，请用近义词补查一次。不要用其他操作的数字推断。"
    return (
        f"补查后仍缺{gap.field}的直接依据。停止检索，单独调用 submit_assistant_answer 明确无法确认，"
        "引用和入口留空。未查到不等于不存在。"
    )
