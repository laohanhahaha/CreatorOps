"""Bind structured navigation and explicit policy claims to their own evidence."""

from __future__ import annotations

import re
from typing import Any

from creator_ops.platform_kb.types import PlatformCitation
from creator_ops.retrieval import mentioned_refs, normalize
from creator_ops.retrieval.evidence import relevant_to_part

_FORMAT = re.compile(r"(?<![a-z])(?:srt|vtt|ass|ssa|sub|ttml|sbv|lrc)(?![a-z])", re.I)
_NEGATIVE = re.compile(r"不支持|不允许|禁止|不能|无法上传|不可以")
_LIMIT = re.compile(
    r"(?:最多|上限(?:为|是)?|至少|不得超过|不超过|仅限|只能(?:加|上传)?)(\d+)(名|人|位|次|条|份|套|张|个|[kmg]b)",
    re.I,
)


def _path(text: str) -> str:
    return re.sub(r"\s+", "", text).replace("＞", ">").replace("→", ">")


def _matches_format(term: str, claim: str, sources: list[PlatformCitation]) -> bool:
    # Assert only explicit support/denial. An omitted file type is not proof of a ban.
    if not re.search(r"支持|允许|可以|上传|禁止|不能|格式", claim):
        return True
    negative = bool(_NEGATIVE.search(claim))
    for source in sources:
        for clause in re.split(r"[。；，\n]", source.parent_content):
            if term.casefold() not in {v.casefold() for v in _FORMAT.findall(clause)}:
                continue
            if re.search(r"支持|允许|可以|上传|禁止|不能|格式", clause) and negative == bool(
                _NEGATIVE.search(clause)
            ):
                return True
    return False


def check_cited_claims(
    submission: dict[str, Any],
    cited: dict[str, PlatformCitation],
    *,
    check_limits: bool,
) -> str | None:
    paths = {_path(source.entry_path) for source in cited.values() if source.entry_path}
    if any(_path(str(p)) not in paths for p in submission.get("entry_paths") or []):
        return "操作入口必须逐项来自所引用文档的 entry_path。"
    answer = str(submission.get("answer_markdown") or "")
    for path in re.findall(r"[「『\x60]([^」』\x60\n]+[>＞→][^」』\x60\n]+)[」』\x60]", answer):
        # Skip numeric transitions (with commas/units), dates, version arrows, SQL/code or prose arrows (not UI nav paths).
        if any(ch in path for ch in ("(", ")", "=", "~", ":", "：", "，", ",", ";", "；")):
            continue
        if re.fullmatch(
            r"\s*(?:v\d+(?:\.\d+)?|\d{4}-\d{2}-\d{2}|[+−-]?\d[\d,]*(?:\.\d+)?(?:[%％万亿千百次人名条天日秒分元倍]|px|MB|GB)?)"
            r"(?:\s*[>＞→]\s*(?:v\d+(?:\.\d+)?|\d{4}-\d{2}-\d{2}|[+−-]?\d[\d,]*(?:\.\d+)?(?:[%％万亿千百次人名条天日秒分元倍]|px|MB|GB)?))+\s*",
            path,
            re.I,
        ):
            continue
        if re.fullmatch(r"\s*[a-zA-Z_\u4e00-\u9fff]{1,12}\s*[>＞]\s*[+−-]?\d[\d.,%％万次人条天]*\s*", path):
            continue
        # Only treat `A > B` as a UI navigation path when segments look like concise menu names (not long prose sentences)
        segs = [s.strip() for s in re.split(r"[>＞→]", path) if s.strip()]
        if len(segs) < 2 or any(len(s) > 18 for s in segs):
            continue
        if not cited and not re.search(r"创作|中心|后台|设置|管理|主页|我的|收益|作品|投稿|评论|数据|发布|账号|入口|菜单|页面|工具", path):
            continue
        if not any(
            _path(path) in _path(c.entry_path) or _path(path) in _path(c.parent_content)
            for c in cited.values()
        ):
            return "正文中的操作路径缺少对应引用，请使用文档中明确给出的路径。"
    if not cited:
        return None
    # An inline reference after punctuation belongs to the preceding sentence.
    answer = re.sub(r"([。！？；])\s*((?:\[P\d+-C\d+\]\s*)+)", r"\2\1", answer)
    for sentence in re.split(r"[。！？；\n]", answer):
        refs = mentioned_refs(sentence)
        sources = [cited[ref] for ref in refs if ref in cited] if refs else list(cited.values())
        body = re.sub(r"\[?P\d+-C\d+\]?", "", sentence)
        if (
            refs
            and body.strip()
            and not all(relevant_to_part(body, c, semantic=True) for c in sources)
        ):
            return "正文操作对象与对应编号的原文不一致，请按子问分别引用。"
        for clause in re.split(r"[，,]", body):
            if any(not _matches_format(term, clause, sources) for term in _FORMAT.findall(clause)):
                return "字幕格式或支持与否缺少对应编号的明确依据。"
        if check_limits:
            for amount, unit in _LIMIT.findall(normalize(body)):
                unit_re = "[名人位]" if unit in "人名位" else re.escape(unit)
                if not any(
                    re.search(rf"(?<!\d){amount}{unit_re}", normalize(src.parent_content), re.I)
                    for src in sources
                ):
                    return "该限额和单位未出现在对应引用中，请核对原文。"
    return None
