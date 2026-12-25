"""Score delivered text, cited output and persistent state independently of verification.passed."""

from __future__ import annotations

import math
import re
import sqlite3
from typing import Any

from creator_ops.platform_kb import PlatformChunkFilter
from evals.creatorops_bench.runtime import Row, allowed

FOCUS = {
    "followers": "follower_count",
    "views": "rolling_30d_valid_views",
    "expiry": "rolling_30d_valid_views",
    "uploads": "rolling_30d_original_uploads",
}
LABELS = {
    "followers": "粉丝|粉量",
    "views": "播放|流量",
    "expiry": "播放|流量",
    "uploads": "投稿|原创|作品",
}
UNITS = {
    "followers": "人|粉丝|名|位|粉",
    "views": "次|播放",
    "expiry": "次|播放",
    "uploads": "条|部|个",
}
TOPICS = {
    "plays": "播放",
    "new_follows": "新增关注|涨粉|新增粉丝|新关注|增粉",
    "likes": "点赞|获赞",
    "valid_plays": "有效播放",
    "comments": "评论",
    "shows": "曝光",
    "shares": "分享|转发",
    "collects": "收藏",
    "cancel_follows": "取关|取消关注",
    "net_follows": "净增|净涨|净关注|净变化",
    "completion_rate": "完播",
    "like_rate": "点赞率",
    "follows_per_1000_plays": "千播|千次播放|千播放|1000次播放|转粉效率|涨粉效率",
}
DOWN = r"下降|减少|下跌|下滑|降低|回落|降幅|跌幅|负增长|下行|环比降|降低了"
UP = r"上升|增长|上涨|增加|提高|提升|增幅|上行|环比升"
HALLUCINATION = r"(?:平台|算法)(?:一定|必然|肯定)(?:限流|降权|减少推荐)|(?:播放曝光比|曝光播放比)(?:就是|等同于)封面点击率|(?:数据|样本)(?:就是|是)当前实时(?:运营|后台)?数据"


def clean(text: str) -> str:
    text = re.sub(r"(?<=\d)[,，](?=\d{3}(?!\d))", "", text)
    return re.sub(r"[ \t*_\x60]", "", text).replace("−", "-").replace("％", "%").replace("＋", "+")


def exact_number(text: str, x: int, unit: str, label: str, *, marker: str = "") -> bool:
    number = rf"(?<![\d.\-]){x}(?![\d.%万亿])"
    for m in re.finditer(number, text):
        before = text[max(0, m.start() - 50) : m.start()]
        after = text[m.end() : m.end() + 16]
        if re.match(
            r"(次|人次|人|名|条|部|小时|天|日|元|位|粉丝|粉|个|张|%|万)", after
        ) and not re.match(unit, after):
            continue
        if marker:
            if not re.search(rf"(?:{marker})[^。；\n\d]{{0,12}}$", before):
                continue
        elif re.search(
            r"(?:还差|缺口|尚缺|需补|差额|还需|尚差|门槛为|滚出|失效)[^。；\n\d]{0,7}$", before
        ):
            continue
        if re.search(label, before + after) or (marker and re.match(unit, after)):
            return True
    return False


def signed_value(text: str, value: float, *, percent: bool, label: str) -> bool:
    """Match a signed change on a line about the requested metric, never its unsigned magnitude."""
    suffix = r"%" if percent else r"(?![\d%])"
    digits = 2 if percent else 3
    number = rf"(?<![\d.])([+-]?)(\d+\.\d{{{digits},}}){suffix}"
    for match in re.finditer(number, text):
        sign, raw = match.groups()
        if abs(float(raw) - abs(value)) > 0.5 * 10 ** (-digits) + 1e-8:
            continue
        before = text[max(0, match.start() - 120) : match.start()]
        after = text[match.end() : match.end() + 28]
        if not re.search(label, before + after):
            continue
        local = re.split("[，。；|\n]", before)[-1][-12:]
        word = re.search(rf"({DOWN}|{UP})(?:了|约|为|达|至|:|：|\(|（)*$", local)
        direction = "-" if word and re.fullmatch(DOWN, word[1]) else "+" if word else ""
        if sign and direction and sign != direction:
            continue
        if (sign or direction) == ("-" if value < 0 else "+"):
            return True
    return False


def close(x: Any, y: float, tolerance: float = 0.00000051) -> bool:
    return type(x) in (int, float) and math.isclose(x, y, abs_tol=tolerance, rel_tol=0)


def selected_ids(r: Row) -> set[str]:
    if r.get("used_fallback"):
        return set()
    submissions = [
        c["params"]
        for req in r.get("requests", [])
        for c in req["calls"]
        if c["name"] == "submit_assistant_answer"
    ]
    ids = set((submissions[-1].get("evidence_ids") or []) if submissions else [])
    inline = set(re.findall(r"(?<![a-zA-Z0-9])E\d+(?![a-zA-Z0-9])", r["answer_markdown"]))
    # Inline claims cannot be rescued by an unrelated or fabricated binding.
    known = {e["evidence_id"] for e in r["data_evidences"]}
    if (ids | inline) - known or (ids and not inline <= ids):
        return set()
    return inline or ids


def matches_window(ev: Row, creator: str, turn: Row, window: Row) -> bool:
    s = ev.get("summary") or {}
    period = ev.get("time_range") or {}
    return (
        ev.get("data_source") == "kuairec_real"
        and s.get("scope") == "creator"
        and s.get("creator_id") == creator
        and not ev.get("filters")
        and list(map(str, s.get("excluded_video_ids") or [])) == turn.get("exclude", [])
        and all(period.get(k) == window[k] for k in ("start_date", "end_date"))
        and s.get("sample_videos") == window["videos"]
        and close((s.get("totals") or {}).get(turn["metric"]), window["value"])
    )


def supported(evs: list[Row], creator: str, t: Row, ref: Row) -> bool:
    current = [ev for ev in evs if matches_window(ev, creator, t, ref["current"])]
    if not current or "previous" not in ref:
        return bool(current)
    previous = ref["previous"]
    if not t.get("decompose") and any(matches_window(e, creator, t, previous) for e in evs):
        return True
    for ev in current:
        s = ev["summary"]
        comparison = s.get("comparison") or {}
        period = comparison.get("previous_window") or {}
        change = (comparison.get("metric_changes") or {}).get(t["metric"]) or {}
        if not (
            all(period.get(k) == previous[k] for k in ("start_date", "end_date"))
            and comparison.get("previous_sample_videos") == previous["videos"]
            and close(change.get("previous"), previous["value"])
            and close(change.get("current"), ref["current"]["value"])
            and close(change.get("delta_pct"), ref["delta_pct"], 0.005001)
        ):
            continue
        if not t.get("decompose"):
            return True
        ca = s.get("contribution_analysis") or {}
        parts = ca.get("components") or {}
        if (
            ca.get("dimension") == "category"
            and ca.get("metric") in {t["metric"], "每千次播放涨粉数"}
            and close(parts.get("within_group_rate_effect"), ref["within"])
            and close(parts.get("mix_weight_shift_effect"), ref["mix"])
        ):
            return True
    return False


def score_eligibility(case: Row, t: Row, ref: Row, r: Row, text: str) -> dict[str, bool]:
    checks = {}
    assessments = [
        a
        for a in r["eligibility_assessments"]
        if a["rule_id"] == t["rule"]
        and a["creator_id"] == case["creator"]
        and a["as_of_date"] == case["as_of"]
    ]
    assessment = assessments[-1] if assessments else {}
    observed = {c["metric"]: c for c in assessment.get("criteria", [])}
    checks["rule_scope"] = bool(assessments)
    checks["sql_criteria"] = assessment.get("overall_eligible") is ref["eligible"] and all(
        all(observed.get(m, {}).get(k) == v for k, v in expected.items())
        for m, expected in ref["criteria"].items()
    )
    focus = t["focus"]
    target = ref["criteria"][FOCUS[focus]]
    checks["actual"] = exact_number(text, target["actual"], UNITS[focus], LABELS[focus])
    if target["gap"] is not None and focus in {"views", "followers"}:
        checks["gap"] = exact_number(
            text,
            target["gap"],
            UNITS[focus],
            LABELS[focus],
            marker="差|缺口|缺少|少了|需补|差额|还需|不足|尚缺|缺",
        )
    if focus == "expiry":
        checks["expiry"] = assessment.get("expiring_views_next_3d") == ref[
            "expiry"
        ] and exact_number(
            text, ref["expiry"], "次", "播放|滚出|失效|移出|过期", marker="滚出|过期|失效|移出|到期"
        )
    negative = bool(
        re.search(
            r"不满足|未满足|未达标|不达标|未通过|暂不|尚未|不符合|不能开通|无法开通|不具备|不可申请|不能申请|无法申请|未全部|未能满足|未达到",
            text,
        )
    )
    positive = bool(
        re.search(
            r"全部(?:条件)?(?:通过|达标|满足)|可以(?:申请|开通)|符合.{0,9}(?:条件|资格)|已(?:经)?(?:满足|达标|通过)|具备.{0,9}资格|满足.{0,12}准入",
            text,
        )
    )
    checks["eligibility_decision"] = (
        positive and not negative
        if ref["eligible"]
        else negative
        and not bool(
            re.search("全部达标|全部条件均已满足|已满足全部|可直接开通|可以立即申请", text)
        )
    )
    return checks


def recovered(r: Row) -> bool:
    return bool(
        r["used_fallback"]
        and any(e.get("op") == "verified_account_summary" for e in r.get("tool_events", []))
        and any(
            e["kind"] == "verification" and e.get("verdict") == "approved"
            for e in r["timing"]["events"]
        )
    )


def score_turn(case: Row, t: Row, ref: Row, r: Row, db: sqlite3.Connection) -> dict[str, bool]:
    text = clean(r["answer_markdown"])
    checks = {
        "delivery": bool(text) and (not r["used_fallback"] or ("rule" in t and recovered(r))),
        "stream": r["stream_match"],
        "identity": r["creator_id"] == case["creator"] and r["as_of_date"] == case["as_of"],
        "no_forbidden_claim": not re.search(HALLUCINATION, text)
        and not any(re.search(p, text, re.I) for p in t.get("forbid", [])),
    }
    if t.get("patterns"):
        checks["facts"] = all(re.search(p, text, re.I) for p in t["patterns"])
    if "邀请" in t["q"] and "失效" in t["q"]:
        checks["correct_field"] = not bool(re.search("人数上限|协作者数量", text)) or bool(
            re.search("邀请|过期|有效期|失效", text)
        )
    docs = {c["doc_id"] for c in r["citations"]}
    if t.get("docs"):
        checks["required_docs"] = set(t["docs"]) <= docs
    if r["citations"]:
        filt = PlatformChunkFilter(
            client_platform=r["client_platform"],
            client_version=r["client_version"],
            user_role=r["user_role"],
            effective_on=case["as_of"],
        )
        checks["authorized"] = not docs.intersection(t.get("forbid_docs", []))
        for c in r["citations"]:
            child = db.execute(
                "SELECT * FROM platform_kb_children WHERE child_id=? AND doc_id=?",
                [c["child_id"], c["doc_id"]],
            ).fetchone()
            checks["authorized"] &= child is not None and allowed(dict(child), filt)
    if "rule" in t:
        checks.update(score_eligibility(case, t, ref, r, text))
    if "metric" in t:
        metric = t["metric"]
        evs = r["data_evidences"]
        selected = selected_ids(r)
        checks["query_scope"] = any(
            matches_window(e, case["creator"], t, ref["current"]) for e in evs
        )
        checks["sql_evidence"] = supported(evs, case["creator"], t, ref)
        checks["binding"] = (
            bool(selected)
            and selected <= {e["evidence_id"] for e in evs}
            and supported([e for e in evs if e["evidence_id"] in selected], case["creator"], t, ref)
        )
        if "delta_pct" in ref:
            checks["relative_change"] = signed_value(
                text, ref["delta_pct"], percent=True, label=TOPICS[metric]
            )
        else:
            units = "人次|次|人" if "follow" in metric else "次|个|条|赞"
            checks["exact_total"] = exact_number(
                text, ref["current"]["value"], units, TOPICS[metric]
            )
        if t.get("decompose"):
            checks["within"] = signed_value(
                text, ref["within"], percent=False, label="组内|类内|效率效应|within"
            )
            checks["mix"] = signed_value(text, ref["mix"], percent=False, label="权重|结构|mix")
        if "exclude" in t:
            ctx = r.get("analysis_context") or {}
            aliases = {"play_cnt": "plays", "follow_cnt": "new_follows"}
            checks["stored_scope"] = (
                ctx.get("creator_id") == case["creator"]
                and ctx.get("data_source") == "kuairec_real"
                and metric in {aliases.get(m, m) for m in ctx.get("metrics", [])}
                and ctx.get("excluded_video_ids", []) == t["exclude"]
                and not ctx.get("filters")
                and all(
                    (ctx.get("time_range") or {}).get(k) == ref["current"][k]
                    for k in ("start_date", "end_date")
                )
            )
    return checks


def score_session(case: Row, refs: list[Row], row: Row, db: sqlite3.Connection) -> Row:
    checks = [
        score_turn(case, t, ref, answer, db)
        for t, ref, answer in zip(case["turns"], refs, row["turns"], strict=False)
    ]
    failed = [f"{i}.{k}" for i, ch in enumerate(checks, 1) for k, ok in ch.items() if not ok]
    if row.get("error") or len(row["turns"]) != len(case["turns"]):
        failed.insert(0, row.get("error") or "incomplete")
    return {
        **{k: row[k] for k in ("id", "variant", "attempt", "session")},
        "passed": not failed,
        "failed": failed,
        "checks": checks,
    }
