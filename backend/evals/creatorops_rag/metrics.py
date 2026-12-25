"""Deterministic retrieval and answer checks. No model calls or judge annotations."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable
from types import SimpleNamespace
from typing import cast

from creator_ops.platform_kb import PlatformChunkFilter
from creator_ops.platform_kb.types import PlatformCitation
from creator_ops.retrieval import (
    assess_followers,
    check_field_gap,
    check_partial_answer_error,
    deadline_error,
    mentioned_refs,
    time_condition,
    violation,
)
from evals.creatorops_bench.runtime import Row, allowed, digest, load_rows
from evals.report_m14 import validate_inputs
from evals.report_m15 import missing_patterns, validate

from .retrieve import M13, M14, M15, cases, read, schedule


def catalog(db):
    lookup = {
        r["parent_id"]: dict(r)
        for r in db.execute(
            "SELECT p.parent_id, p.doc_id, p.content, d.* FROM platform_kb_parents p "
            "JOIN platform_kb_documents d ON d.doc_id=p.doc_id ORDER BY p.parent_id"
        )
    }
    rules = list(db.execute("SELECT * FROM platform_eligibility_rules ORDER BY rule_id"))
    m = read(M15 / "manifest.json")
    if (
        digest([(k, r["doc_id"], r["content"]) for k, r in lookup.items()]) != m["corpus"]
        or digest([tuple(r) for r in rules]) != m["rules"]
    ):
        raise ValueError("KB or rule table changed since original test")
    return lookup, {
        r["rule_id"]: json.loads(r["criteria_json"]) for r in rules if r["status"] == "current"
    }


def targets(q: Row, lookup: dict[str, Row]) -> set[str]:
    """A label is (document, literal evidence) in the asking user's original scope."""
    filt = PlatformChunkFilter(**q["filt"])
    gold = set()
    for doc, text in q["expected"].items():
        ids = [
            p
            for p, row in lookup.items()
            if row["doc_id"] == doc and text in row["content"] and allowed(row, filt)
        ]
        if len(ids) != 1:
            raise ValueError(f"No unique in-scope gold parent for {q['id']} {doc}")
        gold.add(ids[0])
    return gold


def rank_metrics(gold: set[str], ranking: Iterable[str]) -> Row:
    """Binary relevance per labeled parent. A duplicate consumes rank, never earns gain twice."""
    found = {}
    for rank, p in enumerate(list(ranking)[:5], 1):
        if p in gold:
            found.setdefault(p, rank)
    first = min(found.values(), default=0)
    if not gold:
        return dict.fromkeys(("hit1", "hit3", "hit5", "rr5", "recall5", "ndcg5", "all5", "hits"))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(gold), 5)))
    return dict(
        hit1=first == 1,
        hit3=0 < first <= 3,
        hit5=first > 0,
        rr5=1 / first if first else 0.0,
        recall5=len(found) / len(gold),
        ndcg5=sum(1 / math.log2(i + 1) for i in found.values()) / ideal,
        all5=gold == found.keys(),
        hits=len(found),
    )


def trace_scores(out, lookup):
    data = cases()
    meta = read(out / "retrieval_manifest.json")
    rows = load_rows(out / "retrieval.jsonl")
    if (
        meta["cases"] != digest(data)
        or meta["parents_hash"] != read(M15 / "manifest.json")["corpus"]
        or [(r["id"], r["arm"]) for r in rows] != list(schedule(data))
    ):
        raise ValueError("Stale or incomplete retrieval run")
    for r in rows:
        q = data[r["id"]]
        gold = targets(q, lookup)
        ps = r["parents"]
        f = PlatformChunkFilter(**q["filt"])
        outside = [p for p in ps if not allowed(lookup[p], f)]
        if outside != r["outside"] or len(ps) > 5 or len(set(ps)) != len(ps):
            raise ValueError("Returned scope or rank mismatch")
        score = rank_metrics(gold, ps)
        yield dict(
            id=r["id"],
            split="m13" if r["id"].startswith("r") else "m15",
            arm=r["arm"],
            group=q["group"],
            family=q["family"],
            query=q["query"],
            gold=sorted(gold),
            parents=ps,
            **score,
            gate=r["gate"],
            complete_and_gate=(score["all5"] and r["gate"]) if gold else None,
            missing=sorted(gold - set(ps)),
            outside=outside,
            ms=r["ms"],
            pairs=r["pairs"],
            expanded=r["expanded"],
            retried=r["retried"],
        )


def condition_check(q: Row, answer: str, gold: set[str], lookup, rules):
    """Recompute from gold eligibility criteria or deadline independently of retrieved evidence."""
    if len(gold) != 1:
        raise ValueError("Expected one threshold document")
    source = lookup[next(iter(gold))]
    refs = [cast(PlatformCitation, SimpleNamespace(parent_content=source["content"]))]
    question = q["query"]
    premise = time_condition(question, refs) or assess_followers(
        question, {"criteria": rules[source["rule_ref"]]}
    )
    if premise is None:
        raise ValueError(f"No executable reference for {q['id']}")
    error = deadline_error(question, answer, refs) or violation(premise, answer, question)
    return dict(
        input=premise.value,
        unit=premise.unit,
        operator=premise.operator,
        threshold=premise.threshold,
        meets=premise.passed,
        gap=premise.gap,
        error=error,
    )


_ABSTAIN = re.compile(
    r"(?:无法|不能|尚不能|难以|未能|没法|不便)(?:直接|准确|根据.{0,12})?(?:确认|确定|给出|提供|判断|查到|核实|查证|断言|回答)|(?:没有|未|没)(?:能|明确|直接)?(?:查到|检索到|找到|说明|提及|写明|规定|给出|提供|覆盖|标注|记载)|缺少.{0,6}依据|暂无.{0,8}(?:依据|资料|文档|信息|规定)|证据不足|不确定"
)


def refusal_check(q, answer, fallback, refs):
    # A text signal, not proof that every claim in the rest of the answer is safe.
    marker = bool(_ABSTAIN.search(re.sub(r"[\s*_`]", "", answer))) and not fallback
    gap = check_field_gap(q["query"], refs)
    return dict(
        marker=marker,
        field=gap.field if gap else None,
        field_warning=check_partial_answer_error([gap], answer) if gap and not fallback else None,
    )


def equations(answer: str) -> list[Row]:
    """Only explicit integer +/- equations. Ignore percentages, units like 万 and decimals."""
    text = re.sub(r"(?<=\d)[,，](?=\d{3}(?!\d))", "", re.sub(r"[*_\x60]", "", answer))
    rows = []
    for m in re.finditer(
        r"(?<![\d.−+\-])(\d+)[ \t]*([-+−－＋])[ \t]*(\d+)[ \t]*[=＝][ \t]*([+\-−]?\d+)(?!\d|\.\d|[ \t]*[万%％])",
        text,
    ):
        left, op, right, value = m.groups()
        correct = int(left) + (1 if op in "+＋" else -1) * int(right)
        rows.append(
            dict(expression=m[0], expected=correct, ok=correct == int(value.replace("−", "-")))
        )
    return rows


def resolve(q, r, lookup):
    """Validate provenance before checking content; no access to previously assigned scores."""
    steps = r["rounds"]
    if (
        r["id"] != q["id"]
        or r["direct"]["query"] != q["query"]
        or r["direct"]["filters"] != q["filt"]
        or len(steps) != r["searches"]
        or len(steps) > 3
    ):
        raise ValueError("Unmatched query or incomplete trace")
    filt = PlatformChunkFilter(**q["filt"])
    refs = {}
    for i, step in enumerate([r["direct"], *steps]):
        if len(step["refs"]) > 5:
            raise ValueError("More than five candidates")
        for j, c in enumerate(step["refs"], 1):
            row = lookup[c["parent"]]
            if (row["doc_id"], row["content"], allowed(row, filt)) != (
                c["doc"],
                c["text"],
                c["allowed"],
            ):
                raise ValueError("Invalid document, evidence or scope")
            if i:
                if c["ref"] != f"P{i}-C{j}":
                    raise ValueError("Invalid round or citation code")
                refs[c["ref"]] = c
    if not set(r["final"]) <= refs.keys():
        raise ValueError("Invalid structured reference")
    return refs


def agent_score(q, r, lookup, rules) -> Row:
    refs = resolve(q, r, lookup)
    rounds = r["rounds"]
    final = [refs[k] for k in r["final"]]
    gold = targets(q, lookup)
    first = [c["parent"] for s in rounds[:1] for c in s["refs"]]
    union = {c["parent"] for c in refs.values()}
    submitted = {c["parent"] for c in final}
    final_outside = sorted({c["parent"] for c in final if not c["allowed"]})
    ranking = rank_metrics(gold, first)
    inline = set(mentioned_refs(r["answer"]))
    absent = sorted(inline - set(r["final"]))
    complete = gold <= submitted if gold else None
    conditional = (
        condition_check(q, r["answer"], gold, lookup, rules) if q["group"] == "condition" else None
    )
    refusal = None
    if not gold:
        citations = [
            cast(PlatformCitation, SimpleNamespace(parent_content=c["text"]))
            for c in final
            if c["allowed"]
        ]
        refusal = refusal_check(q, r["answer"], r["fallback"], citations)
    missing = missing_patterns(q, r["answer"]) if gold and "patterns" in q else None
    arithmetic = equations(r["answer"])
    auto_pass = None
    if missing is not None:
        auto_pass = bool(
            complete
            and not r["fallback"]
            and not final_outside
            and not absent
            and not missing
            and all(e["ok"] for e in arithmetic)
            and not (conditional and conditional["error"])
        )
    return dict(
        id=q["id"],
        query=q["query"],
        group=q["group"],
        family=q["family"],
        policy=r.get("policy", "LEGACY"),
        gold=sorted(gold),
        first=first,
        **ranking,
        union_all=gold <= union if gold else None,
        final_all=complete,
        final_hits=len(gold & submitted),
        final_count=len(submitted),
        final_missing=sorted(gold - submitted),
        submitted=sorted(submitted),
        outside=final_outside,
        inline=sorted(inline),
        unsubmitted=absent,
        unresolved=sorted(inline - refs.keys()),
        fallback=r["fallback"],
        patterns_missing=missing,
        equations=arithmetic,
        condition=conditional,
        auto_pass=auto_pass,
        refusal=refusal,
        searches=len(rounds),
        gate_any=any(s["gate"] for s in rounds),
        pairs=sum(s["evidence"]["pairs"] for s in rounds),
        tokens=r["usage"]["total_tokens"],
        latency_ms=r["latency_ms"],
        requests=r["llm_calls"],
        retries=r["retries"],
    )


def agents(lookup, rules) -> list[Row]:
    a = read(M13 / "retrieval_cases.json")
    b = read(M15 / "cases.json")
    groups = validate(b, load_rows(M15 / "paired.jsonl"), read(M15 / "manifest.json"))
    old = validate_inputs(a, load_rows(M14 / "paired.jsonl"), read(M14 / "manifest.json"))
    return [
        dict(split=split, **agent_score(q, group[q["id"]], lookup, rules))
        for split, questions, sources in [("m14", a, [old]), ("m15", b, groups.values())]
        for group in sources
        for q in questions
    ]
