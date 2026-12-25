"""Offline checks for matched retrieval and response scoring."""

import pytest

from evals.m13_runtime import Row, digest
from evals.report_m14 import (
    apply_review,
    match,
    negative_stats,
    positive_stats,
    review_digest,
    score,
    validate_inputs,
)
from evals.run_m14_paired import read_cases


def ref(round_no: int, doc: str = "a", text: str = "alpha", allowed: bool = True) -> Row:
    return dict(doc=doc, parent=doc + "-1", ref=f"P{round_no}-C1", text=text, allowed=allowed)


def step(*refs: Row, gate: bool = True) -> Row:
    return dict(query="q", filters={}, refs=list(refs), gate=gate, evidence={})


def example(*rounds: Row) -> tuple[Row, Row]:
    q = dict(id="example", family=1, group="single", expected={"a": "alpha"}, query="q", filt={})
    r = dict(
        id="example",
        creator_id="demo",
        device_override=False,
        direct=step(ref(1)),
        rounds=list(rounds),
        final=[],
        answer="unknown",
        searches=len(rounds),
        fallback=False,
        blocks=[],
        intent="",
    )
    return q, r


def review(s: Row, r: Row, label: str) -> None:
    apply_review(s, r, dict(digest=review_digest(r), label=label, reason="checked core fact"))


def test_scoped_passages_and_deduplication() -> None:
    wrong = ref(1, text="beta")
    outside = ref(2, allowed=False)
    gold = {"a": "alpha"}
    assert not match(gold, [wrong, outside])["any_hit"]
    hit = match(gold, [ref(1, "other"), ref(2), ref(3)])
    assert (hit["hit1"], hit["rr"], hit["parents"], hit["matching_parents"]) == (False, 0.5, 2, 1)
    assert not match({}, [ref(1)])["complete"]


def test_compound_can_be_recovered_but_omitted_in_final() -> None:
    q, r = example(step(ref(1)), step(ref(2, "b", "beta"), gate=False))
    q.update(expected={"a": "alpha", "b": "beta"}, group="compound")
    r.update(final=["P1-C1"])
    s = score(q, r)
    review(s, r, "answered")
    assert s["first"]["any_hit"] and not s["first"]["complete"]
    assert s["union"]["complete"] and not s["union"]["accepted_complete"]
    assert s["final"]["missing"] == ["b"] and not s["supported"]
    stats = positive_stats([s])
    assert stats["changes"]["first_to_union"]["gained"] == ["example"]
    assert stats["changes"]["union_to_final"]["lost"] == ["example"]


def test_never_credits_baseline_as_agent_reference() -> None:
    q, r = example()
    s = score(q, r)
    assert s["direct"]["complete"] and not s["first"]["complete"] and not s["replay"]
    r.update(final=["P1-C1"])
    with pytest.raises(ValueError, match="absent"):
        score(q, r)


def test_replay_replaces_only_existing_third_call() -> None:
    q, r = example(step(), step())
    assert not score(q, r)["replay"]
    q, r = example(step(), step(), step())
    s = score(q, r)
    assert s["replay"] and not s["union"]["complete"]
    r.update(direct=step(), rounds=[step(), step(), step(ref(3))])
    s = score(q, r)
    assert not s["replay"] and s["union"]["complete"]


def test_unknown_with_background_and_fallback() -> None:
    q, r = example(step(ref(1)))
    q.update(group="unknown", expected={})
    r.update(final=["P1-C1"])
    s = score(q, r)
    review(s, r, "abstained")
    assert negative_stats([s])["abstained_with_sources"] == 1
    review(s, r, "unsupported")
    assert not s["supported"]
    r.update(fallback=True, final=[])
    s = score(q, r)
    with pytest.raises(ValueError, match="invalid review"):
        review(s, r, "abstained")
    review(s, r, "fallback")
    assert not s["supported"]


def test_response_change_invalidates_review_and_checks_inline_references() -> None:
    q, r = example(step(ref(1)))
    r.update(answer="see P1-C1 and P3-C2")
    s = score(q, r)
    assert s["inline_unsubmitted"] == ["P1-C1", "P3-C2"] and s["inline_unknown"] == ["P3-C2"]
    old = dict(digest=review_digest(r), label="answered", reason="checked")
    r.update(answer="different")
    with pytest.raises(ValueError, match="stale"):
        apply_review(s, r, old)


def test_unique_complete_pairs_with_identical_accounts() -> None:
    q, r = example()
    meta = dict(
        cases=digest([q]),
        accounts=digest({"example": dict(creator_id="demo", device_override=False)}),
    )
    assert validate_inputs([q], [r], meta) == {"example": r}
    for records in ([], [r, r], [dict(r, id="new")], [dict(r, creator_id="other")]):
        with pytest.raises(ValueError):
            validate_inputs([q], records, meta)
    with pytest.raises(ValueError):
        score(q, dict(r, searches=1))
    with pytest.raises(ValueError):
        score(q, dict(r, direct=dict(step(), filters={"category": "oracle"})))


def test_labelled_cases_are_pinned() -> None:
    cases = read_cases()
    assert len(cases) == 300
    assert sum(bool(q["expected"]) for q in cases) == 240
    assert all(len(q["expected"]) == 2 for q in cases if q["group"] == "compound")
    assert not any(q["filt"]["category"] or q["filt"]["categories"] for q in cases)
