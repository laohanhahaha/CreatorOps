from collections import Counter

from creator_ops.rag.ingestion.chunker import chunk_document
from evals.run_holdout_v2 import dataset, score


def test_frozen_holdout_scope() -> None:
    videos, docs, qs = dataset()
    assert len({v.video_id for v in videos}) == 26
    assert len({d.doc_id for d in docs}) == 117
    assert Counter(len(q["gold"]) for q in qs) == {0: 48, 1: 112, 2: 32}
    assert sum(bool(q["gold"]) and q["scope"] is None for q in qs) == 48
    parents = {p.parent_id: p for d in docs for p in chunk_document(d)[0]}
    stale = {d.supersedes_doc_id for d in docs}
    for q in qs:
        assert int(q["episode"][2:]) >= 11
        for pid in q["gold"]:
            assert parents[pid].video_id == q["episode"]
            assert parents[pid].doc_id not in stale


def test_rank_and_governance_decisions_are_separate() -> None:
    q = {"gold": ["a", "b"], "scope": "ep11"}
    row = {
        "accepted": False,
        "parents": ["old", "b", "c", "d", "e", "a"],
        "videos": ["ep12"] * 6,
        "docs": ["d1"] * 6,
        "stale_docs": ["d1"],
    }
    result = score(q, row)
    assert result["rr5"] == 0.5 and not result["hit1"]
    assert not result["complete"] and not result["accepted"]
    assert result["mixed"] and result["stale"]
    assert not score({"gold": [], "scope": None}, row)["complete"]
