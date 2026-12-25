from collections import Counter

from creator_ops.rag.ingestion.chunker import chunk_document
from evals.datasets import VIDEOS
from evals.run_holdout import REPLY, dataset, grade


def test_holdout_split_and_evidence() -> None:
    videos, docs, cases = dataset()
    assert len({v.video_id for v in videos}) == 10
    assert len({d.doc_id for d in docs}) == 37
    old = {v.video_id for v in VIDEOS}
    assert len({q["id"] for q in cases}) == len({q["question"] for q in cases}) == 32
    assert Counter(q["expected"] for q in cases) == {
        REPLY: 24,
        "knowledge_gap": 4,
        "escalate_human": 4,
    }
    parent = {p.parent_id: p for d in docs for p in chunk_document(d)[0]}
    for q in cases:
        assert q["video_id"] not in old
        assert bool(q["parents"]) == bool(q["facts"]) == (q["expected"] == REPLY)
        for pid in q["parents"]:
            assert parent[pid].video_id not in old
            assert q["global"] or parent[pid].video_id == q["video_id"]
        text = " ".join(parent[pid].content for pid in q["parents"])
        assert all(x in text for x in q["facts"])


def test_grade_distinguishes_partial_extra_and_fallback() -> None:
    q = next(x for x in dataset()[2] if len(x["parents"]) == 2)
    res = {
        "action": REPLY,
        "citations": [{"parent_id": q["parents"][0]}],
        "draft_text": " ".join(q["facts"]),
        "used_fallback": False,
    }
    partial = grade(q, res, True)
    assert partial["hit1"] and not partial["complete"] and partial["facts"]
    res["citations"] = [{"parent_id": pid} for pid in q["parents"]]
    assert grade(q, res, True)["strict"]
    res["citations"] = [{"parent_id": pid} for pid in [*q["parents"], "ep07_old::p0000"]]
    extra = grade(q, res, True)
    assert extra["complete"] and extra["stale"] and not extra["strict"]
    gap = next(x for x in dataset()[2] if x["expected"] == "knowledge_gap")
    res.update(action="knowledge_gap", citations=[], used_fallback=True)
    assert not grade(gap, res, True)["action_ok"]
