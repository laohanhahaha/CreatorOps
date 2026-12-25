"""M12 unit tests validating CreatorOps independent eval datasets & Track B accuracy."""

from __future__ import annotations

from pathlib import Path

from creator_ops.db import init_db
from creator_ops.platform import PlatformRepository, seed_platform_data
from creator_ops.platform_kb import PLATFORM_KB_CORPUS
from evals.creatorops_datasets import AGENT_E2E_CASES, PLATFORM_KB_EVAL_QUERIES
from evals.run_creatorops_scenarios import evaluate_all_scenarios


def test_creatorops_eval_datasets_integrity() -> None:
    corpus_ids = {d.doc_id for d in PLATFORM_KB_CORPUS}
    q_ids = [q.query_id for q in PLATFORM_KB_EVAL_QUERIES]
    assert len(q_ids) == len(set(q_ids)) == 36

    for q in PLATFORM_KB_EVAL_QUERIES:
        for d in q.expected_doc_ids:
            assert d in corpus_ids, f"Unknown expected_doc_id '{d}' in {q.query_id}"
        for d in q.forbidden_doc_ids:
            assert d in corpus_ids, f"Unknown forbidden_doc_id '{d}' in {q.query_id}"
        if q.expect_abstain:
            assert not q.expected_doc_ids
        else:
            assert len(q.expected_doc_ids) >= 1

    c_ids = [c.case_id for c in AGENT_E2E_CASES]
    assert len(c_ids) == len(set(c_ids)) == 12
    assert {c.expected_skill for c in AGENT_E2E_CASES} == {
        "platform-guide",
        "policy-consult",
        "goal-assessment",
        "video-diagnosis",
        "account-analysis",
        "content-strategy",
    }
    for c in AGENT_E2E_CASES:
        for d in (*c.required_doc_ids, *c.forbidden_doc_ids):
            assert d in corpus_ids, f"Unknown doc_id '{d}' in {c.case_id}"


def test_track_b_deterministic_scenarios_benchmark(tmp_path: Path) -> None:
    conn = init_db(tmp_path / "m12_track_b.sqlite")
    try:
        seed_platform_data(conn, reset=True)
        res = evaluate_all_scenarios(PlatformRepository(conn))
        assert res["total_scenarios"] == 48
        assert res["tenant_isolation_pass_rate"] == 1.0
        assert res["healthy_control_false_positive_rate"] == 0.0
        assert res["overall_accuracy"] >= 0.95, f"Failures: {res['failures']}"
    finally:
        conn.close()
