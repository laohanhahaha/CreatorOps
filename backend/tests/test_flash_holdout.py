import json
from pathlib import Path

import pytest

from evals.report_agent_holdout_v2 import classify, read_rows


def test_complete_partial_and_extra() -> None:
    q = dict(gold=["a", "b"], scope="ep1")
    row = dict(action="reply_with_citation", parents=["a", "a"], videos=["ep1", "ep1"], error=None)
    partial = classify(q, row)
    assert partial["hit"] and not partial["complete"]
    assert partial["missing"] == "b"
    full = classify(q, dict(row, parents=["b", "a", "a"]))
    assert full["complete"] and full["exact"] and not full["extra"]
    extra = classify(q, dict(row, parents=["b", "a", "c"], videos=["ep1", "ep1", "ep2"]))
    assert extra["complete"] and not extra["exact"] and extra["mixed"]
    assert not classify(dict(q, scope=None), row)["mixed"]


def test_nonreply_does_not_get_credit_for_citations() -> None:
    row = dict(action="knowledge_gap", parents=["a"], error=None)
    result = classify(dict(gold=["a"], scope=None), row)
    assert result["nonreply"] and not result["complete"] and not result["hit"]
    no_gold = classify(dict(gold=[], scope=None), dict(row, action="reply_with_citation"))
    assert no_gold["reply"] and not no_gold["complete"]


@pytest.mark.parametrize(
    "row", [dict(error="TimeoutError"), dict(error=None, fallback=True, action="knowledge_gap")]
)
def test_failure_not_credited_as_abstention(row: dict[str, object]) -> None:
    result = classify(dict(gold=[], scope=None), row)
    assert not any(result[k] for k in ("valid", "reply", "nonreply", "complete"))


def test_replay_requires_one_row_per_case(tmp_path: Path) -> None:
    f = tmp_path / "rows.jsonl"
    line = json.dumps(dict(id="a")) + "\n"
    f.write_text(line, encoding="utf8")
    with pytest.raises(ValueError, match="Incomplete"):
        read_rows(f, {"a", "b"})
    f.write_text(line * 2, encoding="utf8")
    with pytest.raises(ValueError, match="Duplicate"):
        read_rows(f, {"a"})
