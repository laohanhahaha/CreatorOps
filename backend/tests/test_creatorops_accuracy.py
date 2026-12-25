"""Accuracy denominators, paired IDs and missing answer semantics."""

import pytest

from evals.creatorops_rag.accuracy import classification, contrast


def test_accuracy_distinguishes_recall_and_precision():
    matrix = classification("gate", "test", "answerable", 6, 2, 3, 1)
    assert matrix["accuracy"] == 9 / 12
    assert matrix["precision"] == 6 / 8
    assert matrix["recall"] == 6 / 7
    assert matrix["specificity"] == 3 / 5
    assert matrix["f1"] == 12 / 15
    assert classification("gate", "empty", "answerable", 0, 0, 5, 2)["precision"] is None


def test_pair_by_id_count_failure_and_skip_only_shared_inapplicable():
    arms = {
        "a": {"1": {"pass": True}, "2": {"pass": False}, "3": {"pass": None}},
        "b": {"2": {"pass": True}, "3": {"pass": None}, "1": {"pass": False}},
    }
    row = contrast("platform", "a", "b", arms, "pass")
    assert row["n"] == 2 and row["before_count"] == row["after_count"] == 1
    assert row["gained_ids"] == ["2"] and row["lost_ids"] == ["1"]
    assert row["delta"] == 0


@pytest.mark.parametrize(
    "wrong",
    [{}, {"1": {"pass": None}}, {"1": {"pass": "False"}}, {"1": {"pass": True, "group": 1}}],
)
def test_reject_unpaired_or_malformed_observations(wrong):
    with pytest.raises(ValueError):
        contrast("test", "a", "b", {"a": {"1": {"pass": True}}, "b": wrong}, "pass")


def test_resample_fact_families_together():
    rows = {arm: {k: {"ok": arm == "b", "group": k // 2} for k in range(4)} for arm in ("a", "b")}
    result = contrast("development", "a", "b", rows, "ok", cluster=True)
    assert result["clusters"] == 2 and result["n"] == 4
    assert result["delta"] == 1
