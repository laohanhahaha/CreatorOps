"""A rejected draft followed by a model stop must never leak to the user."""

import pytest

from evals.creatorops_bench.recovery import replay
from evals.creatorops_bench.runtime import DBS

pytestmark = pytest.mark.skipif(
    not all(p.exists() for p in DBS), reason="Local CreatorOps snapshots unavailable"
)


@pytest.mark.parametrize("submissions", [0, 1, 2])
async def test_eligibility_stops_before_limit(submissions: int):
    rows = await replay(submissions=submissions)
    assert len(rows) == 17
    for r in rows:
        assert r["stream_safe"] and "已结束" not in r["answer"]
        assert len(r["blocked"]) == submissions
        if r["id"].startswith("Q") and submissions:
            assert r["recovered"] and r["passed"], r["id"]
            assert r["verdicts"][-1] == "approved" and len(r["verdicts"]) == submissions + 1
        else:
            assert not r["recovered"] and not r["passed"]
            assert "approved" not in r["verdicts"]
