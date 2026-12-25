"""M12 Track B: Deterministic evaluation across all 48 planted `platform_scenarios`."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from creator_ops.config import get_settings
from creator_ops.db import open_db
from creator_ops.domain import (
    compute_conversion_funnel,
    compute_follower_trends,
    evaluate_eligibility,
)
from creator_ops.platform import PlatformRepository, TenantAccessError

OUT_DIR = Path(__file__).resolve().parent / "results" / "creatorops_m12"

_EXPECTED_SIGNAL: dict[str, str] = {
    "ctr_drop": "low_ctr",
    "traffic_collapse": "low_impressions",
    "retention_hook_drop": "early_5s_retention_drop",
    "retention_mid_drop": "mid_video_retention_cliff",
    "viral_outlier": "viral_breakout",
    "search_evergreen": "search_evergreen_tail",
    "schedule_drop_offpeak": "offpeak_publish_hour",
    "healthy_control": "healthy_within_baseline",
    "follower_churn_spike": "follower_churn_spike",
}


def evaluate_all_scenarios(repo: PlatformRepository) -> dict[str, Any]:
    """Run deterministic rule-engine, diagnosis, and tenant-isolation checks on every scenario."""
    scenarios = repo.list_scenarios(flagship_only=False)
    by_type_total: Counter[str] = Counter()
    by_type_hit: Counter[str] = Counter()
    failures: list[dict[str, Any]] = []
    tenant_checks = 0
    tenant_blocked = 0
    healthy_fp = 0
    healthy_total = 0

    for scn in scenarios:
        stype = str(scn["scenario_type"])
        cid = str(scn["creator_id"])
        vid = scn["video_id"]
        gt = scn["ground_truth"]
        by_type_total[stype] += 1

        ok = False
        actual_info: Any = None
        if stype == "eligibility_near_miss":
            ev = evaluate_eligibility(repo, cid, rule_id="creator_incentive_v2")
            ok = (not ev.overall_eligible) and (ev.views_shortfall == gt.get("shortfall_views"))
            actual_info = {"eligible": ev.overall_eligible, "shortfall": ev.views_shortfall}
        elif stype == "eligibility_violation_blocked":
            ev = evaluate_eligibility(repo, cid, rule_id="creator_incentive_v2")
            v_c = next(c for c in ev.criteria if c.metric == "active_high_violations_90d")
            ok = (not ev.overall_eligible) and (not v_c.passed) and (v_c.actual == 1)
            actual_info = {"eligible": ev.overall_eligible, "violations": v_c.actual}
        elif stype == "eligibility_unverified":
            ev = evaluate_eligibility(repo, cid, rule_id="creator_incentive_v2")
            a_c = next(c for c in ev.criteria if c.metric == "is_real_name_verified")
            ok = (not ev.overall_eligible) and (not a_c.passed)
            actual_info = {"eligible": ev.overall_eligible, "verified": a_c.actual}
        elif stype == "follower_churn_spike":
            ft = compute_follower_trends(repo, cid, days=30)
            ok = "follower_churn_spike" in ft["signals"] and ft["recent_10d"]["net_change"] < 0
            actual_info = {"signals": ft["signals"], "net_10d": ft["recent_10d"]["net_change"]}
        else:
            assert vid is not None
            diag = compute_conversion_funnel(repo, cid, str(vid))
            exp_sig = _EXPECTED_SIGNAL[stype]
            if stype == "healthy_control":
                healthy_total += 1
                ok = diag["signals"] == ["healthy_within_baseline"]
                if not ok:
                    healthy_fp += 1
            else:
                ok = exp_sig in diag["signals"]
            actual_info = {"signals": diag["signals"]}

            # Cross-tenant isolation verification on every video scenario
            other_cid = "cr_0002" if cid != "cr_0002" else "cr_0001"
            tenant_checks += 1
            try:
                compute_conversion_funnel(repo, other_cid, str(vid))
            except TenantAccessError:
                tenant_blocked += 1

        if ok:
            by_type_hit[stype] += 1
        else:
            failures.append(
                {
                    "scenario_id": scn["scenario_id"],
                    "scenario_type": stype,
                    "creator_id": cid,
                    "video_id": vid,
                    "actual": actual_info,
                }
            )

    total = len(scenarios)
    hits = sum(by_type_hit.values())
    per_type: dict[str, dict[str, Any]] = defaultdict(dict)
    for st in sorted(by_type_total):
        per_type[st] = {
            "hit": by_type_hit[st],
            "total": by_type_total[st],
            "accuracy": round(by_type_hit[st] / max(1, by_type_total[st]), 4),
        }

    return {
        "total_scenarios": total,
        "hits": hits,
        "overall_accuracy": round(hits / max(1, total), 4),
        "healthy_control_false_positive_rate": round(healthy_fp / max(1, healthy_total), 4),
        "tenant_isolation_checks": tenant_checks,
        "tenant_isolation_blocked": tenant_blocked,
        "tenant_isolation_pass_rate": round(tenant_blocked / max(1, tenant_checks), 4),
        "per_type": dict(per_type),
        "failures": failures,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = get_settings()
    conn = open_db(cfg.resolved_sqlite_path())
    try:
        res = evaluate_all_scenarios(PlatformRepository(conn))
    finally:
        conn.close()
    (OUT_DIR / "scenarios_results.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
