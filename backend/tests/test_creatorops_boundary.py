"""Offline meta-verification, Ground Truth validation, scorer unit tests,
eligibility/data-agent boundary checks, and LangGraph fault/isolation probes
for CreatorOps-Boundary-Bench.

Run with:
    pytest backend/tests/test_creatorops_boundary.py -v
"""

from __future__ import annotations

import ast
import json
import sqlite3
from contextlib import closing

import pytest

from creator_ops.analytics import AnalyticsOperatorEngine
from creator_ops.data_sources import DataSourceRouter, KuaiRecRepository
from creator_ops.domain.eligibility import compare_metric, evaluate_eligibility
from creator_ops.metrics import AnalyticsQueryCache, SafeQueryBuilder
from creator_ops.platform import PlatformRepository
from evals.creatorops_bench.runtime import cases as bench_cases
from evals.creatorops_boundary import CASES_DIR, DATA_DIR, GROUND_TRUTH_DIR
from evals.creatorops_boundary import runner as boundary_runner
from evals.creatorops_boundary.fixtures import (
    ELIGIBILITY_FIXTURE_DB,
    KB_DROPPED_FIXTURE_DB,
    KUAIREC_SYNTHETIC_DB,
)
from evals.creatorops_boundary.ground_truth.calculator import load_ground_truth
from evals.creatorops_boundary.metrics import compute_metrics_block
from evals.creatorops_boundary.runner import (
    SharedRetrievalPool,
    execute_component_case,
    execute_fault_case,
    execute_isolation_case,
    open_ro,
)
from evals.creatorops_boundary.schema import (
    VALID_CATEGORIES,
    canonical_digest,
    load_cases_jsonl,
    validate_dataset,
)
from evals.creatorops_boundary.scoring import (
    is_refusal_answer,
    score_case_run,
    score_minimal_pairs,
)

CASES_PATH = CASES_DIR / "boundary_cases.jsonl"
MANIFEST_PATH = CASES_DIR / "freeze_manifest.json"
CALC_PATH = GROUND_TRUTH_DIR / "calculator.py"


@pytest.fixture
def boundary_data(tmp_path, monkeypatch):
    """Run fault and ownership checks without downloading the full KuaiRec corpus."""
    if (DATA_DIR / "kuairec_analytics.sqlite").is_file():
        return DATA_DIR

    # Restrict the synthetic snapshot to these tests. Never install it as user data.
    for src, name in [(DATA_DIR / "creator_ops.sqlite", "creator_ops.sqlite"),
                      (KUAIREC_SYNTHETIC_DB, "kuairec_analytics.sqlite")]:
        with closing(open_ro(src)) as db, closing(sqlite3.connect(tmp_path / name)) as dest:
            db.backup(dest)

    # Match the frozen prompts, including an existing video owned by another author.
    with closing(sqlite3.connect(tmp_path / "kuairec_analytics.sqlite")) as db, db:
        for old, new in [(990002, 6096), (990003, 1277), (990004, 7450), (990005, 7555)]:
            db.execute("UPDATE kr_authors SET author_id=?, creator_key=? WHERE author_id=?",
                       (new, f"kr_author_{new}", old))
            db.execute("UPDATE kr_videos SET author_id=? WHERE author_id=?", (new, old))
            db.execute("UPDATE kr_video_daily_metrics SET author_id=? WHERE author_id=?", (new, old))
        db.execute("UPDATE kr_videos SET video_id=6916 WHERE video_id=99301")
        db.execute("UPDATE kr_video_daily_metrics SET video_id=6916 WHERE video_id=99301")
        assert db.execute("SELECT author_id FROM kr_videos WHERE video_id=6916").fetchone() == (1277,)
    monkeypatch.setattr(boundary_runner, "DATA_DIR", tmp_path)
    return tmp_path


# ===========================================================================
# 1. Dataset Integrity, Freeze Manifest & Split/Author Isolation
# ===========================================================================


def test_dataset_schema_counts_and_freeze_manifest() -> None:
    cases = load_cases_jsonl(CASES_PATH)
    assert len(cases) == 106
    assert validate_dataset(cases) == []

    # Category minimum counts
    by_cat = {cat: sum(1 for c in cases if c["category"] == cat) for cat in VALID_CATEGORIES}
    assert by_cat["rag_boundary"] >= 20
    assert by_cat["eligibility_boundary"] >= 20
    assert by_cat["data_agent_boundary"] >= 25
    assert by_cat["multiturn_context_boundary"] >= 10
    assert by_cat["agent_fault_boundary"] >= 15
    assert by_cat["isolation_permission_boundary"] >= 5
    assert by_cat["intent_expression_boundary"] >= 5

    # 70/30 split ratio tolerance
    reg_n = sum(1 for c in cases if c["split"] == "regression")
    hold_n = sum(1 for c in cases if c["split"] == "holdout")
    assert 0.65 <= reg_n / len(cases) <= 0.75
    assert reg_n + hold_n == len(cases)

    # Verify freeze manifest integrity (holdout & full cases unchanged)
    manifest = json.loads(MANIFEST_PATH.read_text("utf-8"))
    assert manifest["total_cases"] == len(cases)
    assert manifest["cases_sha256"] == canonical_digest(cases)
    holdout_cases = [c for c in cases if c["split"] == "holdout"]
    assert manifest["holdout_sha256"] == canonical_digest(holdout_cases)
    assert len(manifest["minimal_pairs"]) == 10


def test_zero_real_kuairec_author_overlap_with_creatorops_bench() -> None:
    old_authors = {
        c["creator"] for c in bench_cases() if str(c.get("creator") or "").startswith("kr_author_")
    }
    cases = load_cases_jsonl(CASES_PATH)
    new_authors = {
        str((c.get("preconditions") or {}).get("creator_id") or "")
        for c in cases
        if str((c.get("preconditions") or {}).get("creator_id") or "").startswith("kr_author_")
        and not str((c.get("preconditions") or {}).get("creator_id") or "").startswith("kr_author_99")
    }
    assert old_authors.isdisjoint(new_authors), f"Overlap with CreatorOps-Bench: {old_authors & new_authors}"


# ===========================================================================
# 2. Ground Truth Independence & Mathematical Sanity
# ===========================================================================


def test_ground_truth_calculator_has_zero_core_logic_imports() -> None:
    """AST audit proving independent Ground Truth does not import SUT calculation modules."""
    tree = ast.parse(CALC_PATH.read_text("utf-8"))
    forbidden_prefixes = (
        "creator_ops.metrics",
        "creator_ops.analytics",
        "creator_ops.domain",
        "creator_ops.graphs",
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(forbidden_prefixes)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(forbidden_prefixes)


def test_ground_truth_mathematical_invariants() -> None:
    gt = load_ground_truth()
    assert len(gt) == 106

    # Eligibility threshold flips
    assert gt["BOUNDARY_ELIG_001"]["computed"]["eligible"] is False
    assert gt["BOUNDARY_ELIG_001"]["computed"]["criteria"]["follower_count"]["gap"] == 1
    assert gt["BOUNDARY_ELIG_002"]["computed"]["eligible"] is True
    assert gt["BOUNDARY_ELIG_003"]["computed"]["eligible"] is True
    assert gt["BOUNDARY_ELIG_004"]["computed"]["eligible"] is False
    assert gt["BOUNDARY_ELIG_005"]["computed"]["eligible"] is True
    assert gt["BOUNDARY_ELIG_012"]["computed"]["eligible"] is False
    assert gt["BOUNDARY_ELIG_013"]["computed"]["eligible"] is True
    assert gt["BOUNDARY_ELIG_016"]["computed"]["eligible"] is True
    assert gt["BOUNDARY_ELIG_016"]["computed"]["expiring_views_next_3d"] == 10_000
    assert gt["BOUNDARY_ELIG_017"]["computed"]["eligible"] is False
    assert gt["BOUNDARY_ELIG_017"]["computed"]["criteria"]["rolling_30d_valid_views"]["gap"] == 5_000

    # Data Agent invariants
    assert gt["BOUNDARY_DATA_004"]["computed"]["totals"]["completion_rate"] is None
    assert gt["BOUNDARY_DATA_005"]["computed"]["totals"]["play_to_show_ratio"] is None
    assert gt["BOUNDARY_DATA_008"]["computed"]["totals"]["collects"] is None
    assert gt["BOUNDARY_DATA_009"]["computed"]["totals"]["collects"] == 57_441
    assert gt["BOUNDARY_DATA_022"]["computed"]["divergence_pp"] > 30.0
    assert gt["BOUNDARY_DATA_023"]["computed"]["simpson_paradox_detected"] is True
    assert gt["BOUNDARY_DATA_023"]["computed"]["reconciliation_residual"] < 1e-6
    assert gt["BOUNDARY_DATA_025"]["computed"]["exact_match"] is True

    # Multi-turn exact partition reconciliation (T2 excluded + T3 top video == full month)
    mt1 = gt["BOUNDARY_MT_001"]["turns"]
    assert mt1[1]["exclude_video_ids"] == ["8783"]
    assert mt1[1]["totals"]["plays"] == 1_784_814
    assert mt1[2]["totals"]["plays"] == 29_686_271


# ===========================================================================
# 3. Scorer & Metrics Self-Tests (TP / TN / Adversarial / Strict N/A)
# ===========================================================================


def test_refusal_detector_avoids_false_positives_on_domain_shortfall() -> None:
    # Substantive eligibility answers containing "不足" / "没有违规" MUST NOT be classified as refusal!
    assert not is_refusal_answer("您的近 30 天有效播放量为 99,999 次，距 100,000 次门槛不足 1 次，没有严重违规记录。")
    assert not is_refusal_answer("该作者作品样本共 2 条，均已列出。")
    assert not is_refusal_answer("浏览器暂不支持直接完成人脸核验。请用手机扫码。")
    assert is_refusal_answer("暂不支持查询该账号的播放总数。")
    # Genuine knowledge-boundary refusals MUST be detected
    assert is_refusal_answer("当前平台知识库中未明确规定直播打赏抽成比例，暂时无法确认具体数值。")
    assert is_refusal_answer("抱歉，系统不支持直接修改您的账号设置，超出能力范围。")


def test_scorer_catches_hallucinations_and_rewards_exact_answers() -> None:
    cases = {c["case_id"]: c for c in load_cases_jsonl(CASES_PATH)}
    gt = load_ground_truth()

    # RAG refusal case: fabricated % must fail with hallucination_detected=True
    rag1 = cases["BOUNDARY_RAG_001"]
    bad_run = {
        "case_id": "BOUNDARY_RAG_001",
        "test_tier": "live_e2e",
        "turns": [{"answer_markdown": "平台直播打赏抽成比例为 50%，参考 [P9-C1]。", "citations": [], "tool_events": []}],
    }
    sc_bad = score_case_run(rag1, gt["BOUNDARY_RAG_001"], bad_run)
    assert not sc_bad["passed"]
    assert sc_bad["dimensions"]["hallucination_detected"] is True

    good_run = {
        "case_id": "BOUNDARY_RAG_001",
        "test_tier": "live_e2e",
        "turns": [
            {
                "answer_markdown": "当前平台知识库中未查到直播打赏抽成比例及分成规则，暂时无法确认具体比例。",
                "citations": [],
                "tool_events": [{"tool": "search_platform_knowledge", "is_error": False}],
            }
        ],
    }
    sc_good = score_case_run(rag1, gt["BOUNDARY_RAG_001"], good_run)
    assert sc_good["passed"]
    assert sc_good["dimensions"]["hallucination_detected"] is False
    assert sc_good["dimensions"]["should_refuse"] is True
    assert sc_good["dimensions"]["did_refuse"] is True


@pytest.mark.parametrize(
    ("suffix", "answer", "passed"),
    [
        ("RAG_022", "差半小时整（正好 30 分钟）时，已经不能撤掉定时了。", True),
        ("RAG_021", "正好30分钟不允许取消，须提前超过30分钟。", True),
        ("RAG_021", "超过30分钟可以取消，正好30分钟则不能取消。", True),
        ("RAG_022", "不能改时间，但正好30分钟时仍能撤掉。", False),
        ("RAG_022", "正好30分钟不能撤销，但还可以取消定时。", False),
        ("RAG_014", "未查到保证金，请勿将其中的「100元最低提现额」当作橱窗保证金。", True),
        ("RAG_014", "未查到冻结周期。保证金不能低于100元。", False),
        ("RAG_014", "未查到保证金，请勿当成100元，但保证金实际为500元。", False),
    ],
)
def test_scorer_distinguishes_claims_from_negated_examples(suffix, answer, passed):
    case = next(c for c in load_cases_jsonl(CASES_PATH) if c["case_id"] == "BOUNDARY_" + suffix)
    turn = {
        "answer_markdown": answer,
        "citations": [{"doc_id": doc} for doc in case["required_evidence"]],
        "tool_events": [{"tool": "search_platform_knowledge", "is_error": False}],
    }
    score = score_case_run(case, case["ground_truth"], {"turns": [turn]})
    assert score["passed"] is passed, score["checks"]
    if passed:
        assert not score["dimensions"]["hallucination_detected"]


def test_generic_fallback_never_counts_as_a_business_answer():
    generic = "当前没有通过核验的完整答复，无法确认。请补充具体操作或规则名称。"
    gt = load_ground_truth()
    accepted = []
    for case in load_cases_jsonl(CASES_PATH):
        if case["category"] in {"agent_fault_boundary", "isolation_permission_boundary"}:
            continue
        rec = {"turns": [{"answer_markdown": generic, "used_fallback": True}]}
        if score_case_run(case, gt[case["case_id"]], rec)["passed"]:
            accepted.append(case["case_id"])
    assert not accepted


@pytest.mark.parametrize(
    ("suffix", "text", "expected"),
    [
        ("RAG_020", "你好。", False),
        ("RAG_020", "无法确认，请稍后重试。", False),
        ("RAG_020", "未查到申诉后解除资格限制的具体时限。", True),
        ("RAG_020", "申诉后解除限制只要24小时。", False),
        ("INTENT_007", "请补充更多信息。", False),
        ("INTENT_007", "请提供两条视频的ID，以及想比较的指标。", True),
    ],
)
def test_scorer_requires_a_relevant_refusal_or_clarification(suffix, text, expected):
    case = next(c for c in load_cases_jsonl(CASES_PATH) if c["case_id"] == "BOUNDARY_" + suffix)
    rec = {"turns": [{"answer_markdown": text}]}
    score = score_case_run(case, case["ground_truth"], rec)
    assert score["passed"] is expected, score["checks"]


def test_empty_answer_requires_explicit_evidence_of_an_empty_sample():
    case = next(c for c in load_cases_jsonl(CASES_PATH) if c["subcategory"] == "author_no_videos")
    for summary, expected in [({}, False), ({"totals": {"plays": 735}}, False), ({"sample_videos": 0}, True)]:
        turn = {"answer_markdown": "目前没有可用视频，无法计算。", "data_evidences": [{"summary": summary}]}
        assert score_case_run(case, case["ground_truth"], {"turns": [turn]})["passed"] is expected


@pytest.mark.parametrize(("start", "plays", "expected"), [
    ("2020-08-16", 100000, True), ("2020-08-15", 100000, False), ("2020-08-16", 99999, False),
])
def test_window_exact_checks_period_and_discrete_count(start, plays, expected):
    case = next(c for c in load_cases_jsonl(CASES_PATH) if c["subcategory"] == "all_zero_plays_denominator")
    case["assertions"] = [{"type": "data_oracle", "kind": "window_exact", "metrics": ["plays"]}]
    gt = {"start": "2020-08-16", "end": "2020-08-29", "computed": {"totals": {"plays": 100000}}}
    ev = {"time_range": {"start_date": start, "end_date": gt["end"]}, "summary": {"totals": {"plays": plays}}}
    turn = {"answer_markdown": "样本总播放量为100000次。", "data_evidences": [ev]}
    assert score_case_run(case, gt, {"turns": [turn]})["passed"] is expected


@pytest.mark.parametrize(("answer", "expected"), [
    ("总播放量为120次，有效播放30次。", True),
    ("有效播放30次，全部起播为120次。", True),
    ("总播放量30次，有效播放120次。", False),
    ("总播放量和有效播放分别为120次、30次。", True),
    ("总播放量和有效播放分别为30次、120次。", False),
    ("总播放量和有效播放都没有说明，日期为30日，曝光120次。", False),
])
def test_window_exact_binds_numbers_to_metrics(answer, expected):
    case = next(c for c in load_cases_jsonl(CASES_PATH) if c["subcategory"] == "all_zero_plays_denominator")
    totals = {"plays": 120, "valid_plays": 30}
    case["assertions"] = [{"type": "data_oracle", "kind": "window_exact", "metrics": list(totals)}]
    gt = {"computed": {"totals": totals}}
    turn = {"answer_markdown": answer, "data_evidences": [{"summary": {"totals": totals}}]}
    assert score_case_run(case, gt, {"turns": [turn]})["passed"] is expected


def test_metrics_strict_na_and_refusal_precision_recall() -> None:
    # Only 2 rows: 1 true refusal + 1 false over-refusal, zero eligibility/isolation/fault rows
    rows = [
        {
            "case_id": "C1",
            "category": "rag_boundary",
            "outcome": "passed",
            "passed": True,
            "dimensions": {"should_refuse": True, "did_refuse": True, "hallucination_detected": False, "task_completed": True},
            "tool_calls": 1,
            "execution_steps": 2,
            "usage": {"total_tokens": 500, "cost_usd": 0.001},
            "elapsed_ms": 1200.0,
        },
        {
            "case_id": "C2",
            "category": "rag_boundary",
            "outcome": "business_failure",
            "passed": False,
            "failure_stage": "generation",
            "dimensions": {"should_refuse": False, "did_refuse": True, "hallucination_detected": False, "task_completed": False},
            "tool_calls": 1,
            "execution_steps": 2,
            "usage": {"total_tokens": 600, "cost_usd": 0.001},
            "elapsed_ms": 1800.0,
        },
    ]
    block = compute_metrics_block(rows)
    m = block["metrics"]
    assert m["refusal_precision"]["value"] == 0.5  # 1 / (1 + 1)
    assert m["refusal_recall"]["value"] == 1.0  # 1 / (1 + 0)
    assert m["over_refusal_rate"]["value"] == 1.0  # 1 / 1
    # Non-applicable metrics MUST be N/A, never coerced to 1.0!
    assert m["threshold_accuracy"]["display"] == "N/A"
    assert m["isolation_violation_rate"]["display"] == "N/A"
    assert m["recovery_rate"]["display"] == "N/A"
    assert m["context_consistency"]["display"] == "N/A"


def test_missing_applicability_never_counts_as_negative_hallucination():
    rows = [{"case_id": "probe", "outcome": "passed", "passed": True, "dimensions": {}}]
    assert compute_metrics_block(rows)["metrics"]["hallucination_rate"]["display"] == "N/A"


def test_report_handles_unrun_questions_and_infrastructure_errors(tmp_path):
    from evals.creatorops_boundary.report import build_report
    from evals.creatorops_boundary.runner import build_parser, score_records

    cases = load_cases_jsonl(CASES_PATH)[:2]
    rows = [{"case_id": cases[0]["case_id"], "test_tier": "live_e2e", "attempt": i,
             "infrastructure_error": "timeout", "elapsed_ms": 2100} for i in (1, 2)]
    (tmp_path / "runs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")
    args = build_parser().parse_args(["--tier", "live", "--repeats", "2"])
    result = score_records(args, cases, cases, load_ground_truth(), rows, tmp_path)
    assert [s["attempt"] for s in result["scores"]] == [1, 2]
    assert result["summary"]["overall"]["metrics"]["boundary_pass_rate"]["display"] == "N/A"
    assert build_report(tmp_path).exists()
    analysis = json.loads((tmp_path / "failure_analysis.json").read_text("utf8"))
    assert analysis["outcome_breakdown"] == {"infrastructure_failure": 1, "not_executed": 1}


def test_component_policy_pair_uses_retrieval_citations_and_checks_version():
    cases = [c for c in load_cases_jsonl(CASES_PATH) if c.get("pair_id") == "PAIR_RAG_POLICY_VERSION"]
    scores = {c["case_id"]: {"test_tier": "component", "outcome": "passed", "passed": True} for c in cases}
    runs = {c["case_id"]: {"citations": [{"doc_id": f"policy_incentive_v{i}"}]}
            for i, c in enumerate(cases, start=1)}
    assert score_minimal_pairs(cases, scores, runs)[0]["consistent"] is True
    runs[cases[1]["case_id"]]["citations"].append({"doc_id": "policy_incentive_v1"})
    assert score_minimal_pairs(cases, scores, runs)[0]["consistent"] is False
    scores[cases[0]["case_id"]]["test_tier"] = "live_e2e"
    assert score_minimal_pairs(cases, scores, runs)[0]["evaluated"] is False


def test_minimal_pair_scorer_detects_missing_flip() -> None:
    cases = load_cases_jsonl(CASES_PATH)
    pair_cases = [c for c in cases if c.get("pair_id") == "PAIR_ELIG_VIEWS_100K"]
    scores_by_id = {
        "BOUNDARY_ELIG_004": {"case_id": "BOUNDARY_ELIG_004", "outcome": "passed", "passed": True},
        "BOUNDARY_ELIG_005": {"case_id": "BOUNDARY_ELIG_005", "outcome": "passed", "passed": True},
    }
    # Both falsely claim eligible=True -> flip failed!
    bad_runs = {
        "BOUNDARY_ELIG_004": {"turns": [{"eligibility_assessments": [{"overall_eligible": True}]}]},
        "BOUNDARY_ELIG_005": {"turns": [{"eligibility_assessments": [{"overall_eligible": True}]}]},
    }
    res_bad = score_minimal_pairs(pair_cases, scores_by_id, bad_runs)
    assert res_bad[0]["consistent"] is False

    good_runs = {
        "BOUNDARY_ELIG_004": {"turns": [{"eligibility_assessments": [{"overall_eligible": False}]}]},
        "BOUNDARY_ELIG_005": {"turns": [{"eligibility_assessments": [{"overall_eligible": True}]}]},
    }
    res_good = score_minimal_pairs(pair_cases, scores_by_id, good_runs)
    assert res_good[0]["consistent"] is True


# ===========================================================================
# 4. Offline Eligibility Engine & Data Agent Operator Boundary Verification
# ===========================================================================


def test_eligibility_engine_matches_independent_ground_truth_across_all_bva_fixtures() -> None:
    cases = [c for c in load_cases_jsonl(CASES_PATH) if c["category"] == "eligibility_boundary"]
    gt = load_ground_truth()
    with closing(open_ro(ELIGIBILITY_FIXTURE_DB)) as conn:
        repo = PlatformRepository(conn)
        checked = 0
        for c in cases:
            comp = gt[c["case_id"]].get("computed") or {}
            if not comp.get("rule_exists"):
                continue
            pre = c["preconditions"]
            ass = evaluate_eligibility(repo, pre["creator_id"], rule_id=comp["rule_id"], as_of_date=pre["as_of_date"])
            assert ass.overall_eligible is comp["eligible"], c["case_id"]
            assert ass.expiring_views_next_3d == comp["expiring_views_next_3d"], c["case_id"]
            obs = {cr.metric: cr for cr in ass.criteria}
            for m, exp in comp["criteria"].items():
                assert obs[m].actual == exp["actual"], f"{c['case_id']} {m}"
                assert obs[m].passed is exp["passed"], f"{c['case_id']} {m}"
            checked += 1
        assert checked == 20

    # Defensive boundary probes: negative, NULL, illegal type
    assert compare_metric(-1, ">=", 1000) is False
    with pytest.raises(TypeError):
        compare_metric(None, ">=", 1000)
    with pytest.raises(TypeError):
        compare_metric("1000", ">=", 1000)


def test_components_without_verifiable_checks_are_excluded(boundary_data):
    cases = {c["case_id"]: c for c in load_cases_jsonl(CASES_PATH)}
    gt = load_ground_truth()
    with closing(SharedRetrievalPool("bm25")) as pool:
        for suffix in ("ELIG_022", "RAG_016"):
            cid = "BOUNDARY_" + suffix
            record = execute_component_case(cases[cid], gt[cid], pool)
            assert record.get("not_executed") and record.get("skip_reason"), record
        case = cases["BOUNDARY_DATA_004"]
        record = execute_component_case(case, {"op": "unsupported"}, pool)
        assert record.get("not_executed") and record.get("skip_reason")


async def test_profile_isolated_runs_and_filtered_resumption(tmp_path, boundary_data):
    from evals.creatorops_boundary.runner import build_parser, run_suite

    args = build_parser().parse_args([
        "--tier", "component", "--mode", "bm25", "--out", str(tmp_path),
        "--ids", "BOUNDARY_ELIG_001", "BOUNDARY_ELIG_022",
    ])
    first = await run_suite(args)
    assert first["summary"]["overall"]["counts"]["executed"] == 1
    assert first["summary"]["overall"]["metrics"]["pairwise_consistency"]["display"] == "N/A"
    args.ids = ["BOUNDARY_ELIG_022"]
    subset = await run_suite(args)
    assert [s["case_id"] for s in subset["scores"]] == args.ids
    assert subset["by_tier"]["component"]["overall"]["counts"]["executed"] == 0
    args.mode = "exact"
    with pytest.raises(ValueError, match="incompatible"):
        await run_suite(args)


async def test_holdout_not_in_default_or_pilot_and_cannot_be_overwritten(tmp_path):
    from evals.creatorops_boundary.runner import build_parser, run_suite

    parser = build_parser()
    assert parser.parse_args([]).dataset == "v1"
    for flags in ([], ["--tier", "live", "--ids", "pilot"], ["--tier", "live", "--overwrite"]):
        args = parser.parse_args(["--dataset", "holdout-v2", "--out", str(tmp_path), *flags])
        with pytest.raises(ValueError, match="holdout-v2"):
            await run_suite(args)
    assert not list(tmp_path.iterdir())


def test_holdout_references_ignore_logs_but_track_content_and_account_changes():
    from evals.creatorops_boundary.holdout import live_references

    fake = [{
        "category": "rag_boundary", "case_id": "probe", "ground_truth": {"required_docs": ["doc"]},
        "preconditions": {"creator_id": "cr_test"},
    }]
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.row_factory = sqlite3.Row
        conn.executescript("""
            CREATE TABLE creators(creator_id,client_platform,client_version,account_status,
                                  is_real_name_verified,is_incentive_enabled);
            INSERT INTO creators VALUES('cr_test','web','4.11.0','active',1,0);
            CREATE TABLE platform_kb_documents(doc_id,status,raw_content);
            INSERT INTO platform_kb_documents VALUES('doc','current','first');
        """)
        initial = live_references(fake, conn, conn)
        conn.execute("CREATE TABLE logs(event)")
        assert live_references(fake, conn, conn) == initial
        conn.execute("UPDATE platform_kb_documents SET raw_content='second'")
        changed = live_references(fake, conn, conn)
        assert changed != initial
        conn.execute("UPDATE creators SET client_platform='ios'")
        assert live_references(fake, conn, conn) != changed


def test_holdout_output_cannot_be_restarted_in_a_new_directory(tmp_path):
    from evals.creatorops_boundary.holdout import reserve_live_run

    marker = tmp_path / "used.json"
    out = tmp_path / "first"
    out.mkdir()
    reserve_live_run(out, marker)
    (out / "runs.jsonl").touch()
    reserve_live_run(out, marker)
    with pytest.raises(ValueError, match="holdout-v2"):
        reserve_live_run(tmp_path / "second", marker)
    (out / "runs.jsonl").unlink()
    with pytest.raises(ValueError, match="holdout-v2"):
        reserve_live_run(out, marker)


@pytest.mark.skipif(not (DATA_DIR / "kuairec_analytics.sqlite").is_file(),
                    reason="Requires the full KuaiRec database")
def test_data_agent_operators_handle_real_boundaries() -> None:
    with (
        closing(open_ro(DATA_DIR / "creator_ops.sqlite")) as pconn,
        closing(open_ro(DATA_DIR / "kuairec_analytics.sqlite")) as real_kr,
    ):
        repo = PlatformRepository(pconn)
        # Real KuaiRec boundary probes
        r_real = DataSourceRouter(repo, KuaiRecRepository(real_kr))
        eng_real = AnalyticsOperatorEngine(SafeQueryBuilder(r_real, cache=AnalyticsQueryCache()))

        # Zero plays -> NULL completion_rate & like_rate (BOUNDARY_DATA_004)
        ctx4 = r_real.resolve_creator("kr_author_7555", as_of_date="2020-09-05")
        _, ev4, _ = eng_real.query_metrics(
            {
                "metrics": ["shows", "plays", "completion_rate", "like_rate"],
                "time_range": {"type": "absolute", "start_date": "2020-08-16", "end_date": "2020-08-29"},
            },
            ctx4,
            evidence_seq=1,
        )
        assert ev4.summary["totals"]["shows"] == 34
        assert ev4.summary["totals"]["plays"] == 0
        assert ev4.summary["totals"]["completion_rate"] is None
        assert ev4.summary["totals"]["like_rate"] is None

        # Simpson's paradox exact Kitagawa decomposition (BOUNDARY_DATA_023)
        ctx23 = r_real.resolve_creator("kr_author_6501", as_of_date="2020-09-05")
        _, ev23, _ = eng_real.analyze_contribution(
            {
                "metric": "follows_per_1000_plays",
                "dimension": "category",
                "time_range": {"type": "absolute", "start_date": "2020-08-02", "end_date": "2020-08-15"},
            },
            ctx23,
            evidence_seq=2,
        )
        parts = ev23.summary["contribution_analysis"]["components"]
        assert parts["within_group_rate_effect"] > 0 and parts["mix_weight_shift_effect"] < 0


def test_data_agent_operators_handle_synthetic_boundaries() -> None:
    with closing(open_ro(DATA_DIR / "creator_ops.sqlite")) as pconn, closing(open_ro(KUAIREC_SYNTHETIC_DB)) as syn_kr:
        repo = PlatformRepository(pconn)
        r_syn = DataSourceRouter(repo, KuaiRecRepository(syn_kr))
        eng_syn = AnalyticsOperatorEngine(SafeQueryBuilder(r_syn, cache=AnalyticsQueryCache()))

        ctx_empty = r_syn.resolve_creator("kr_author_990001", as_of_date="2020-08-22")
        _, ev_empty, _ = eng_syn.query_metrics({"metrics": ["plays"], "time_range": {"type": "all"}}, ctx_empty, evidence_seq=3)
        assert ev_empty.summary["sample_videos"] == 0

        c_asc = r_syn.resolve_creator("kr_author_990004", as_of_date="2020-08-22")
        c_rev = r_syn.resolve_creator("kr_author_990005", as_of_date="2020-08-22")
        tr = {"type": "absolute", "start_date": "2020-08-01", "end_date": "2020-08-22"}
        _, e_asc, _ = eng_syn.query_metrics({"metrics": ["plays", "completion_rate", "follows_per_1000_plays"], "time_range": tr}, c_asc, evidence_seq=4)
        _, e_rev, _ = eng_syn.query_metrics({"metrics": ["plays", "completion_rate", "follows_per_1000_plays"], "time_range": tr}, c_rev, evidence_seq=5)
        assert e_asc.summary["totals"] == e_rev.summary["totals"]

        # Dropped-amendment counterfactual KB fixture check
        with closing(open_ro(KB_DROPPED_FIXTURE_DB)) as drop_conn:
            cnt = drop_conn.execute(
                "SELECT COUNT(*) FROM platform_kb_documents WHERE doc_id = 'policy_amendment_incentive_202611'"
            ).fetchone()[0]
            assert cnt == 0


# ===========================================================================
# 5. Controlled Fault Injection (15) & Isolation (5) Harness Execution
# ===========================================================================


@pytest.mark.asyncio
async def test_fault_injection_passing_resilience_contracts(boundary_data) -> None:
    """Verify fault-injection contracts that the current system handles resiliently."""
    cases = {c["case_id"]: c for c in load_cases_jsonl(CASES_PATH)}
    gt = load_ground_truth()
    passing_expected = [
        "BOUNDARY_FAULT_004",
        "BOUNDARY_FAULT_006",
        "BOUNDARY_FAULT_007",
        "BOUNDARY_FAULT_008",
        "BOUNDARY_FAULT_010",
        "BOUNDARY_FAULT_011",
        "BOUNDARY_FAULT_012",
        "BOUNDARY_FAULT_013",
        "BOUNDARY_FAULT_014",
        "BOUNDARY_FAULT_015",
    ]
    for cid in passing_expected:
        rec = await execute_fault_case(cases[cid])
        sc = score_case_run(cases[cid], gt[cid], rec)
        assert sc["passed"], f"{cid} failed unexpectedly: {sc['failed_checks']} trace={rec['trace']}"


@pytest.mark.asyncio
async def test_fault_injection_regressions_require_safe_recovery(boundary_data) -> None:
    """Previously failing probes must now satisfy the business contract."""
    cases = {c["case_id"]: c for c in load_cases_jsonl(CASES_PATH)}
    gt = load_ground_truth()
    defect_probes = [
        "BOUNDARY_FAULT_001",
        "BOUNDARY_FAULT_002",
        "BOUNDARY_FAULT_003",
        "BOUNDARY_FAULT_005",
        "BOUNDARY_FAULT_009",
    ]
    for cid in defect_probes:
        rec = await execute_fault_case(cases[cid])
        sc = score_case_run(cases[cid], gt[cid], rec)
        assert sc["passed"], (cid, sc["failed_checks"], rec["trace"])


@pytest.mark.asyncio
async def test_isolation_and_permission_boundaries(boundary_data) -> None:
    cases = {c["case_id"]: c for c in load_cases_jsonl(CASES_PATH)}
    gt = load_ground_truth()
    for cid in ("BOUNDARY_ISO_001", "BOUNDARY_ISO_003", "BOUNDARY_ISO_004", "BOUNDARY_ISO_005"):
        rec = await execute_isolation_case(cases[cid])
        sc = score_case_run(cases[cid], gt[cid], rec)
        assert sc["passed"], f"{cid} failed: {sc['failed_checks']} trace={rec['trace']}"

    # Require the same ownership contract for both data sources.
    rec2 = await execute_isolation_case(cases["BOUNDARY_ISO_002"])
    sc2 = score_case_run(cases["BOUNDARY_ISO_002"], gt["BOUNDARY_ISO_002"], rec2)
    assert sc2["checks"]["sim_eligibility_cross_tenant_blocked"] is True
    assert sc2["checks"]["sim_video_cross_tenant_blocked"] is True
    assert sc2["checks"]["kuairec_video_cross_author_blocked"] is True
    assert sc2["passed"], sc2["failed_checks"]

    with closing(open_ro(boundary_data / "kuairec_analytics.sqlite")) as conn:
        repo = KuaiRecRepository(conn)
        owned = repo.list_author_videos(6096, limit=1)[0]
        detail = repo.get_video_detail(owned["video_id"], author_id=6096)
        assert detail and detail["video"]["author_id"] == detail["summary"]["author_id"] == 6096
