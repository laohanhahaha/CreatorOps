"""Integrity checks for the independent live split. Never imported by the v1 catalog."""

from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path
from typing import Any

from evals.creatorops_boundary import CASES_DIR, DATA_DIR, RESULTS_ROOT
from evals.creatorops_boundary.ground_truth.calculator import _open_ro, compute_case_ground_truth
from evals.creatorops_boundary.schema import (
    canonical_digest,
    file_sha256,
    load_cases_jsonl,
    validate_case,
)

ROOT = CASES_DIR / "holdout_v2"


def rubric_digest() -> str:
    return canonical_digest(
        {name: file_sha256(Path(__file__).with_name(name)) for name in ("scoring.py", "metrics.py")}
    )


def check_partition(cases, truth, seen_authors, seen_queries):
    ids = {c["case_id"] for c in cases}
    authors = {c["preconditions"]["creator_id"] for c in cases}
    inputs = [
        t["q"].strip()
        for c in cases
        for t in (c["conversation_history"] or [{"q": c["user_query"]}])
    ]
    if len(cases) != 30 or len(ids) != len(cases) or ids != set(truth):
        raise ValueError("Incomplete holdout-v2 questions or answers")
    if len(authors) != len(cases) or seen_authors.intersection(authors):
        raise ValueError("Overlapping evaluation accounts")
    if len(set(inputs)) != len(inputs) or seen_queries.intersection(inputs):
        raise ValueError("Overlapping prompts")
    for case in cases:
        if validate_case(case) or case["split"] != "holdout" or not truth[case["case_id"]]:
            raise ValueError(f"Invalid holdout definition for {case['case_id']}")


def live_references(cases, platform, kr):
    """Recheck the facts and applicable account scope without hashing runtime logs."""
    truth = {}
    for case in cases:
        if case.get("fixture"):
            raise ValueError("This holdout uses no synthetic fixtures")
        item = compute_case_ground_truth(
            case, real_plat=platform, real_kr=kr, fix_elig=platform, fix_kr=kr
        )
        account = case["preconditions"]["creator_id"]
        if account.startswith("cr_"):
            row = platform.execute(
                "SELECT client_platform,client_version,account_status,is_real_name_verified,"
                "is_incentive_enabled FROM creators WHERE creator_id=?",
                (account,),
            ).fetchone()
            if row is None:
                raise ValueError("Missing holdout-v2 account")
            item["account_scope"] = dict(row)
        if case["category"] == "rag_boundary":
            docs = []
            for doc in item["required_docs"]:
                row = platform.execute(
                    "SELECT * FROM platform_kb_documents WHERE doc_id=? AND status='current'",
                    (doc,),
                ).fetchone()
                if row is None:
                    raise ValueError("Missing holdout-v2 knowledge reference")
                docs.append(
                    {k: v for k, v in dict(row).items() if k not in {"created_at", "updated_at"}}
                )
            item["evidence_hash"] = canonical_digest(docs)
        truth[case["case_id"]] = item
    return truth


def reserve_live_run(out: Path, marker: Path = RESULTS_ROOT / "holdout_v2_run.json") -> None:
    """Allow resuming the original run, but not a second run under another --out."""
    marker.parent.mkdir(parents=True, exist_ok=True)
    try:
        with marker.open("x", encoding="utf-8") as stream:
            json.dump({"directory": str(out.resolve())}, stream)
    except FileExistsError:
        reserved = Path(json.loads(marker.read_text("utf-8"))["directory"])
        if reserved != out.resolve() or not (out / "runs.jsonl").is_file():
            raise ValueError(
                "holdout-v2 already reserved. Resume the original results directory."
            ) from None


def load_frozen(root: Path = ROOT) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    manifest = json.loads((root / "freeze_manifest.json").read_text("utf-8"))
    cases = load_cases_jsonl(root / "boundary_cases.jsonl")
    truth = json.loads((root / "ground_truth.json").read_text("utf-8"))
    if not (
        manifest.get("frozen")
        and manifest.get("version") == "holdout-v2"
        and canonical_digest(cases) == manifest["cases_sha256"]
        and canonical_digest(truth) == manifest["ground_truth_sha256"]
        and rubric_digest() == manifest["rubric_sha256"]
    ):
        raise ValueError("holdout-v2 cases, references or rubric changed. Use a new version.")
    legacy = load_cases_jsonl(CASES_DIR / "boundary_cases.jsonl")
    check_partition(
        cases,
        truth,
        {c["preconditions"].get("creator_id") for c in legacy},
        {c["user_query"].strip() for c in legacy},
    )
    with (
        closing(_open_ro(DATA_DIR / "creator_ops.sqlite")) as platform,
        closing(_open_ro(DATA_DIR / "kuairec_analytics.sqlite")) as kr,
    ):
        if (
            canonical_digest(live_references(cases, platform, kr))
            != manifest["ground_truth_sha256"]
        ):
            raise ValueError(
                "holdout-v2 source facts or account scope changed. Restore the frozen data."
            )
    return cases, truth
