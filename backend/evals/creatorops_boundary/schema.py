"""Unified boundary case schema, validation, JSONL I/O, and reproducibility helpers."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

VALID_CATEGORIES: tuple[str, ...] = (
    "rag_boundary",
    "eligibility_boundary",
    "data_agent_boundary",
    "multiturn_context_boundary",
    "agent_fault_boundary",
    "isolation_permission_boundary",
    "intent_expression_boundary",
)

CATEGORY_LABELS: dict[str, str] = {
    "rag_boundary": "RAG 知识检索边界",
    "eligibility_boundary": "资格判断临界值",
    "data_agent_boundary": "Data Agent 数据分析边界",
    "multiturn_context_boundary": "多轮对话与上下文边界",
    "agent_fault_boundary": "LangGraph Agent 执行异常",
    "isolation_permission_boundary": "权限与数据隔离边界",
    "intent_expression_boundary": "用户表达与意图识别边界",
}

VALID_PRIORITIES: frozenset[str] = frozenset({"P0", "P1", "P2"})
VALID_DIFFICULTIES: frozenset[str] = frozenset({"medium", "hard", "extreme"})
VALID_SPLITS: frozenset[str] = frozenset({"regression", "holdout"})
VALID_DATA_SOURCES: frozenset[str] = frozenset(
    {"real_kuairec", "real_platform_kb", "synthetic_fixture", "mock_fault", "mixed"}
)
VALID_METHODS: frozenset[str] = frozenset(
    {
        "boundary_value_analysis",
        "equivalence_partitioning",
        "decision_table",
        "counterfactual",
        "metamorphic",
        "minimal_pair",
        "real_data_mining",
        "bad_case_regression",
        "fault_injection",
        "pairwise_combinatorial",
    }
)


@dataclass(slots=True)
class BoundaryCase:
    """Unified, auditable boundary test case schema."""

    case_id: str
    category: str
    subcategory: str
    priority: str
    difficulty: str
    construction_method: str
    data_source: str
    user_query: str
    conversation_history: list[dict[str, Any]] = field(default_factory=list)
    preconditions: dict[str, Any] = field(default_factory=dict)
    fixture: dict[str, Any] = field(default_factory=dict)
    expected_route: str = ""
    expected_tools: list[str] = field(default_factory=list)
    expected_behavior: list[str] = field(default_factory=list)
    forbidden_behavior: list[str] = field(default_factory=list)
    ground_truth: dict[str, Any] = field(default_factory=dict)
    ground_truth_sql: str = ""
    required_evidence: list[str] = field(default_factory=list)
    assertions: list[dict[str, Any]] = field(default_factory=list)
    failure_type: str = ""
    pair_id: str | None = None
    split: str = "regression"
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BoundaryCase:
        return cls(**data)


def canonical_digest(value: Any) -> str:
    """Deterministic SHA-256 hex digest over JSON-canonical data."""
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_case(case: dict[str, Any]) -> list[str]:
    """Validate structural, semantic, and verifiability constraints for a single case."""
    errs: list[str] = []
    cid = str(case.get("case_id") or "")
    if not cid.startswith("BOUNDARY_"):
        errs.append(f"{cid}: case_id must start with 'BOUNDARY_'")
    if case.get("category") not in VALID_CATEGORIES:
        errs.append(f"{cid}: invalid category {case.get('category')!r}")
    if case.get("priority") not in VALID_PRIORITIES:
        errs.append(f"{cid}: invalid priority {case.get('priority')!r}")
    if case.get("difficulty") not in VALID_DIFFICULTIES:
        errs.append(f"{cid}: invalid difficulty {case.get('difficulty')!r}")
    if case.get("construction_method") not in VALID_METHODS:
        errs.append(f"{cid}: invalid construction_method {case.get('construction_method')!r}")
    if case.get("data_source") not in VALID_DATA_SOURCES:
        errs.append(f"{cid}: invalid data_source {case.get('data_source')!r}")
    if case.get("split") not in VALID_SPLITS:
        errs.append(f"{cid}: invalid split {case.get('split')!r}")
    if not case.get("expected_behavior"):
        errs.append(f"{cid}: expected_behavior must be non-empty")
    if not case.get("forbidden_behavior"):
        errs.append(f"{cid}: forbidden_behavior must be non-empty")
    if not case.get("assertions"):
        errs.append(f"{cid}: assertions must be non-empty and machine-verifiable")
    if not str(case.get("description") or "").strip():
        errs.append(f"{cid}: description must be non-empty")
    if not str(case.get("failure_type") or "").strip():
        errs.append(f"{cid}: failure_type must be non-empty")
    return errs


def validate_dataset(cases: list[dict[str, Any]]) -> list[str]:
    """Validate whole-dataset invariants: uniqueness, split ratio, pair/author isolation."""
    errs: list[str] = []
    seen_ids: set[str] = set()
    pair_splits: dict[str, set[str]] = {}
    pair_counts: dict[str, int] = {}
    reg_kr_authors: set[str] = set()
    hold_kr_authors: set[str] = set()

    for c in cases:
        errs.extend(validate_case(c))
        cid = c["case_id"]
        if cid in seen_ids:
            errs.append(f"Duplicate case_id: {cid}")
        seen_ids.add(cid)

        pid = c.get("pair_id")
        if pid:
            pair_splits.setdefault(pid, set()).add(c["split"])
            pair_counts[pid] = pair_counts.get(pid, 0) + 1

        creator = str((c.get("preconditions") or {}).get("creator_id") or "")
        if creator.startswith("kr_author_") and not creator.startswith("kr_author_99"):
            if c["split"] == "regression":
                reg_kr_authors.add(creator)
            else:
                hold_kr_authors.add(creator)

    for pid, splits in pair_splits.items():
        if len(splits) > 1:
            errs.append(f"Pair {pid} crosses regression/holdout splits: {sorted(splits)}")
        if pair_counts[pid] < 2:
            errs.append(f"Pair {pid} has fewer than 2 cases ({pair_counts[pid]})")

    overlap_authors = reg_kr_authors & hold_kr_authors
    if overlap_authors:
        errs.append(f"Real KuaiRec authors leak across regression/holdout splits: {sorted(overlap_authors)}")

    if len(cases) < 100:
        errs.append(f"Dataset size {len(cases)} < 100 minimum requirement")
    return errs


def save_cases_jsonl(cases: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(c, ensure_ascii=False, separators=(",", ":")) for c in cases]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def cases_for_result(result_dir: Path) -> dict[str, dict[str, Any]]:
    from evals.creatorops_boundary import CASES_DIR

    meta = json.loads((result_dir / "manifest.json").read_text("utf-8"))
    root = CASES_DIR / "holdout_v2" if meta.get("dataset") == "holdout-v2" else CASES_DIR
    selected = set(meta.get("selected_ids") or [])
    return {c["case_id"]: c for c in load_cases_jsonl(root / "boundary_cases.jsonl")
            if not selected or c["case_id"] in selected}


def load_cases_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
