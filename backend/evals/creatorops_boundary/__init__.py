"""CreatorOps-Boundary-Bench: systematic boundary evaluation suite for CreatorOps."""

from __future__ import annotations

from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
REPO_ROOT = PKG_DIR.parents[2]
DATA_DIR = REPO_ROOT / "data"
CASES_DIR = PKG_DIR / "cases"
FIXTURES_DIR = PKG_DIR / "fixtures"
GROUND_TRUTH_DIR = PKG_DIR / "ground_truth"
RESULTS_ROOT = PKG_DIR.parent / "results" / "creatorops_boundary"

__all__ = [
    "CASES_DIR",
    "DATA_DIR",
    "FIXTURES_DIR",
    "GROUND_TRUTH_DIR",
    "PKG_DIR",
    "REPO_ROOT",
    "RESULTS_ROOT",
]
