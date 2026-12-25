"""Reproducible boundary test case generators."""

from __future__ import annotations

from typing import Any

__all__ = ["generate_and_save", "generate_boundary_cases"]


def generate_and_save(*, rebuild: bool = False) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    # Keep python -m ...generators.generate_cases from preloading the entry point.
    from .generate_cases import generate_and_save as generate

    return generate(rebuild=rebuild)


def generate_boundary_cases() -> list[dict[str, Any]]:
    from .generate_cases import generate_boundary_cases as generate

    return generate()
