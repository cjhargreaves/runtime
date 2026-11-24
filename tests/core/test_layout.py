"""Tests live in an area directory, not directly under tests/."""

from __future__ import annotations

from pathlib import Path

TESTS = Path(__file__).resolve().parents[1]
AREAS = (
    "agents",
    "core",
    "importers",
    "loop",
    "optimizer",
    "planner",
    "serve",
    "telemetry",
    "tracer",
    "traffic",
)


def test_no_test_module_sits_directly_under_tests():
    stray = sorted(p.name for p in TESTS.glob("test_*.py"))
    assert not stray, f"{stray} must move into an area directory: " + ", ".join(
        f"tests/{a}/" for a in AREAS
    )


def test_every_area_directory_is_a_package():
    missing = [a for a in AREAS if not (TESTS / a / "__init__.py").is_file()]
    assert not missing, f"missing __init__.py in: {missing}"
