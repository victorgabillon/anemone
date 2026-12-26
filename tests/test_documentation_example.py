"""Keep the tutorial's one authoritative script executable through the public API."""

import runpy
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ("branch_limit", "expected_action", "expected_value"),
    [(2, "A", 9.0), (6, "B", 6.0)],
)
def test_first_search(
    branch_limit: int, expected_action: str, expected_value: float
) -> None:
    """Extra search corrects an optimistic prediction and changes the action."""
    example = Path(__file__).resolve().parents[1] / "docs/examples/first_search.py"
    namespace = runpy.run_path(str(example))
    action, value = namespace["run"](branch_limit)
    assert action == expected_action
    assert value == pytest.approx(expected_value)
