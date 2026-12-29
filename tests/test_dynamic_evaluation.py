"""Run python -m tests.test_dynamic_evaluation --native PATH_TO_NATIVE_EXAMPLE."""

import argparse
import copy
import json
import subprocess
from pathlib import Path

import pytest

from tests.controlled_search.dynamic import diamond
from tests.controlled_search.runner import run, summary
from tests.controlled_search.trace import (
    divergence,
    first_difference,
    negative_controls,
)

FIXTURE = (
    Path(__file__).resolve().parents[1] / "specs/fixtures/dynamic-evaluation-v1.json"
)


@pytest.mark.parametrize(
    "case", json.loads(FIXTURE.read_text())["cases"], ids=lambda c: c["name"]
)
def test_dynamic_morpion(case: dict) -> None:
    """Future predictions, selected refresh and cold continuation use actual engines."""
    live = run(case)
    assert first_difference(case["expected"], summary(live)) is None
    restored = run(case, restore=True)
    assert first_difference(live, restored) is None
    assert len(negative_controls(live, restored)) == 4
    changed = copy.deepcopy(live["steps"][0]["refresh"]["origins"])
    changed[1][1] = -1
    assert first_difference(live["steps"][0]["refresh"]["origins"], changed) is not None


def test_dynamic_diamond() -> None:
    """Independent small shared-child recommendation control."""
    assert (
        first_difference(json.loads(FIXTURE.read_text())["diamond"], diamond()) is None
    )


def main() -> None:
    """Compare complete R9 observations; no implicit build or installation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    args = parser.parse_args()
    raw = subprocess.run(
        [str(args.native.resolve()), str(FIXTURE)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if raw.returncode:
        raise SystemExit(raw.stderr)
    expected = {
        "profile": "dynamic-evaluation-v1",
        "cases": [run(c) for c in json.loads(FIXTURE.read_text())["cases"]],
        "diamond": diamond(),
    }
    error = divergence(expected, json.loads(raw.stdout))
    if error:
        raise SystemExit(error)
    restored = run(json.loads(FIXTURE.read_text())["cases"][0], restore=True)
    error = first_difference(expected["cases"][0], restored)
    if error:
        message = f"cold continuation: {error}"
        raise SystemExit(message)
    for witness in negative_controls(expected["cases"][0], restored):
        print(f"Rejected negative control: {witness}")
    print(
        "Equivalent dynamic lifecycle: diamond and Morpion 5T/5D; generations, ordered predictions, values, evidence and subsequent selection match."
    )


if __name__ == "__main__":
    main()
