"""Run: python -m tests.test_controlled_search --native PATH_TO_NATIVE_EXAMPLE."""

import argparse
import copy
import json
import subprocess
from pathlib import Path

import pytest

from tests.controlled_search import references
from tests.controlled_search.runner import run, run_parallel, summary
from tests.controlled_search.trace import (
    DecisionTape,
    divergence,
    first_difference,
    negative_controls,
)

FIXTURE = (
    Path(__file__).resolve().parents[1] / "specs/fixtures/controlled-morpion-v1.json"
)


def cases() -> list[dict]:
    """Read the small shared profile inputs."""
    return json.loads(FIXTURE.read_text())["cases"]


@pytest.fixture(scope="module", params=cases(), ids=lambda c: c["name"])
def execution(request: pytest.FixtureRequest) -> tuple:
    """Run each real scenario once per language-side test group."""
    case = request.param
    return case, run(case), run(case, restore=True)


def test_controlled_morpion(execution: tuple) -> None:
    """Real B2 policy matches the compact shared fixture and full cold continuation."""
    case, live, restored = execution
    error = first_difference(case["expected"], summary(live))
    assert error is None, error
    error = first_difference(live, restored)
    assert error is None, error
    for name, events in case["draws"].items():
        assert live["steps"][-1]["draws"][name] == len(events)


@pytest.mark.parametrize(
    "events,operation",
    [
        ([], "unit"),
        ([{"kind": "below", "bound": 2, "value": 0}], "unit"),
        ([{"kind": "below", "bound": 2, "value": 0}], "below"),
        ([{"kind": "unit", "value": 1.0}], "unit"),
        ([{"kind": "below", "bound": 3, "value": 3}], "below"),
    ],
)
def test_tape_rejects_divergence(events: list, operation: str) -> None:
    """Reject malformed decisions without advancing the cursor."""
    tape = DecisionTape(events)
    with pytest.raises(AssertionError, match="randomness"):
        tape.random() if operation == "unit" else tape._randbelow(3)
    assert tape.cursor == 0


@pytest.mark.parametrize(
    "category",
    [
        "population",
        "ordering",
        "randomness",
        "topology",
        "values",
        "certainty",
        "complete",
        "pv",
        "predictions",
    ],
)
def test_first_divergence_negative_controls(execution: tuple, category: str) -> None:
    """Perturb actual search observations while leaving the final root score alone."""
    _, full, _ = execution
    observed = full["steps"][1]
    population = next(p for p in observed["population"] if len(p["candidates"]) > 1)
    graph = observed["graph"]["nodes"]
    # Keep real observations but copy only the fields needed by these controls.
    # Full transient graphs are already compared by the paired command/recovery.
    live = {
        "name": full["name"],
        "final_root": full["steps"][-1]["graph"]["nodes"][0]["effective"],
        "steps": [
            None,
            {
                "selection": observed["selection"],
                "population": [
                    {
                        "depth": population["depth"],
                        "candidates": population["candidates"][:2],
                    }
                ],
                "initial": observed["initial"][:2],
                "predictions": observed["predictions"][:2],
                "draws": observed["draws"],
                "graph": {
                    "nodes": [*graph[:2], next(n for n in graph if n["unique_pv"])]
                },
            },
        ],
    }
    changed = copy.deepcopy(live)
    row = changed["steps"][1]
    if category == "population":
        next(p for p in row["population"] if len(p["candidates"]) > 1)[
            "candidates"
        ].reverse()
    elif category == "ordering":
        row["initial"].reverse()
    elif category == "randomness":
        row["draws"]["selection"] += 1
    elif category == "predictions":
        row["predictions"].reverse()
    else:
        graph = row["graph"]["nodes"]
        if category == "topology":
            graph[0]["children"][0]["state"][0] += 1
        elif category == "values":
            graph[1]["direct"]["score"] += 0.5
        elif category == "certainty":
            graph[1]["effective"]["certainty"] = (
                "forced"
                if graph[1]["effective"]["certainty"] == "estimate"
                else "estimate"
            )
        elif category == "complete":
            graph[1]["complete"] = not graph[1]["complete"]
        else:
            next(n for n in graph if n["unique_pv"])["unique_pv"][0][1] += 1
    error = first_difference(live, changed)
    assert error is not None and "steps[1]" in error
    message = divergence({"cases": [live]}, {"cases": [changed]})
    assert (
        message is not None
        and live["name"] in message
        and "step 2" in message
        and "selected parent" in message
    )


def test_controlled_draw_failure_context() -> None:
    """A refused logical draw identifies its case and expansion step."""
    case = copy.deepcopy(cases()[0])
    case["draws"]["allocation"][0]["bound"] = -1
    with pytest.raises(AssertionError, match=f"{case['name']}, step 1.*randomness"):
        run(case)


def test_equal_score_negative_controls(execution: tuple) -> None:
    """A changed decision/input/certainty/restored choice is never score parity."""
    _, live, restored = execution
    assert len(negative_controls(live, restored)) == 4


def test_numerical_profile_does_not_blur_structure() -> None:
    """Allow the named score tolerance while preserving exact types."""
    assert first_difference(1.0, 1.0 + 1e-13) is None
    assert first_difference(1.0, 1.0 + 1e-9) is not None
    assert first_difference(True, 1) is not None
    assert first_difference(1, 1.0 + 1e-13) is not None
    assert first_difference(float("nan"), float("nan")) is not None
    assert first_difference(2**64 - 2, 2**64 - 1) is not None
    assert first_difference(float(2**53), 2**53 + 1) is not None
    assert first_difference(-2, -2.0) is None


def test_controlled_reference_scenarios() -> None:
    """Compare small reference scenarios with their shared expectations."""
    expected = json.loads(FIXTURE.read_text())["references"]
    actual = references.summary(
        {"integer": references.integer(), "nim": references.nim()}
    )
    error = first_difference(expected, actual)
    assert error is None, error


def test_shared_parallel_rollout() -> None:
    """Preserve parallel edges and actual existing-edge traversal."""
    fixture = json.loads(FIXTURE.read_text())["parallel"]
    actual = run_parallel(fixture)
    error = first_difference(fixture["expected"], actual)
    assert error is None, error
    assert [p["traversals"] for p in actual[-1]["paths"]] == [1, 1]


@pytest.mark.parametrize("variant", ["5T", "5D"])
def test_rooted_action_profile_and_ordinary_order(variant: str) -> None:
    """Check raw/canonical action equivalence without changing ordinary order."""
    from atomheart.games.morpion import MorpionDynamics, initial_state
    from atomheart.games.morpion.dynamics import transform_action_rooted
    from atomheart.games.morpion.state import Variant

    from tests.controlled_search.morpion import (
        Dynamics,
        State,
        canonical,
        mapped_action,
        reference_actions,
    )

    dynamics = MorpionDynamics()
    board = initial_state(Variant(variant))
    prefix = []
    for _ in range(6):
        branch = reference_actions(board)[0]
        prefix.append(branch)
        board = dynamics.next_state(board, branch)
    expected = canonical(board)[0]
    for symmetry in range(8):
        transformed = initial_state(Variant(variant))
        for branch in prefix:
            transformed = dynamics.next_state(
                transformed, transform_action_rooted(branch, symmetry)
            )
        before = dynamics.legal_actions(transformed).get_all()
        _, maps = canonical(transformed)
        raw = reference_actions(transformed)
        assert raw == dynamics.all_legal_actions(transformed)
        representatives = Dynamics(True).legal_actions(State(transformed)).get_all()
        keys = [mapped_action(a, maps) for a in representatives]
        assert keys == sorted(set(mapped_action(a, maps) for a in raw))
        assert canonical(transformed)[0] == expected
        assert dynamics.legal_actions(transformed).get_all() == before


def main() -> None:
    """Compare full transient observations from both independent engines."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    args = parser.parse_args()
    # Compilation is explicit and separate; this command never installs tools.
    raw = subprocess.run(
        [str(args.native.resolve()), str(FIXTURE)],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if raw.returncode:
        raise SystemExit(raw.stderr)
    native = json.loads(raw.stdout)
    expected = {
        "profile": "morpion-universal-v1",
        "cases": [run(case) for case in cases()],
        "parallel": run_parallel(json.loads(FIXTURE.read_text())["parallel"]),
        "references": {"integer": references.integer(), "nim": references.nim()},
    }
    error = divergence(expected, native)
    if error:
        raise SystemExit(error)
    restored = run(cases()[0], restore=True)
    error = first_difference(expected["cases"][0], restored)
    if error:
        message = f"cold continuation: {error}"
        raise SystemExit(message)
    for witness in negative_controls(expected["cases"][0], restored):
        print(f"Rejected negative control: {witness}")
    print(
        f"Equivalent: {len(expected['cases'])} Morpion cases plus Integer, Nim and parallel traversal; all settled steps, populations, decisions, topology, values and evidence match."
    )


if __name__ == "__main__":
    main()


def test_controlled_checkpoint_summary_identity() -> None:
    """Restored registry keys must match future controlled transposition keys."""
    from atomheart.games.morpion import initial_state
    from atomheart.games.morpion.state import Variant

    from tests.controlled_search.morpion import Codec, State

    state = State(initial_state(Variant("5T")))
    summary = Codec().dump_state_summary(state)
    assert summary.tag == state.tag
    assert summary.tag != state.board.tag
