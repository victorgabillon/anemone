"""Keep the maintained learning examples executable through their public APIs."""

import runpy
from html.parser import HTMLParser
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


@pytest.mark.parametrize("count", [0, 1, 2])
def test_selective_search(count: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """All initial children are evaluated although only one path continues."""
    examples = Path(__file__).resolve().parents[1] / "docs/examples"
    monkeypatch.syspath_prepend(str(examples))
    runtime = runpy.run_path(str(examples / "selective_search.py"))["run"](count=count)
    report = runtime.tree_manager.latest_rollout_report
    assert (report.initial_edge_count, report.path_count, report.extra_edge_count) == (
        2,
        count,
        count,
    )
    assert (runtime.tree.nodes_count, runtime.tree.branch_count) == (
        3 + count,
        2 + count,
    )
    root = runtime.tree.root_node
    assert root.all_branches_generated
    children = dict(root.iter_child_links())
    assert set(children) == {"A", "B"}
    assert (
        sum(bool(list(child.iter_child_links())) for child in children.values())
        == count
    )
    assert all(
        expansion.child_node.tree_evaluation.direct_value is not None
        for expansion in runtime.latest_tree_expansions
    )
    assert all(path.stop_reason == "terminal" for path in report.path_reports)


def test_checkpoint_search(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Disk restoration preserves payload, RNG and subsequent public result."""
    examples = Path(__file__).resolve().parents[1] / "docs/examples"
    monkeypatch.syspath_prepend(str(examples))
    namespace = runpy.run_path(str(examples / "checkpoint_search.py"))
    action, value = namespace["run"](tmp_path / "checkpoint")
    assert action == "B"
    assert value == pytest.approx(6.0)
    codec = namespace["ToyCodec"]()
    with pytest.raises(ValueError, match="Unknown toy position"):
        codec.load_anchor_ref("not-in-GAME")


def test_interactive_results_match_search() -> None:
    """The browser presents fixed results produced by the authoritative example."""
    root = Path(__file__).resolve().parents[1]
    namespace = runpy.run_path(str(root / "docs/examples/first_search.py"))
    # The snippet is HTML; use stdlib HTMLParser to inspect its data attributes.
    seen: list[int] = []

    class States(HTMLParser):
        """Read result-state metadata without a browser dependency."""

        def handle_starttag(
            self, tag: str, attrs: list[tuple[str, str | None]]
        ) -> None:
            """Compare every advertised state with the production search result."""
            data = dict(attrs)
            if tag == "section" and data.get("class") == "demo-state":
                budget = int(data["data-budget"])
                seen.append(budget)
                action, value = namespace["run"](budget)
                assert data["data-action"] == action
                assert float(data["data-value"]) == pytest.approx(value)

    States().feed((root / "docs/_includes/first-search.html").read_text())
    assert seen == [2, 6]


@pytest.mark.parametrize("stones", range(1, 9))
def test_subtraction_game(stones: int) -> None:
    """Check every supported pile against the independent multiples-of-three rule."""
    example = Path(__file__).resolve().parents[1] / "docs/examples/subtraction_game.py"
    namespace = runpy.run_path(str(example))
    action, value = namespace["run"](stones)
    expected = -1.0 if stones % 3 == 0 else 1.0
    assert value == expected
    assert 1 <= int(action) <= min(2, stones)
    if expected == 1:
        assert int(action) == stones % 3


def test_subtraction_contracts() -> None:
    """Check immutability, generator reset, terminal sign and invalid actions."""
    from valanga import Color
    from valanga.evaluations import Certainty

    example = Path(__file__).resolve().parents[1] / "docs/examples/subtraction_game.py"
    namespace = runpy.run_path(str(example))
    position, rules = namespace["Position"], namespace["Rules"]()
    start = position(5)
    actions = rules.legal_actions(start)
    assert tuple(actions) == tuple(actions.copy_with_reset()) == (1, 2)
    assert actions.all_generated_keys == actions.get_all() == (1, 2)
    assert actions.more_than_one()
    child = rules.step(start, 2)
    assert (start.stones, start.turn) == (5, Color.WHITE)
    assert (child.next_state.stones, child.next_state.turn) == (3, Color.BLACK)
    assert start.tag != position(5, Color.BLACK).tag
    assert rules.action_from_name(start, rules.action_name(start, 2)) == 2
    for turn, winner, score in [
        (Color.WHITE, Color.WHITE, 1.0),
        (Color.BLACK, Color.BLACK, -1.0),
    ]:
        terminal = rules.step(position(1, turn), 1)
        assert terminal.is_over and terminal.over_event.winner == winner
        assert rules.legal_actions(terminal.next_state).get_all() == ()
        event, value = namespace["Evaluator"]().over.check_obvious_over_events(
            terminal.next_state
        )
        assert event.winner == winner and value == score
    estimate = namespace["Evaluator"]().evaluate(start)
    assert estimate.score == 0 and estimate.certainty == Certainty.ESTIMATE
    assert estimate.over_event is None
    for action in (0, 3, -1):
        with pytest.raises(ValueError, match="available stones"):
            rules.step(start, action)


@pytest.mark.parametrize(
    ("selector", "parents", "edges", "value"),
    [
        ("Uniform", ("a", "b"), 6, 6),
        ("RecurZipfBase", ("b",), 4, 9),
        ("Sequool", ("a",), 4, 5),
        ("Linoo", ("b",), 4, 9),
    ],
)
def test_selector_comparison(
    selector: str,
    parents: tuple[str, ...],
    edges: int,
    value: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check the advertised trace on one common graph and fixed seed."""
    examples = Path(__file__).resolve().parents[1] / "docs/examples"
    monkeypatch.syspath_prepend(str(examples))
    actual_parents, actual_edges, actual_value = runpy.run_path(
        str(examples / "compare_selectors.py")
    )["run"](selector)
    assert (actual_parents, actual_edges) == (parents, edges)
    assert actual_value == pytest.approx(value)


def test_sequool_depth_arithmetic() -> None:
    """The documented shifted-depth schedule is deterministic, including crossover."""
    from random import Random

    from anemone.node_selector.notations_and_statics import zipf_picks

    assert zipf_picks({1: 2, 3: 1}, Random(0), shift=True) == 1
    assert zipf_picks({1: 14, 3: 1}, Random(0), shift=True) == 3


@pytest.mark.parametrize("optimized", [False, True])
@pytest.mark.parametrize("corrupt_rng", [False, True])
def test_checkpoint_cli_verification(optimized: bool, corrupt_rng: bool) -> None:
    """Optimization must retain real verification and reject a corrupted restore."""
    import os
    import subprocess
    import sys

    examples = Path(__file__).resolve().parents[1] / "docs/examples"
    # Subprocesses exercise the actual -O execution contract. An injected restore
    # changes the caller's restored RNG, which the example must reject.
    script = """
import runpy, sys, tempfile
from pathlib import Path
examples = Path(sys.argv[1])
sys.path.insert(0, str(examples))
namespace = runpy.run_path(str(examples / 'checkpoint_search.py'))
if sys.argv[2] == 'corrupt':
    context = namespace['run'].__globals__
    original = context['load_search_from_checkpoint_payload']
    def corrupt(*args, **kwargs):
        runtime = original(*args, **kwargs)
        kwargs['random_generator'].seed(12345)
        return runtime
    context['load_search_from_checkpoint_payload'] = corrupt
with tempfile.TemporaryDirectory() as directory:
    namespace['run'](Path(directory) / 'checkpoint')
print('VERIFIED')
"""
    command = [sys.executable, *(["-O"] if optimized else []), "-c", script]
    result = subprocess.run(
        [*command, str(examples), "corrupt" if corrupt_rng else "valid"],
        check=False,
        capture_output=True,
        text=True,
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
        timeout=10,
    )
    if corrupt_rng:
        assert result.returncode != 0
        assert "RNG differs on restore" in result.stderr
        assert "VERIFIED" not in result.stdout
    else:
        assert result.returncode == 0, result.stderr
        assert "VERIFIED" in result.stdout


def test_backup_demo_arithmetic() -> None:
    """All three static states agree with the documented max/min objectives."""
    root = Path(__file__).resolve().parents[1]
    seen: list[float] = []

    class States(HTMLParser):
        """Validate displayed data without needing JavaScript or a search mock."""

        def handle_starttag(
            self, tag: str, attrs: list[tuple[str, str | None]]
        ) -> None:
            """Check a shared child's effect on both parents."""
            data = dict(attrs)
            if tag == "section" and data.get("class") == "demo-state":
                value = float(data["data-budget"])
                seen.append(value)
                assert float(data["data-max"]) == max(0.5, value)
                assert float(data["data-min"]) == min(0.2, value)

    States().feed((root / "docs/_includes/backup.html").read_text())
    assert seen == [0.4, 0.6, 0.1]
