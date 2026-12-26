"""Keep the tutorial's one authoritative script executable through the public API."""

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
