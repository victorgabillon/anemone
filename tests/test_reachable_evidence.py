"""Independent examples and invariants for optional reachable observations."""

import gc
import math
import weakref
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from random import Random
from types import SimpleNamespace
from typing import Any, cast, get_type_hints

import pytest
from valanga import Color, Outcome
from valanga.evaluations import Certainty, Value
from valanga.over_event import OverEvent

from anemone.evidence import (
    ObservationOrder,
    ReachableEvidenceError,
    ReachableObservation,
    best_reachable,
    live_child_ids,
    live_nodes_bottom_up,
    live_terminal_score,
    reduce_reachable,
    snapshot_nodes_bottom_up,
    snapshot_terminal_score,
)
from anemone.node_evaluation.tree.single_agent.node_max_evaluation import (
    NodeMaxEvaluation,
)
from anemone.nodes.algorithm_node.algorithm_node import AlgorithmNode
from anemone.nodes.state_handles import MaterializedStateHandle
from anemone.nodes.tree_node import TreeNode
from anemone.training_export import (
    TrainingTreeSnapshot,
    build_training_node_snapshot,
    training_tree_snapshot_from_dict,
    training_tree_snapshot_to_dict,
)
from anemone.trees.descendants import RangedDescendants
from anemone.trees.tree import Tree
from anemone.updates.value_propagator import ValuePropagator


@dataclass
class _Row:
    """Metadata only; local observations need not be terminal outcomes."""

    key: str
    children: tuple[str, ...] = ()
    value: float | None = None


def _compute(
    rows: Iterable[_Row], order: ObservationOrder = ObservationOrder.MAX
) -> Mapping[str, ReachableObservation | None]:
    return best_reachable(
        rows,
        node_id=lambda row: row.key,
        child_ids=lambda row: row.children,
        local_value=lambda row: row.value,
        order=order,
    )


@pytest.mark.parametrize("order", list(ObservationOrder))
def test_single_terminal_and_explicit_absence(order: ObservationOrder) -> None:
    """Verify single terminal and explicit absence."""
    result = _compute([_Row("leaf", value=0.0), _Row("unknown")], order)
    assert result["leaf"] == ReachableObservation(0.0, "leaf")
    assert result["unknown"] is None
    assert _compute([], order) == {}
    assert _compute([_Row("leaf"), _Row("parent", ("leaf",))], order)["parent"] is None


@pytest.mark.parametrize(
    ("order", "expected"),
    [(ObservationOrder.MAX, 80.0), (ObservationOrder.MIN, 65.0)],
)
def test_multiple_terminals_and_shared_descendant(
    order: ObservationOrder, expected: float
) -> None:
    """Verify multiple terminals and shared descendant."""
    rows = [
        _Row("low", value=65.0),
        _Row("high", value=80.0),
        _Row("left", ("low", "high")),
        _Row("right", ("high",)),
        _Row("root", ("left", "right", "right")),
    ]
    result = _compute(iter(rows), order)
    assert result["root"] is not None
    assert result["root"].score == expected
    assert result["right"] == ReachableObservation(80.0, "high")


@pytest.mark.parametrize("order", list(ObservationOrder))
def test_ties_include_local_node_and_ignore_input_order(
    order: ObservationOrder,
) -> None:
    """Verify ties include local node and ignore input order."""
    for children in [("z", "a"), ("a", "z")]:
        result = _compute(
            [_Row("z", value=75.0), _Row("a", value=75.0), _Row("root", children)],
            order,
        )
        assert result["root"] == ReachableObservation(75.0, "a")
    assert reduce_reachable(
        "0", 75.0, [ReachableObservation(75.0, "a")], order=order
    ) == ReachableObservation(75.0, "0")
    assert math.copysign(1, ReachableObservation(-0.0, "a").score) == 1


def test_minimax_witness_is_not_a_guaranteed_outcome() -> None:
    """Verify minimax witness is not a guaranteed outcome."""
    rows = [
        _Row("win", value=1.0),
        _Row("loss", value=-1.0),
        _Row("draw1", value=0.0),
        _Row("draw2", value=0.0),
        _Row("min_left", ("win", "loss")),
        _Row("min_right", ("draw1", "draw2")),
        _Row("max_root", ("min_left", "min_right")),
    ]
    assert _compute(rows)["max_root"] == ReachableObservation(1.0, "win")
    assert max(min(1.0, -1.0), min(0.0, 0.0)) == 0.0


def test_generic_reuse_peak_memory_and_two_quantities_in_one_pass() -> None:
    """A task DAG exposes peak measured memory, not a game-value bound."""
    rows = [_Row("compile", value=40.0), _Row("link", value=12.0)]
    rows.append(_Row("pipeline", ("compile", "link"), 8.0))
    peak: dict[str, ReachableObservation | None] = {}
    terminal: dict[str, ReachableObservation | None] = {}
    visits: list[str] = []
    for row in rows:
        visits.append(row.key)
        peak[row.key] = reduce_reachable(
            row.key,
            row.value,
            (peak[k] for k in row.children),
            order=ObservationOrder.MAX,
        )
        terminal[row.key] = reduce_reachable(
            row.key,
            row.value if not row.children else None,
            (terminal[k] for k in row.children),
            order=ObservationOrder.MIN,
        )
    assert visits == ["compile", "link", "pipeline"]
    assert peak["pipeline"] == ReachableObservation(40.0, "compile")
    assert terminal["pipeline"] == ReachableObservation(12.0, "link")
    assert peak == _compute(rows)


@pytest.mark.parametrize(
    "rows",
    [
        [_Row("a"), _Row("a")],
        [_Row("a", ("missing",))],
        [_Row("a", ("b",)), _Row("b")],
        [_Row("a", ("a",))],
        [_Row("a", ("b",)), _Row("b", ("a",))],
        [_Row("")],
        [_Row(cast("str", 42))],
    ],
)
def test_invalid_graph_input_is_rejected(rows: list[_Row]) -> None:
    """Verify invalid graph input is rejected."""
    with pytest.raises(ReachableEvidenceError):
        _compute(rows)


@pytest.mark.parametrize(
    "score", [float("nan"), float("inf"), -float("inf"), True, 10**400, "75"]
)
def test_invalid_observation_is_rejected(score: float) -> None:
    """Verify invalid observation is rejected."""
    with pytest.raises(ReachableEvidenceError):
        _compute([_Row("node", value=score)])


def test_order_must_be_explicit_even_for_empty_input() -> None:
    """Verify order must be explicit even for empty input."""
    with pytest.raises(ReachableEvidenceError):
        _compute([], cast("ObservationOrder", "max"))


@pytest.mark.parametrize("order", list(ObservationOrder))
def test_against_independent_reachability_oracle(order: ObservationOrder) -> None:
    """Verify against independent reachability oracle."""
    random = Random(1729)
    for _ in range(10):
        rows = [
            _Row(
                str(i),
                tuple(str(j) for j in range(i) if random.random() < 0.3),
                float(random.randrange(-3, 5)) if random.random() < 0.5 else None,
            )
            for i in range(20)
        ]
        result = _compute(rows, order)
        by_id = {row.key: row for row in rows}
        for start in by_id:
            seen: set[str] = set()
            todo = [start]
            while todo:
                key = todo.pop()
                if key not in seen:
                    seen.add(key)
                    todo.extend(by_id[key].children)
            values = [
                (by_id[key].value, key) for key in seen if by_id[key].value is not None
            ]
            if not values:
                assert result[start] is None
                continue
            scores = [cast("float", score) for score, _ in values]
            score = max(scores) if order is ObservationOrder.MAX else min(scores)
            witness = min(key for value, key in values if value == score)
            assert result[start] == ReachableObservation(score, witness)


def test_result_does_not_retain_nodes_and_is_read_only() -> None:
    """Verify result does not retain nodes and is read only."""
    row = _Row("node", value=12.0)
    ref = weakref.ref(row)
    result = _compute(iter([row]))
    del row
    gc.collect()
    assert ref() is None
    with pytest.raises(TypeError):
        cast("dict[str, ReachableObservation | None]", result)["node"] = None


class _ForbiddenStateHandle:
    """Make any accidental lazy-state access fail the test immediately."""

    def get(self) -> Any:
        error_message = "Evidence must not materialize positions"
        raise AssertionError(error_message)


def _node(node_id: int, depth: int, value: Value) -> AlgorithmNode[Any]:
    structural = TreeNode[AlgorithmNode[Any], Any](
        id_=node_id,
        tree_depth_=depth,
        state_handle_=_ForbiddenStateHandle(),
        parent_nodes_=None,
    )
    evaluation = NodeMaxEvaluation(tree_node=structural, direct_value=value)
    return AlgorithmNode(structural, evaluation, None, None)


def _terminal(score: float) -> Value:
    return Value(
        score,
        Certainty.TERMINAL,
        OverEvent(outcome=Outcome.WIN, winner=Color.WHITE, termination="test"),
    )


def _connect(parent: AlgorithmNode[Any], child: AlgorithmNode[Any]) -> None:
    parent.set_child_for_branch(child.id, child)
    child.add_parent(child.id, parent)


def _propagate_search_values(
    nodes: list[AlgorithmNode[Any]], changed: list[AlgorithmNode[Any]]
) -> None:
    """Prepare real search values, then restore the evidence state-access guard."""
    # Existing backup/PV computation reads state. Only the metadata-only
    # observation/export phase promises not to do so; do not mock the backup.
    with pytest.MonkeyPatch.context() as patch:
        for node in nodes:
            assert isinstance(node.tree_node.state_handle_, _ForbiddenStateHandle)
            patch.setattr(
                node.tree_node,
                "state_handle_",
                MaterializedStateHandle(SimpleNamespace(turn=Color.WHITE)),
            )
        ValuePropagator().propagate_from_changed_nodes(changed)
    assert all(
        isinstance(node.tree_node.state_handle_, _ForbiddenStateHandle)
        for node in nodes
    )


def _tree(nodes: list[AlgorithmNode[Any]]) -> Tree[AlgorithmNode[Any]]:
    descendants = RangedDescendants[AlgorithmNode[Any]]()
    for node in nodes:
        descendants.descendants_at_tree_depth.setdefault(node.tree_depth, {})[
            str(node.id)
        ] = node
    return Tree(nodes[0], descendants)


def _live(tree: Tree[AlgorithmNode[Any]]) -> Mapping[str, ReachableObservation | None]:
    return best_reachable(
        live_nodes_bottom_up(tree),
        node_id=lambda node: str(node.id),
        child_ids=live_child_ids,
        local_value=live_terminal_score,
        order=ObservationOrder.MAX,
    )


def _search_facts(nodes: list[AlgorithmNode[Any]]) -> tuple[object, ...]:
    return tuple(
        (
            node.tree_evaluation.direct_value,
            node.tree_evaluation.tree_value,
            repr(node.tree_evaluation.decision_ordering_),
            repr(node.tree_evaluation.pv_state_),
            tuple(
                (key, child.id if child else None)
                for key, child in node.iter_child_links()
            ),
            node.tree_node.all_branches_generated,
        )
        for node in nodes
    )


def test_masked_terminal_improves_without_changing_estimate_or_pv() -> None:
    """Verify masked terminal improves without changing estimate or pv."""
    root = _node(0, 0, Value(0.0, Certainty.ESTIMATE))
    optimistic = _node(1, 1, Value(90.0, Certainty.ESTIMATE))
    branch = _node(2, 1, Value(0.0, Certainty.ESTIMATE))
    terminal = _node(3, 2, _terminal(75.0))
    _connect(root, optimistic)
    _connect(root, branch)
    _connect(branch, terminal)
    nodes = [root, optimistic, branch, terminal]
    _propagate_search_values(nodes, [terminal])
    effective = root.tree_evaluation.effective_value
    pv = repr(root.tree_evaluation.pv_state_)
    assert effective is not None and effective.score == 90.0
    before = _search_facts(nodes)
    assert _live(_tree(nodes))["0"] == ReachableObservation(75.0, "3")
    assert _search_facts(nodes) == before

    newer = _node(4, 2, _terminal(80.0))
    _connect(branch, newer)
    nodes.append(newer)
    _propagate_search_values(nodes, [newer])
    assert root.tree_evaluation.effective_value == effective
    assert repr(root.tree_evaluation.pv_state_) == pv
    before = _search_facts(nodes)
    assert _live(_tree(nodes))["0"] == ReachableObservation(80.0, "4")
    assert _search_facts(nodes) == before


def _scalar(value: object | None) -> float | None:
    return None if value is None else cast("Value", value).score


def test_real_live_and_exported_metadata_agree_without_state_access() -> None:
    """Verify real live and exported metadata agree without state access."""
    root = _node(0, 0, Value(90.0, Certainty.ESTIMATE))
    leaf = _node(1, 1, _terminal(75.0))
    _connect(root, leaf)
    # Keep one unexplored slot: the evidence must not imply a solved root.
    root.set_child_for_branch(99, None)
    nodes = [root, leaf]
    _propagate_search_values(nodes, [leaf])
    snapshot = TrainingTreeSnapshot(
        root_node_id="0",
        nodes=tuple(
            build_training_node_snapshot(
                node,
                direct_value_extractor=_scalar,
                tree_value_extractor=_scalar,
                effective_value_extractor=_scalar,
            )
            for node in nodes
        ),
    )
    restored = training_tree_snapshot_from_dict(
        training_tree_snapshot_to_dict(snapshot)
    )
    actual = best_reachable(
        snapshot_nodes_bottom_up(restored),
        node_id=lambda node: node.node_id,
        child_ids=lambda node: node.child_ids,
        local_value=snapshot_terminal_score,
        order=ObservationOrder.MAX,
    )
    assert actual == _live(_tree(nodes))
    assert actual["0"] == ReachableObservation(75.0, "1")
    assert not root.tree_evaluation.has_exact_value()


def test_forced_nonterminal_is_not_a_terminal_witness() -> None:
    """Verify forced nonterminal is not a terminal witness."""
    exact = _node(0, 0, Value(80.0, Certainty.FORCED))
    assert _live(_tree([exact]))["0"] is None
    assert exact.tree_evaluation.has_exact_value()


@pytest.mark.parametrize("defect", ["child", "backup", "event"])
def test_inconsistent_live_terminal_facts_are_rejected(defect: str) -> None:
    """Verify inconsistent live terminal facts are rejected."""
    terminal = _node(0, 0, _terminal(75.0))
    if defect == "child":
        _connect(terminal, _node(1, 1, _terminal(76.0)))
    elif defect == "backup":
        terminal.tree_evaluation.backed_up_value = _terminal(76.0)
    else:
        terminal.tree_evaluation.direct_value = Value(75.0, Certainty.TERMINAL)
    with pytest.raises(ValueError):
        live_terminal_score(terminal)


@pytest.mark.parametrize(
    "field",
    [
        "is_exact",
        "child_ids",
        "direct_value_scalar",
        "effective_value_scalar",
        "tree_value_scalar",
        "backed_up_value_scalar",
    ],
)
def test_inconsistent_exported_terminal_facts_are_rejected(field: str) -> None:
    """Verify inconsistent exported terminal facts are rejected."""
    node = build_training_node_snapshot(
        _node(0, 0, _terminal(75.0)),
        direct_value_extractor=_scalar,
        tree_value_extractor=_scalar,
        effective_value_extractor=_scalar,
    )
    changes = {
        "is_exact": False,
        "child_ids": ("unknown",),
        "direct_value_scalar": None,
        "effective_value_scalar": 90.0,
        "tree_value_scalar": 90.0,
        "backed_up_value_scalar": 90.0,
    }
    with pytest.raises(ReachableEvidenceError):
        snapshot_terminal_score(replace(node, **{field: changes[field]}))


def test_existing_shared_subtree_becomes_reachable_without_a_new_terminal() -> None:
    """Verify existing shared subtree becomes reachable without a new terminal."""
    leaf = _node(3, 2, _terminal(75.0))
    root = _node(0, 0, Value(90.0, Certainty.ESTIMATE))
    left = _node(1, 1, Value(90.0, Certainty.ESTIMATE))
    right = _node(2, 1, Value(90.0, Certainty.ESTIMATE))
    _connect(root, left)
    _connect(right, leaf)
    nodes = [root, left, right, leaf]
    assert _live(_tree(nodes))["0"] is None
    _connect(left, leaf)
    before = _search_facts(nodes)
    result = _live(_tree(nodes))
    assert result["0"] == result["1"] == result["2"] == ReachableObservation(75.0, "3")
    assert _search_facts(nodes) == before


@pytest.mark.parametrize("defect", ["bucket", "edge"])
def test_live_depth_inconsistency_is_rejected(defect: str) -> None:
    """Verify live depth inconsistency is rejected."""
    root = _node(0, 0, Value(0.0, Certainty.ESTIMATE))
    leaf = _node(1, 1, _terminal(75.0))
    _connect(root, leaf)
    tree = _tree([root, leaf])
    if defect == "bucket":
        tree.descendants.descendants_at_tree_depth[2] = (
            tree.descendants.descendants_at_tree_depth.pop(1)
        )
    else:
        root.tree_node.tree_depth_ = 1
        tree = _tree([root, leaf])
    with pytest.raises(ReachableEvidenceError):
        _live(tree)


@pytest.mark.parametrize(
    "target",
    [best_reachable, reduce_reachable, live_nodes_bottom_up, snapshot_terminal_score],
)
def test_public_annotations_are_resolvable(target: object) -> None:
    """Verify public annotations are resolvable."""
    assert get_type_hints(target)
