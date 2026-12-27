"""Child-local evaluation work must not scan siblings or resolve lazy states."""

from types import SimpleNamespace
from typing import Any

import pytest
from valanga import Color
from valanga.evaluations import Certainty, Value

from anemone.node_evaluation.tree.adversarial.node_minmax_evaluation import (
    NodeMinmaxEvaluation,
)
from anemone.node_evaluation.tree.node_tree_evaluation import NodeTreeEvaluationState
from anemone.node_evaluation.tree.single_agent.node_max_evaluation import (
    NodeMaxEvaluation,
)
from anemone.nodes.tree_node import TreeNode
from tests.fakes_tree_evaluation import FakeChildEvaluation, FakeOverEvent


class _LazyState:
    def __init__(self, *, allow: bool = False, turn: Color = Color.WHITE) -> None:
        self.allow = allow
        self.value = SimpleNamespace(turn=turn)
        self.reads = 0

    def get(self) -> Any:
        """Detect unnecessary materialization through a real TreeNode handle."""
        self.reads += 1
        assert self.allow, "Child-local work resolved the lazy game state"
        return self.value


def _node(handle: _LazyState) -> TreeNode[Any, Any]:
    return TreeNode(id_=7, tree_depth_=0, state_handle_=handle, parent_nodes_=None)


def _no_siblings(*_args: Any) -> Any:
    pytest.fail("Single-child work enumerated sibling links")


@pytest.mark.parametrize(
    "family", [NodeTreeEvaluationState, NodeMaxEvaluation, NodeMinmaxEvaluation]
)
@pytest.mark.parametrize("width", [1, 4096])
def test_child_lookup_is_local_and_state_free(
    family: type[Any], width: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A transposed child, parallel edges, absent links and empty slots stay local."""
    handle = _LazyState()
    node = _node(handle)
    child = SimpleNamespace(id=11, tree_evaluation=FakeChildEvaluation(3.0))
    child.tree_evaluation.best_branch_sequence = [99]
    for branch in range(width):
        node.set_child_for_branch(branch, child)
    node.set_child_for_branch(-1, None)
    evaluation = family(tree_node=node)
    monkeypatch.setattr(TreeNode, "iter_child_links", _no_siblings)

    assert evaluation.child_tree_evaluation(0) is child.tree_evaluation
    assert (
        evaluation.child_value_candidate(width - 1) == child.tree_evaluation.get_value()
    )
    assert evaluation.best_branch_line_from_child(0) == [0, 99]
    assert evaluation.child_tree_evaluation(-1) is None
    assert evaluation.child_tree_evaluation(-2) is None
    assert evaluation.child_value_candidate(-1) is None
    assert handle.reads == 0


def test_fallback_only_enumerates_links_once_without_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The operation that needs all branches retains order and empty slots."""
    handle = _LazyState()
    node = _node(handle)
    shared = SimpleNamespace(id=11)
    for branch, child in [(1, None), (2, shared), (3, shared)]:
        node.set_child_for_branch(branch, child)
    calls = 0
    original = TreeNode.iter_child_links

    def links(self: Any) -> Any:
        nonlocal calls
        calls += 1
        return original(self)

    monkeypatch.setattr(TreeNode, "iter_child_links", links)
    evaluation = NodeMaxEvaluation(tree_node=node)
    assert evaluation._ordered_candidate_branches_with_child_fallback([2, 2, 99]) == (
        2,
        1,
        3,
    )
    assert calls == 1
    assert handle.reads == 0


def test_stateless_projection_and_pv_do_not_load_parent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The existing optional objective hook avoids state reads during ranking."""
    handle = _LazyState()
    node = _node(handle)
    child = SimpleNamespace(id=11, tree_evaluation=FakeChildEvaluation(3.0))
    child.tree_evaluation.best_branch_sequence = [99]
    node.set_child_for_branch(0, child)
    evaluation = NodeMaxEvaluation(tree_node=node)
    monkeypatch.setattr(TreeNode, "iter_child_links", _no_siblings)
    key = evaluation._compute_branch_ordering_key(0)
    assert key.primary_score == 3.0
    assert key.stable_tiebreak_id == 11
    evaluation.decision_ordering.branch_ordering_keys[0] = key
    assert evaluation.one_of_best_children_becomes_best_next_node()
    assert evaluation.best_branch_sequence == [0, 99]
    assert not evaluation.update_best_branch_sequence({0})
    assert handle.reads == 0


@pytest.mark.parametrize("turn, expected", [(Color.WHITE, -3.0), (Color.BLACK, 3.0)])
def test_stateful_projection_reads_only_required_state(
    turn: Color, expected: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Adversarial projection still observes side to move without scanning links."""
    handle = _LazyState(allow=True, turn=turn)
    node = _node(handle)
    node.set_child_for_branch(
        0, SimpleNamespace(id=11, tree_evaluation=FakeChildEvaluation(3.0))
    )
    evaluation = NodeMinmaxEvaluation(tree_node=node)
    monkeypatch.setattr(TreeNode, "iter_child_links", _no_siblings)
    assert evaluation._compute_branch_ordering_key(0).primary_score == expected
    assert handle.reads == 1
    event = FakeOverEvent(winner=Color.WHITE, _is_over=True)
    assert evaluation._exact_outcome_polarity(
        over_event=event, child_value=Value(score=3.0, certainty=Certainty.ESTIMATE)
    ) == (1 if turn is Color.WHITE else -1)
    assert handle.reads == 2


def test_missing_backup_policy_does_not_load_or_enumerate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even the refusal boundary needs only the node ID."""
    handle = _LazyState()
    evaluation = NodeTreeEvaluationState(tree_node=_node(handle))
    monkeypatch.setattr(TreeNode, "iter_child_links", _no_siblings)
    with pytest.raises(RuntimeError, match=r"node 7.*no backup_policy"):
        evaluation.backup_from_children(set(), set())
    assert handle.reads == 0


@pytest.mark.parametrize("family", [NodeMaxEvaluation, NodeMinmaxEvaluation])
@pytest.mark.parametrize("width", [0, 1, 3])
def test_runtime_top_two_matches_existing_order_for_sparse_shared_links(
    family: type[Any],
    width: int,
) -> None:
    """Empty slots and parallel exact children retain order and edge counts."""
    handle = _LazyState(allow=True)
    node = _node(handle)
    shared = SimpleNamespace(id=11, tree_evaluation=FakeChildEvaluation(1.0))
    shared.tree_evaluation.direct_value = Value(score=1.0, certainty=Certainty.FORCED)
    shared.tree_evaluation.minmax_value = shared.tree_evaluation.direct_value
    other = SimpleNamespace(id=12, tree_evaluation=FakeChildEvaluation(2.0))
    for branch in range(width):
        node.set_child_for_branch(branch, shared if branch < 2 else other)
    node.set_child_for_branch(-1, None)
    evaluation = family(tree_node=node)
    evaluation.update_branches_values(set(range(width)))
    expected = evaluation.decision_ordered_branches()
    evaluation.backup_runtime.refresh_from_node_eval(node_eval=evaluation)
    assert evaluation.backup_runtime.best_branch == (expected[0] if expected else None)
    assert evaluation.backup_runtime.second_best_branch == (
        expected[1] if len(expected) > 1 else None
    )
    assert evaluation.backup_runtime.exact_child_count == min(width, 2)
