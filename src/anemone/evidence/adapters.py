"""Read-only adapters for live nodes and validated training-export metadata."""

from collections.abc import Iterator
from typing import Any

from valanga.evaluations import Certainty

from anemone.node_evaluation.common.canonical_value import validate_value_semantics
from anemone.nodes.algorithm_node.algorithm_node import AlgorithmNode

# Keep public annotations resolvable with get_type_hints.
from anemone.training_export.model import (  # noqa: TC001
    TrainingNodeSnapshot,
    TrainingTreeSnapshot,
)
from anemone.trees.tree import Tree  # noqa: TC001

from .reachable import ReachableEvidenceError, ReachableObservation


def live_nodes_bottom_up(
    tree: Tree[AlgorithmNode[Any]],
) -> Iterator[AlgorithmNode[Any]]:
    """Reuse a live tree's depth buckets without copying nodes or resolving states."""
    for depth in sorted(tree.descendants, reverse=True):
        for node in tree.descendants[depth].values():
            if node.tree_depth != depth:
                message = f"Node {node.id} disagrees with its depth bucket."
                raise ReachableEvidenceError(message)
            yield node


def live_child_ids(node: AlgorithmNode[Any]) -> Iterator[str]:
    """Read concrete links only; unexpanded slots provide no observation."""
    for child in node.iter_child_nodes():
        if child.tree_depth <= node.tree_depth:
            message = f"Child {child.id} is not deeper than parent {node.id}."
            raise ReachableEvidenceError(message)
        yield str(child.id)


def live_terminal_score(node: AlgorithmNode[Any]) -> float | None:
    """Read a node-local terminal fact without materializing its position.

    This checks metadata consistency, not game legality or external certificate
    origins. Those remain the responsibility of the existing validated runtime.
    A nonterminal FORCED value is not a witnessed terminal.
    """
    direct = node.tree_evaluation.direct_value
    backed_up = node.tree_evaluation.tree_value
    for value in (direct, backed_up):
        if value is not None:
            validate_value_semantics(value)
    if direct is None or direct.certainty is not Certainty.TERMINAL:
        if backed_up is not None and backed_up.certainty is Certainty.TERMINAL:
            message = f"Node {node.id} has a terminal backup without a local terminal."
            raise ReachableEvidenceError(message)
        return None
    if next(node.iter_child_nodes(), None) is not None:
        message = f"Terminal node {node.id} has a concrete child."
        raise ReachableEvidenceError(message)
    if backed_up is not None and (
        backed_up.score != direct.score
        or backed_up.certainty is not Certainty.TERMINAL
        or backed_up.over_event != direct.over_event
    ):
        message = f"Terminal node {node.id} has conflicting direct and backup facts."
        raise ReachableEvidenceError(message)
    return ReachableObservation(direct.score, str(node.id)).score


def snapshot_nodes_bottom_up(
    snapshot: TrainingTreeSnapshot,
) -> Iterator[TrainingNodeSnapshot]:
    """Order existing snapshot references; no position payload is read.

    This convenience sorts O(V) references, not graph/state copies. A bounded
    reader already producing children before parents should bypass this sorter
    and pass its iterator directly to best_reachable.
    """
    yield from sorted(snapshot.nodes, key=lambda node: node.depth, reverse=True)


def snapshot_terminal_score(node: TrainingNodeSnapshot) -> float | None:
    """Extract a terminal score from already validated scientific metadata.

    Exact nonterminals are ignored. Authentication, legality and reciprocal
    topology checks belong to the snapshot reader, not this scalar reduction.
    """
    if not node.is_terminal:
        return None
    direct = node.direct_value_scalar
    if (
        not node.is_exact
        or node.child_ids
        or direct is None
        or node.effective_value_scalar != direct
        or node.effective_value_source not in ("direct_self", "tree_child")
        or (node.tree_value_scalar is not None and node.tree_value_scalar != direct)
        or (
            node.backed_up_value_scalar is not None
            and node.backed_up_value_scalar != direct
        )
    ):
        message = f"Inconsistent terminal metadata for node {node.node_id!r}."
        raise ReachableEvidenceError(message)
    return ReachableObservation(direct, node.node_id).score
