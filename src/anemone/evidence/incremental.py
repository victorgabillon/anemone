"""Opt-in evidence maintenance using the native expansion log and ancestor wave."""

import weakref
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, NoReturn

from anemone.nodes.algorithm_node.algorithm_node import AlgorithmNode

# Public method annotations remain resolvable through get_type_hints.
from anemone.tree_exploration import (  # noqa: TC001
    TreeExploration,
    TreeGrowthStepReport,
)
from anemone.updates.ancestor_wave import propagate_dirty_ancestors

from .adapters import live_nodes_bottom_up, live_terminal_score
from .reachable import (
    ObservationOrder,
    ReachableEvidenceError,
    ReachableObservation,
    reduce_reachable,
)


@dataclass(slots=True)
class EvidenceUpdate:
    """Work performed by one update; counts include local and ancestor reductions."""

    created: int = 0
    recomputed: int = 0
    changed: int = 0
    ancestors: int = 0


@dataclass(slots=True)
class _Entry[NodeT: AlgorithmNode[Any]]:
    """Keep exact identity without retaining a discarded runtime's nodes."""

    node: weakref.ReferenceType[NodeT]
    observation: ReachableObservation | None = None


class ReachableEvidencePropagator[NodeT: AlgorithmNode[Any]]:
    """Maintain one consumer-defined quantity on one exact live search runtime.

    Use ``step()`` instead of ``search.step()`` to include maintenance, or call
    ``update()`` immediately after each native step. Reads refuse an unconsumed
    expansion. Arbitrary local facts require explicit ``local_changes`` for all
    nodes whose extractor output changed, including derived facts on ancestors.
    Pure evaluator replacement/reevaluation needs no terminal-evidence rebuild.

    Graph surgery, rollback, skipped waves, or failed updates require a new
    instance on an authenticated runtime. This is not a mutation detector for
    arbitrary direct writes to nodes. No state is read, search value is changed,
    node field is added, or checkpoint format is extended by this component.
    Runtime/node references are weak. Extractors must not retain the runtime.
    """

    def __init__(
        self,
        search: TreeExploration[NodeT],
        *,
        order: ObservationOrder,
        local_value: Callable[[NodeT], float | None] = live_terminal_score,
    ) -> None:
        """Reconstruct from validated metadata, with the same reducer as batch."""
        # Validate even an empty graph's order through the authoritative reducer.
        reduce_reachable("order-check", None, (), order=order)
        self._owner = weakref.ref(search)
        self._tree = weakref.ref(search.tree)
        self._local_value = local_value
        self._order = order
        self._entries: dict[int, _Entry[NodeT]] = {}
        self._valid = True
        self.last_update = EvidenceUpdate()
        self._runtime()
        for node in live_nodes_bottom_up(search.tree):
            self._register(node)
            self._recompute(node, self.last_update)
        if len(self._entries) != search.tree.nodes_count:
            self._fail("Tree node count disagrees with evidence metadata.")
        self._entry(search.tree.root_node)
        self._stamp = self._current_stamp(search)

    def _fail(self, message: str) -> NoReturn:
        self._valid = False
        raise ReachableEvidenceError(message)

    def _runtime(self) -> TreeExploration[NodeT]:
        owner = self._owner()
        if not self._valid or owner is None:
            self._fail("Evidence owner expired or update failed; reconstruct evidence.")
        # Narrowly reuse the native invalidation guard without adding hot-path
        # checks/fields to every disabled runtime or modifying prepared install.
        owner._require_valid_runtime()  # pyright: ignore[reportPrivateUsage]  # pylint: disable=protected-access
        if owner.tree is not self._tree():
            self._fail("Evidence belongs to a replaced tree; reconstruct evidence.")
        return owner

    @staticmethod
    def _current_stamp(search: TreeExploration[NodeT]) -> tuple[int, int, int]:
        return (
            search.tree.nodes_count,
            search.tree.branch_count,
            id(search.latest_tree_expansions),
        )

    def _register(self, node: NodeT) -> None:
        if node.id in self._entries:
            self._fail(f"Duplicate evidence node ID {node.id}.")
        self._entries[node.id] = _Entry(weakref.ref(node))

    def _entry(self, node: NodeT) -> _Entry[NodeT]:
        entry = self._entries.get(node.id)
        if entry is None or entry.node() is not node:
            self._fail(
                f"Unknown/replaced evidence node {node.id}; reconstruct evidence."
            )
        return entry

    def _recompute(self, node: NodeT, work: EvidenceUpdate) -> bool:
        entry = self._entry(node)

        def children() -> Iterable[ReachableObservation | None]:
            for child in node.iter_child_nodes():
                if child.tree_depth <= node.tree_depth:
                    self._fail("Evidence requires strictly increasing edge depths.")
                yield self._entry(child).observation

        observation = reduce_reachable(
            str(node.id), self._local_value(node), children(), order=self._order
        )
        work.recomputed += 1
        changed = observation != entry.observation
        if changed:
            work.changed += 1
            entry.observation = observation
        return changed

    def for_node(self, node: NodeT) -> ReachableObservation | None:
        """Read in O(1), requiring this exact node and a consumed expansion wave."""
        owner = self._runtime()
        if self._current_stamp(owner) != self._stamp:
            message = (
                "Unconsumed search expansion; call update() before evidence reads."
            )
            raise ReachableEvidenceError(message)
        return self._entry(node).observation

    def update(self, *, local_changes: Iterable[NodeT] = ()) -> EvidenceUpdate:
        """Consume the latest wave, plus explicitly notified local fact changes.

        New connections seed parents even when the child's observation did not
        change. A changed witness at equal score also propagates. The scheduler
        stops at unchanged observations; predictions/PV deltas are not seeds.
        """
        owner = self._runtime()
        # Do not expose partial results if extraction, admission or propagation
        # fails. Rollback is reconstruction, not resetting this validity flag.
        self._valid = False
        work = EvidenceUpdate()
        try:
            seeds: set[NodeT] = set()
            if self._current_stamp(owner) != self._stamp:
                expansions = list(owner.latest_tree_expansions)
                created = {e.child_node for e in expansions if e.creation_child_node}
                edges = sum(e.parent_node is not None for e in expansions)
                expected = (self._stamp[0] + len(created), self._stamp[1] + edges)
                if self._current_stamp(owner)[:2] != expected:
                    self._fail(
                        "Skipped expansion or structural rollback; reconstruct evidence."
                    )
                for node in created:
                    self._register(node)
                work.created = len(created)
                for expansion in expansions:
                    child, parent = expansion.child_node, expansion.parent_node
                    self._entry(child)
                    if parent is not None:
                        self._entry(parent)
                        if expansion.branch_key is None:
                            self._fail("A non-root expansion needs a branch key.")
                        if parent.child_for_branch(expansion.branch_key) is not child:
                            self._fail("Expansion log disagrees with the current edge.")
                        if parent not in child.parent_nodes:
                            self._fail(
                                "Expansion is missing its reciprocal parent link."
                            )
                    seeds.add(child)
                for node in sorted(created, key=lambda n: n.tree_depth, reverse=True):
                    self._recompute(node, work)
            for node in sorted(
                set(local_changes), key=lambda n: n.tree_depth, reverse=True
            ):
                if self._recompute(node, work):
                    seeds.add(node)
            touched = propagate_dirty_ancestors(
                seeds, recompute_node=lambda node: self._recompute(node, work)
            )
            work.ancestors = len(touched)
        except BaseException:
            self._valid = False
            raise
        self._stamp = self._current_stamp(owner)
        self.last_update = work
        self._valid = True
        return work

    def step(self) -> TreeGrowthStepReport:
        """Run one unmodified native step and maintain this observation afterwards."""
        owner = self._runtime()
        if self._current_stamp(owner) != self._stamp:
            self._fail("Consume the previous expansion before calling evidence.step().")
        try:
            report = owner.step()
        except BaseException:
            self._valid = False
            raise
        self.update()
        return report
