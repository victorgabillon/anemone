"""Algorithm-aware tree-side phases used by ``TreeExploration``."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, cast

from anemone.indices.index_manager import (
    NodeExplorationIndexManager,
    update_all_indices,
)
from anemone.node_evaluation.common.branch_frontier import (
    require_branch_frontier_aware,
)
from anemone.nodes.algorithm_node.algorithm_node import (
    AlgorithmNode,
)
from anemone.updates.value_propagator import ValuePropagator

from .opening_expansion_config import OpeningExpansionConfig
from .opening_expansion_factory import create_opening_expansion_executor

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from anemone import trees
    from anemone.dynamics import SearchDynamics
    from anemone.node_evaluation.direct import (
        DirectEvaluationOutcome,
        EvaluationQueries,
        NodeDirectEvaluator,
    )
    from anemone.node_selector.opening_instructions import OpeningInstructions
    from anemone.rollouts import RolloutActionSelector, RolloutAllocator
    from anemone.updates.depth_index_propagator import DepthIndexPropagator

    from .opening_expansion_budget import OpeningExpansionBudget
    from .opening_expansion_executor import (
        OpeningExpansionExecutor,
    )
    from .tree_expander import TreeExpansions
    from .tree_manager import TreeManager


class BestLinePrintable(Protocol):
    """Evaluation capability for rendering the current best line."""

    def print_best_line(self) -> None:
        """Print the best line from the current node."""
        ...


@dataclass(slots=True)
class _DirectNodeEvaluation[NodeT: AlgorithmNode[Any] = AlgorithmNode[Any]]:
    """Direct-evaluation unit shared by expansion and explicit reevaluation."""

    evaluation_queries: EvaluationQueries
    get_node_evaluator: Callable[[], NodeDirectEvaluator | None]

    def evaluate_expansions(self, tree_expansions: TreeExpansions[NodeT]) -> None:
        """Stage newly created children and run direct evaluation."""
        self.evaluate_nodes(
            self._created_nodes_for_direct_evaluation(tree_expansions=tree_expansions),
            clear_existing_direct_values=False,
            skip_terminal_nodes=False,
        )

    def evaluate_nodes(
        self,
        nodes: Sequence[NodeT],
        *,
        clear_existing_direct_values: bool,
        skip_terminal_nodes: bool,
        preserve_certified_values: bool = False,
    ) -> DirectEvaluationOutcome[Any]:
        """Evaluate an arbitrary node batch through the shared direct-evaluator."""
        node_evaluator = self.get_node_evaluator()
        assert node_evaluator is not None
        return node_evaluator.evaluate_nodes(
            nodes=nodes,
            evaluation_queries=self.evaluation_queries,
            clear_existing_direct_values=clear_existing_direct_values,
            skip_terminal_nodes=skip_terminal_nodes,
            preserve_certified_values=preserve_certified_values,
        )

    def _created_nodes_for_direct_evaluation(
        self,
        *,
        tree_expansions: TreeExpansions[NodeT],
    ) -> list[NodeT]:
        """Return the newly created child nodes that still need direct evaluation."""
        return tree_expansions.created_nodes()


@dataclass(slots=True)
class _ExpansionPropagation[NodeT: AlgorithmNode[Any] = AlgorithmNode[Any]]:
    """Propagation unit deriving value/depth seeds from structural expansions."""

    get_value_propagator: Callable[[], ValuePropagator]
    get_depth_index_propagator: Callable[[], DepthIndexPropagator | None]

    def propagate_value_changes(self, tree_expansions: TreeExpansions[NodeT]) -> None:
        """Kick off upward value propagation from structural expansion records."""
        propagation_seed_nodes = self._propagation_seed_nodes(
            tree_expansions=tree_expansions
        )
        if not propagation_seed_nodes:
            return

        # Expansion has already synchronized opening completeness. Completing
        # an opening can remove direct-value fallback without changing tree/PV,
        # so the local backup delta cannot recover that parent-facing change.
        # Schedule every incoming parent of the structurally touched nodes too.
        propagation_seed_nodes.extend(
            dict.fromkeys(
                expansion.parent_node
                for expansion in tree_expansions
                if expansion.parent_node is not None
            )
        )
        self.get_value_propagator().propagate_from_changed_nodes(propagation_seed_nodes)

    def propagate_depth_index(self, tree_expansions: TreeExpansions[NodeT]) -> None:
        """Kick off descendant-depth propagation from structural expansion records."""
        depth_index_propagator = self.get_depth_index_propagator()
        if depth_index_propagator is None:
            return

        propagation_seed_nodes = self._propagation_seed_nodes(
            tree_expansions=tree_expansions
        )
        if not propagation_seed_nodes:
            return

        depth_index_propagator.propagate_from_changed_nodes(propagation_seed_nodes)

    def _propagation_seed_nodes(
        self,
        *,
        tree_expansions: TreeExpansions[NodeT],
    ) -> list[NodeT]:
        """Return the child nodes that seed the post-expansion propagation waves."""
        return tree_expansions.affected_child_nodes()


@dataclass
class AlgorithmNodeTreeManager[NodeT: AlgorithmNode[Any] = AlgorithmNode[Any]]:
    """Provide algorithm-aware tree phases while ``TreeManager`` stays structural.

    ``TreeExploration`` owns the order of one search step. This collaborator
    provides the algorithm-aware phases that follow structural expansion:
    direct evaluation, upward propagation, descendant-depth propagation, and
    exploration-index refresh.
    """

    tree_manager: TreeManager[NodeT]

    evaluation_queries: EvaluationQueries
    node_evaluator: NodeDirectEvaluator | None
    index_manager: NodeExplorationIndexManager
    value_propagator: ValuePropagator = field(default_factory=ValuePropagator)
    depth_index_propagator: DepthIndexPropagator | None = None
    opening_expansion_config: OpeningExpansionConfig = field(
        default_factory=OpeningExpansionConfig
    )
    rollout_action_selector: RolloutActionSelector[NodeT] | None = None
    opening_expansion_executor: OpeningExpansionExecutor[NodeT] | None = None
    rollout_allocator: RolloutAllocator[NodeT] | None = field(
        default=None, kw_only=True
    )
    _direct_evaluation: _DirectNodeEvaluation[NodeT] = field(
        init=False,
        repr=False,
    )
    _propagation: _ExpansionPropagation[NodeT] = field(
        init=False,
        repr=False,
    )

    def __post_init__(self) -> None:
        """Assemble the narrow post-expansion units used by this phase API."""
        self._direct_evaluation = _DirectNodeEvaluation(
            evaluation_queries=self.evaluation_queries,
            get_node_evaluator=lambda: self.node_evaluator,
        )
        self._propagation = _ExpansionPropagation(
            get_value_propagator=lambda: self.value_propagator,
            get_depth_index_propagator=lambda: self.depth_index_propagator,
        )
        if self.opening_expansion_executor is None:
            self.opening_expansion_executor = create_opening_expansion_executor(
                config=self.opening_expansion_config,
                tree_manager=self.tree_manager,
                dynamics=self.dynamics,
                on_branch_opened=self._mark_branch_opened,
                rollout_action_selector=self.rollout_action_selector,
                rollout_allocator=self.rollout_allocator,
            )

    @property
    def dynamics(self) -> SearchDynamics[Any, Any]:
        """Return the search dynamics used by the wrapped tree manager."""
        return self.tree_manager.dynamics

    # Structural expansion phase
    def expand_instructions(
        self,
        tree: trees.Tree[NodeT],
        opening_instructions: OpeningInstructions[NodeT],
        budget: OpeningExpansionBudget | None = None,
    ) -> TreeExpansions[NodeT]:
        """Expand instructions through the configured opening executor."""
        return self._require_opening_expansion_executor().expand(
            tree=tree,
            opening_instructions=opening_instructions,
            budget=budget,
        )

    # Direct evaluation phase
    def evaluate_expansions(self, tree_expansions: TreeExpansions[NodeT]) -> None:
        """Delegate post-expansion direct evaluation to the direct-evaluation unit."""
        self._direct_evaluation.evaluate_expansions(tree_expansions)

    def reevaluate_nodes(
        self,
        *,
        tree: trees.Tree[NodeT],
        nodes: Sequence[NodeT],
    ) -> DirectEvaluationOutcome[Any]:
        """Reevaluate existing nodes, then propagate and refresh derived state."""
        outcome = self._direct_evaluation.evaluate_nodes(
            nodes,
            clear_existing_direct_values=True,
            skip_terminal_nodes=True,
            preserve_certified_values=True,
        )
        if not outcome.changed_nodes:
            return outcome

        self.value_propagator.propagate_after_local_value_changes(outcome.changed_nodes)
        self.refresh_exploration_indices(tree=tree)
        return outcome

    # Upward propagation phases
    def update_backward(self, tree_expansions: TreeExpansions[NodeT]) -> None:
        """Delegate post-expansion value propagation to the propagation unit."""
        self._propagation.propagate_value_changes(tree_expansions)

    def propagate_depth_index(self, tree_expansions: TreeExpansions[NodeT]) -> None:
        """Delegate post-expansion depth propagation to the propagation unit."""
        self._propagation.propagate_depth_index(tree_expansions)

    # Exploration-index refresh phase
    def refresh_exploration_indices(self, tree: trees.Tree[NodeT]) -> None:
        """Refresh exploration indices after the upward propagation phases."""
        update_all_indices(index_manager=self.index_manager, tree=tree)

    @property
    def latest_rollout_report(self) -> Any | None:
        """Return the latest rollout report when the configured executor exposes one."""
        executor = self.opening_expansion_executor
        return getattr(executor, "last_report", None)

    # Presentation helpers
    def print_some_stats(self, tree: trees.Tree[NodeT]) -> None:
        """Print statistics about the given tree.

        Args:
            tree: The tree to print statistics for.

        Returns:
            None

        """
        self.tree_manager.print_some_stats(tree=tree)

    def print_best_line(self, tree: trees.Tree[NodeT]) -> None:
        """Print the best branch line based on the current tree evaluation.

        Args:
            tree: The tree containing branches and their evaluations.

        """
        cast("BestLinePrintable", tree.root_node.tree_evaluation).print_best_line()

    # Private helpers
    def _mark_branch_opened(
        self,
        parent_node: NodeT,
        branch: Any,
    ) -> None:
        """Update branch-frontier state before one structural branch is opened."""
        require_branch_frontier_aware(parent_node.tree_evaluation).on_branch_opened(
            branch
        )

    def _require_opening_expansion_executor(
        self,
    ) -> OpeningExpansionExecutor[NodeT]:
        """Return the configured opening executor or fail with a runtime error."""
        if self.opening_expansion_executor is None:
            msg = "opening expansion executor was not initialized"
            raise RuntimeError(msg)
        return self.opening_expansion_executor
