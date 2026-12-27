"""Provide the implementation of the Uniform node selector.

The Uniform Node selector is responsible for selecting nodes to expand in a tree-based branch selector algorithm.
It uses an opening instructor to determine the branches to open for each node and generates opening instructions accordingly.

Classes:
- Uniform: The Uniform Node selector class.

"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from anemone.node_selector.node_selector_types import NodeSelectorType
from anemone.node_selector.opening_instructions import (
    OpeningInstructions,
    OpeningInstructor,
    create_instructions_to_open_all_branches,
)
from anemone.nodes.algorithm_node import AlgorithmNode

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from valanga import BranchKey

    from anemone import tree_manager as tree_man
    from anemone import trees


@dataclass
class UniformArgs:
    """Arguments for the Uniform node selector."""

    type: Literal[NodeSelectorType.UNIFORM]


class Uniform[NodeT: AlgorithmNode[Any] = AlgorithmNode[Any]]:
    """The Uniform Node selector."""

    opening_instructor: OpeningInstructor

    def __init__(self, opening_instructor: OpeningInstructor) -> None:
        """Initialize a new instance of the Uniform class.

        Args:
            opening_instructor (OpeningInstructor): Opening instructor used for determining branches to open.

        """
        self.opening_instructor = opening_instructor
        self.current_depth_to_expand = 0

    def prepare_selection_rollback(self) -> Callable[[], None]:
        """Restore the depth cursor if complete initial admission is refused."""
        depth = self.current_depth_to_expand

        def rollback() -> None:
            self.current_depth_to_expand = depth

        return rollback

    def get_current_depth_to_expand(self) -> int:
        """Get the current depth to expand.

        Returns:
        - int: The current depth to expand.

        """
        return self.current_depth_to_expand

    def choose_node_and_branch_to_open(
        self,
        tree: trees.Tree[NodeT],
        latest_tree_expansions: tree_man.TreeExpansions[NodeT],
    ) -> OpeningInstructions[NodeT]:
        """Choose a node to expand and determine the branches to open for that node.

        Args:
            tree (trees.Tree[AlgorithmNode]): The tree and value tree.
            latest_tree_expansions (tree_man.TreeExpansions): The latest tree expansions.

        Returns:
            OpeningInstructions: Opening instructions for the chosen node.

        """
        _ = latest_tree_expansions  # not used here

        opening_instructions_batch: OpeningInstructions[NodeT] = OpeningInstructions()

        # generate the nodes to expand
        current_tree_depth_to_expand = (
            tree.tree_root_tree_depth + self.current_depth_to_expand
        )

        nodes_to_consider = list(
            tree.descendants[current_tree_depth_to_expand].values()
        )

        # filter the game-over ones and the ones with values
        nodes_to_consider_not_over: list[NodeT] = [
            node
            for node in nodes_to_consider
            if not node.tree_evaluation.has_exact_value()
        ]

        # sort them by the configured root objective's search priority
        root_state = tree.root_node.state
        root_objective = tree.root_node.tree_evaluation.required_objective
        nodes_to_consider_sorted_by_value = sorted(
            nodes_to_consider_not_over,
            key=lambda node: root_objective.evaluate_value(
                node.tree_evaluation.get_value(),
                root_state,
            ),
        )  # best last

        for node in nodes_to_consider_sorted_by_value:
            all_branches_to_open: Sequence[BranchKey] = (
                self.opening_instructor.all_branches_to_open(node_to_open=node)
            )
            opening_instructions: OpeningInstructions[NodeT] = (
                create_instructions_to_open_all_branches(
                    branches_to_play=all_branches_to_open, node_to_open=node
                )
            )
            opening_instructions_batch.merge(opening_instructions)

        self.current_depth_to_expand += 1
        return opening_instructions_batch

    def print_info(self) -> None:
        """Print information about the Uniform node selector."""
        print("Uniform")
