"""Runtime/search wrapper built on top of a structural ``TreeNode``."""

from typing import TYPE_CHECKING, Self

from valanga import (
    BranchKey,
    ContentRepresentation,
    State,
    StateTag,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping, MutableMapping

    from valanga.evaluator_types import EvaluatorInput

    from anemone.indices.node_indices import NodeExplorationData
    from anemone.node_evaluation.tree.node_tree_evaluation import (
        NodeTreeEvaluation,
    )
    from anemone.nodes.state_handles import StateHandle
    from anemone.nodes.tree_node import TreeNode


class AlgorithmNode[StateT: State = State]:
    """Algorithm-facing wrapper that still exposes the structural ``ITreeNode`` surface.

    ``AlgorithmNode`` owns search/runtime concerns such as tree evaluation,
    exploration-index payloads, and optional evaluator representations while
    delegating structural navigation to the wrapped ``TreeNode``.
    """

    tree_node: TreeNode[Self, StateT]
    # the reference to the tree node that is wrapped pointing to other AlgorithmNodes
    tree_evaluation: NodeTreeEvaluation[StateT]
    exploration_index_data: (
        NodeExplorationData[Self, StateT] | None
    )  # the object storing the information to help the algorithm decide the next nodes to explore
    _state_representation: (
        ContentRepresentation[StateT, EvaluatorInput] | None
    )  # the state representation for evaluation

    def __setattr__(self, name: str, value: object) -> None:
        """Preserve the structural binding once its public identity is sealed."""
        if name == "tree_node" and getattr(
            getattr(self, "tree_node", None), "public_identity_sealed", False
        ):
            message = "Registered structural node binding is immutable."
            raise AttributeError(message)
        if name == "tree_evaluation" and getattr(
            getattr(self, "tree_evaluation", None), "direct_value_observed", False
        ):
            message = "Observed evaluation binding is immutable."
            raise AttributeError(message)
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        """Refuse deletion of a sealed structural binding."""
        if name == "tree_node" and getattr(
            self.tree_node, "public_identity_sealed", False
        ):
            message = "Registered structural node binding is immutable."
            raise AttributeError(message)
        if name == "tree_evaluation" and getattr(
            self.tree_evaluation, "direct_value_observed", False
        ):
            message = "Observed evaluation binding is immutable."
            raise AttributeError(message)
        object.__delattr__(self, name)

    @property
    def state_representation(
        self,
    ) -> ContentRepresentation[StateT, EvaluatorInput] | None:
        """Returns the state representation."""
        return self._state_representation

    def __init__(
        self,
        tree_node: TreeNode[Self, StateT],
        tree_evaluation: NodeTreeEvaluation[StateT],
        exploration_index_data: NodeExplorationData[Self, StateT] | None,
        state_representation: ContentRepresentation[StateT, EvaluatorInput] | None,
    ) -> None:
        """Initialize an AlgorithmNode object.

        Args:
            tree_node (TreeNode): The tree node that is wrapped.
            tree_evaluation (NodeTreeEvaluation): The object computing tree-search value and branch decisions.
            exploration_index_data (NodeExplorationData | None): The object storing the information to help the algorithm decide the next nodes to explore.
            state_representation (ContentRepresentation | None): The state representation used for evaluation.

        """
        self.tree_node = tree_node
        self.tree_evaluation = tree_evaluation
        self.exploration_index_data = exploration_index_data
        self._state_representation = state_representation

    @property
    def id(self) -> int:
        """Returns the ID of the node.

        Returns:
            int: The ID of the node.

        """
        return self.tree_node.id

    @property
    def tree_depth(self) -> int:
        """Returns the tree depth.

        Returns:
            int: The tree depth.

        """
        return self.tree_node.tree_depth_

    @property
    def tag(self) -> StateTag:
        """Returns the fast representation of the node.

        Returns:
            str: The fast representation of the node.

        """
        return self.tree_node.tag

    @property
    def branches_children(self) -> MutableMapping[BranchKey, Self | None]:
        """Materialize and return the compatibility child-link dictionary.

        Core runtime code should prefer explicit structural helpers such as
        ``iter_child_links`` and ``child_for_branch``.
        """
        return self.tree_node.branches_children

    @branches_children.setter
    def branches_children(self, value: MutableMapping[BranchKey, Self | None]) -> None:
        """Set compatibility child links, preserving lazy empty storage."""
        self.tree_node.branches_children = dict(value)

    def has_child_links(self) -> bool:
        """Return whether any structural child-link slot is stored."""
        return self.tree_node.has_child_links()

    def child_link_count(self) -> int:
        """Return the number of stored child-link slots without allocating."""
        return self.tree_node.child_link_count()

    def iter_child_links(self) -> Iterator[tuple[BranchKey, Self | None]]:
        """Iterate child-link slots without materializing empty storage."""
        return self.tree_node.iter_child_links()

    def iter_child_nodes(self) -> Iterator[Self]:
        """Iterate concrete non-``None`` child nodes without allocating."""
        return self.tree_node.iter_child_nodes()

    def child_for_branch(self, branch: BranchKey) -> Self | None:
        """Return the child linked to ``branch``, if any, without allocating."""
        return self.tree_node.child_for_branch(branch)

    def has_child_link_for_branch(self, branch: BranchKey) -> bool:
        """Return whether ``branch`` has a stored child-link slot."""
        return self.tree_node.has_child_link_for_branch(branch)

    def has_concrete_child_for_branch(self, branch: BranchKey) -> bool:
        """Return whether ``branch`` maps to a concrete child node."""
        return self.tree_node.has_concrete_child_for_branch(branch)

    def has_child_for_branch(self, branch: BranchKey) -> bool:
        """Compatibility alias for concrete-child semantics."""
        return self.tree_node.has_child_for_branch(branch)

    def set_child_for_branch(self, branch: BranchKey, child: Self | None) -> None:
        """Set one child-link slot."""
        self.tree_node.set_child_for_branch(branch, child)

    def remove_child_link(self, branch: BranchKey) -> None:
        """Remove one child-link slot."""
        self.tree_node.remove_child_link(branch)

    def clear_child_links(self) -> None:
        """Remove all child-link slots."""
        self.tree_node.clear_child_links()

    @property
    def parent_nodes(self) -> dict[Self, set[BranchKey]]:
        """Return the incoming parent-edge mapping for this node."""
        return self.tree_node.parent_nodes

    def parent_nodes_view(self) -> Mapping[Self, set[BranchKey]]:
        """Return a read-only mapping view over incoming parent edges."""
        return self.tree_node.parent_nodes_view()

    def iter_parent_items(self) -> Iterator[tuple[Self, set[BranchKey]]]:
        """Iterate parent-edge items without materializing zero/one-parent dicts."""
        return self.tree_node.iter_parent_items()

    def parent_count(self) -> int:
        """Return the number of distinct parent nodes without allocating."""
        return self.tree_node.parent_count()

    def add_parent_link(self, parent_node: Self, branch: BranchKey) -> None:
        """Add one incoming parent edge using the tree-node storage helpers."""
        self.tree_node.add_parent_link(parent_node=parent_node, branch=branch)

    @property
    def state(self) -> StateT:
        """Returns the state associated with this tree node.

        Returns:
            StateWithTag: The state associated with this tree node.

        """
        return self.tree_node.state

    @property
    def state_handle(self) -> StateHandle[StateT]:
        """Return the explicit state handle owned by the wrapped tree node."""
        return self.tree_node.state_handle

    def is_over(self) -> bool:
        """Return whether this node's own state is terminal.

        Returns:
            bool: True if the node is terminal, False otherwise.

        """
        return self.tree_evaluation.is_terminal()

    def add_parent(self, branch_key: BranchKey, new_parent_node: Self) -> None:
        """Add a parent node.

        Args:
            branch_key (BranchKey): The branch key associated with the branch that led to the node from the new_parent_node.
            new_parent_node (ITreeNode): The new parent node to add.

        """
        self.tree_node.add_parent_link(parent_node=new_parent_node, branch=branch_key)

    @property
    def all_branches_generated(self) -> bool:
        """Returns True if all branches have been generated, False otherwise.

        Returns:
            bool: True if all branches have been generated, False otherwise.

        """
        return self.tree_node.all_branches_generated

    @all_branches_generated.setter
    def all_branches_generated(self, value: bool) -> None:
        """Set the flag indicating if all branches have been generated.

        Args:
            value (bool): The value to set.

        """
        self.tree_node.all_branches_generated = value

    @property
    def non_opened_branches(self) -> set[BranchKey]:
        """Materialize and return the compatibility unopened-branch set.

        Core runtime code should prefer explicit structural helpers such as
        ``iter_unopened_branches`` and ``set_unopened_branches``.
        """
        return self.tree_node.non_opened_branches

    @non_opened_branches.setter
    def non_opened_branches(self, value: set[BranchKey]) -> None:
        """Set compatibility unopened branches, preserving lazy empty storage."""
        self.tree_node.non_opened_branches = value

    def has_unopened_branches(self) -> bool:
        """Return whether any unopened branches are stored."""
        return self.tree_node.has_unopened_branches()

    def unopened_branch_count(self) -> int:
        """Return the stored unopened-branch count without allocating."""
        return self.tree_node.unopened_branch_count()

    def iter_unopened_branches(self) -> Iterator[BranchKey]:
        """Iterate unopened branches without materializing empty storage."""
        return self.tree_node.iter_unopened_branches()

    def contains_unopened_branch(self, branch: BranchKey) -> bool:
        """Return whether ``branch`` is currently stored as unopened."""
        return self.tree_node.contains_unopened_branch(branch)

    def set_unopened_branches(self, branches: Iterable[BranchKey]) -> None:
        """Replace unopened branches."""
        self.tree_node.set_unopened_branches(branches)

    def add_unopened_branch(self, branch: BranchKey) -> None:
        """Add one unopened branch."""
        self.tree_node.add_unopened_branch(branch)

    def discard_unopened_branch(self, branch: BranchKey) -> None:
        """Discard one unopened branch."""
        self.tree_node.discard_unopened_branch(branch)

    def clear_unopened_branches(self) -> None:
        """Remove all unopened branches."""
        self.tree_node.clear_unopened_branches()

    def __str__(self) -> str:
        """Return a concise string representation of the node."""
        return f"{self.__class__} id :{self.tree_node.id}"
