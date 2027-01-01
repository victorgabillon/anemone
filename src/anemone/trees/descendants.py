"""Define the Descendants and RangedDescendants classes.

Descendants:
- Represents a collection of descendants of a tree node at different depths.
- Provides methods to add, remove, and access descendants.
- Keeps track of the number of descendants and the number of descendants at each depth.

RangedDescendants:
- Inherits from Descendants and adds the ability to track a range of depths.
- Provides methods to check if a depth is within the current range or acceptable range.
- Allows adding and removing descendants within the range.
- Provides a method to get the range of depths.

Note: The Descendants and RangedDescendants classes are used in the chipiron project for branch selection in a game.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

from contextlib import contextmanager
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Self, cast

from sortedcollections import ValueSortedDict

from anemone.nodes import ITreeNode
from anemone.nodes.algorithm_node.algorithm_node import AlgorithmNode
from anemone.nodes.tree_node import TreeNode

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator, KeysView, Mapping

    from valanga import StateTag

    from anemone.basics import TreeDepth


class Descendants[NodeT: ITreeNode[Any]]:
    """Represents a collection of descendants for a specific depth in a tree.

    Attributes:
        descendants_at_tree_depth (dict[TreeDepth, dict[str, NodeT]]): A dictionary that maps a depth to a dictionary of descendants.
        number_of_descendants (int): The total number of descendants in the collection.
        number_of_descendants_at_tree_depth (dict[TreeDepth, int]): A dictionary that maps a depth to the number of descendants at that depth.
        min_tree_depth (int | None): The minimum depth in the collection, or None if the collection is empty.
        max_tree_depth (int | None): The maximum depth in the collection, or None if the collection is empty.

    """

    _descendants_at_tree_depth: dict[TreeDepth, dict[StateTag, NodeT]]
    _number_of_descendants: int
    _number_of_descendants_at_tree_depth: dict[TreeDepth, int]
    _min_tree_depth: TreeDepth | None
    _max_tree_depth: TreeDepth | None

    def __init__(self) -> None:
        """Initialize a Descendants object.

        This method initializes the Descendants object by setting up the necessary attributes.

        Attributes:
        - descendants_at_tree_depth (dict): A dictionary to store the descendants at each depth.
        - number_of_descendants (int): The total number of descendants.
        - number_of_descendants_at_tree_depth (dict): A dictionary to store the number of descendants at each depth.
        - min_tree_depth (int or None): The minimum depth.
        - max_tree_depth (int or None): The maximum depth.

        """
        self._strict_public_ids = False
        self._strict_lookup_valid = True
        self._public_layers: dict[TreeDepth, Mapping[StateTag, NodeT]] = {}
        self._public_id_nodes: dict[str, NodeT] | None = None
        self._descendants_at_tree_depth = {}
        self._number_of_descendants = 0
        self._number_of_descendants_at_tree_depth = {}
        self._min_tree_depth = None
        self._max_tree_depth = None

    @property
    def descendants_at_tree_depth(self) -> Mapping[TreeDepth, Mapping[StateTag, NodeT]]:
        """Expose legacy storage or the explicitly sealed registry view."""
        if self._strict_public_ids:
            return MappingProxyType(self._public_layers)
        return self._descendants_at_tree_depth

    @descendants_at_tree_depth.setter
    def descendants_at_tree_depth(
        self, value: dict[TreeDepth, dict[StateTag, NodeT]]
    ) -> None:
        """Allow legacy builders; strict membership changes belong to the owner."""
        if self._strict_public_ids:
            message = "Strict registry metadata is owner-controlled."
            raise AttributeError(message)
        self._descendants_at_tree_depth = value

    @property
    def number_of_descendants(self) -> int:
        """Expose legacy storage or the explicitly sealed registry view."""
        return self._number_of_descendants

    @number_of_descendants.setter
    def number_of_descendants(self, value: int) -> None:
        """Allow legacy builders; strict membership changes belong to the owner."""
        if self._strict_public_ids:
            message = "Strict registry metadata is owner-controlled."
            raise AttributeError(message)
        self._number_of_descendants = value

    @property
    def number_of_descendants_at_tree_depth(self) -> Mapping[TreeDepth, int]:
        """Expose legacy storage or the explicitly sealed registry view."""
        if self._strict_public_ids:
            return MappingProxyType(self._number_of_descendants_at_tree_depth)
        return self._number_of_descendants_at_tree_depth

    @number_of_descendants_at_tree_depth.setter
    def number_of_descendants_at_tree_depth(self, value: dict[TreeDepth, int]) -> None:
        """Allow legacy builders; strict membership changes belong to the owner."""
        if self._strict_public_ids:
            message = "Strict registry metadata is owner-controlled."
            raise AttributeError(message)
        self._number_of_descendants_at_tree_depth = value

    @property
    def min_tree_depth(self) -> TreeDepth | None:
        """Expose legacy storage or the explicitly sealed registry view."""
        return self._min_tree_depth

    @min_tree_depth.setter
    def min_tree_depth(self, value: TreeDepth | None) -> None:
        """Allow legacy builders; strict membership changes belong to the owner."""
        if self._strict_public_ids:
            message = "Strict registry metadata is owner-controlled."
            raise AttributeError(message)
        self._min_tree_depth = value

    @property
    def max_tree_depth(self) -> TreeDepth | None:
        """Expose legacy storage or the explicitly sealed registry view."""
        return self._max_tree_depth

    @max_tree_depth.setter
    def max_tree_depth(self, value: TreeDepth | None) -> None:
        """Allow legacy builders; strict membership changes belong to the owner."""
        if self._strict_public_ids:
            message = "Strict registry metadata is owner-controlled."
            raise AttributeError(message)
        self._max_tree_depth = value

    @property
    def strict_public_ids(self) -> bool:
        """Whether explicit strict identity ownership has been enabled."""
        return self._strict_public_ids

    @staticmethod
    def _identity_node(node: object) -> TreeNode[Any, Any]:
        """Accept only known concrete bindings, never dynamic plugin ID getters."""
        # Exact types close overridden getters/bindings in this opt-in capability.
        # pylint: disable=unidiomatic-typecheck
        if type(node) is AlgorithmNode:
            structural = node.tree_node
        elif type(node) is TreeNode:
            structural = node
        else:
            message = "Strict public IDs require owned concrete nodes."
            raise TypeError(message)
        if type(structural) is not TreeNode or type(structural.id_) is not int:
            message = "Strict public IDs require a concrete integer identity."
            raise TypeError(message)
        # pylint: enable=unidiomatic-typecheck
        return structural

    def enable_strict_public_ids(self) -> None:
        """Explicitly detach public aliases and seal a completely validated registry.

        This O(N) owner-only admission copies layer containers, not scientific nodes.
        Custom registries remain in audited mode. Private reflection is outside the
        capability; values, physical state and topology still need their own guards.
        """
        if self._strict_public_ids:
            self._require_strict_lookup_valid()
            return
        if type(self) not in (Descendants, RangedDescendants):
            message = "Strict public IDs require a supported registry owner."
            raise TypeError(message)
        if not self._descendants_at_tree_depth:
            nodes: dict[str, NodeT] = {}
            self._public_id_nodes = nodes
        else:
            nodes = self._rebuild_public_node_lookup()
        layers = {
            depth: dict(layer)
            for depth, layer in self._descendants_at_tree_depth.items()
        }
        if self._number_of_descendants != len(nodes) or set(layers) != set(
            self._number_of_descendants_at_tree_depth
        ):
            message = "Inconsistent strict registry counts."
            raise ValueError(message)
        for depth, layer in layers.items():
            if len(layer) != self._number_of_descendants_at_tree_depth[depth]:
                message = "Inconsistent strict registry layer count."
                raise ValueError(message)
            for node in layer.values():
                self._identity_node(node)
                if node.tree_depth != depth:
                    message = "Inconsistent strict registry depth."
                    raise ValueError(message)
        minimum, maximum = self._min_tree_depth, self._max_tree_depth
        if isinstance(self, RangedDescendants):
            if minimum is None or maximum is None:
                expected_depths: set[int] = set()
                if minimum is not None or maximum is not None:
                    message = "Inconsistent strict registry range."
                    raise ValueError(message)
            else:
                expected_depths = set(range(minimum, maximum + 1))
            if set(layers) != expected_depths:
                message = "Inconsistent strict registry range."
                raise ValueError(message)
        views: dict[TreeDepth, Mapping[StateTag, NodeT]] = {
            depth: MappingProxyType(layer) for depth, layer in layers.items()
        }
        # All potentially user-defined reads and validation precede publication.
        # An interrupted seal may freeze identities, but never publishes fast authority.
        for node in nodes.values():
            self._identity_node(node).seal_public_identity()
        self._descendants_at_tree_depth = layers
        self._number_of_descendants_at_tree_depth = dict(
            self._number_of_descendants_at_tree_depth
        )
        self._public_layers = views
        self._strict_public_ids = True

    def _require_strict_lookup_valid(self) -> None:
        if not self._strict_lookup_valid:
            message = "Strict registry interrupted; discard and restore the owner."
            raise RuntimeError(message)

    def invalidate_public_node_lookup(self) -> None:
        """Refuse fast reads after an incomplete owned structural operation."""
        if self._strict_public_ids:
            self._strict_lookup_valid = False

    def prepare_public_node_registration(self, node: NodeT) -> None:
        """Preflight strict identity before Growth publishes links or membership."""
        if not self._strict_public_ids:
            return
        self._require_strict_lookup_valid()
        structural = self._identity_node(node)
        assert self._public_id_nodes is not None
        if str(node.id) in self._public_id_nodes:
            message = f"Live tree contains duplicate public node id {str(node.id)!r}."
            raise RuntimeError(message)
        structural.seal_public_identity()

    @contextmanager
    def _membership_write(self, depth: TreeDepth) -> Generator[None]:
        if self._strict_public_ids:
            self._require_strict_lookup_valid()
        try:
            yield
            if self._strict_public_ids:
                if depth in self._descendants_at_tree_depth:
                    self._public_layers[depth] = MappingProxyType(
                        self._descendants_at_tree_depth[depth]
                    )
                else:
                    self._public_layers.pop(depth, None)
        except BaseException:
            self.invalidate_public_node_lookup()
            raise

    def _iter_public_nodes(self) -> Iterator[NodeT]:
        """Use the registry's existing traversal without a second node list."""
        return (node for _, _, node in self.iter_on_all_nodes())

    def _rebuild_public_node_lookup(self) -> dict[str, NodeT]:
        """Build atomically after cold start or unsupported public registry changes."""
        self._public_id_nodes = None
        nodes: dict[str, NodeT] = {}
        for node in self._iter_public_nodes():
            key = str(node.id)
            if key in nodes:
                message = f"Live tree contains duplicate public node id {key!r}."
                raise RuntimeError(message)
            nodes[key] = node
        self._public_id_nodes = nodes
        return nodes

    def public_node_lookup(self) -> Mapping[str, NodeT]:
        """Borrow a read-only ID view under exclusive tree ownership.

        Registration/removal maintain the lazy index. Mutable/custom owners audit
        every resident node, including unrequested ones. Explicit strict owners
        instead enforce identity and membership at their write boundaries.
        Iteration over this view is not a scientific traversal.
        """
        nodes = self._public_id_nodes
        if self._strict_public_ids:
            self._require_strict_lookup_valid()
            assert nodes is not None
            return MappingProxyType(nodes)
        if nodes is not None:
            count = 0
            seen: set[str] = set()
            try:
                for node in self._iter_public_nodes():
                    key = str(node.id)
                    if key in seen or nodes.get(key) is not node:
                        nodes = None
                        break
                    seen.add(key)
                    count += 1
                if nodes is not None and count != len(nodes):
                    nodes = None
            except BaseException:
                self._public_id_nodes = None
                raise
        if nodes is None:
            nodes = self._rebuild_public_node_lookup()
        return MappingProxyType(nodes)

    def _register_public_id(self, node: NodeT) -> None:
        """Maintain only an already requested index; defer corruption to its audit."""
        nodes = self._public_id_nodes
        if nodes is not None:
            key = str(node.id)
            if key in nodes:
                self._public_id_nodes = None
            else:
                nodes[key] = node

    def _unregister_public_id(self, node: NodeT) -> None:
        """Remove the actual stored node, never an equal-looking caller argument."""
        nodes = self._public_id_nodes
        if nodes is not None:
            key = str(node.id)
            if nodes.get(key) is node:
                del nodes[key]
            else:
                self._public_id_nodes = None

    def iter_on_all_nodes(
        self,
    ) -> Iterator[tuple[TreeDepth, StateTag, NodeT]]:
        """Iterate over all stored nodes with their depth and tag."""
        return (
            (hm, node_tag, node)
            for hm, nodes_at_hm in self._descendants_at_tree_depth.items()
            for node_tag, node in nodes_at_hm.items()
        )

    def keys(self) -> KeysView[TreeDepth]:
        """Return a view of the keys in the descendants_at_tree_depth dictionary.

        Returns:
            KeysView[TreeDepth]: A view of the keys in the descendants_at_tree_depth dictionary.

        """
        return self._descendants_at_tree_depth.keys()

    def __setitem__(self, tree_depth: TreeDepth, value: dict[StateTag, NodeT]) -> None:
        """Set the descendants at a specific depth.

        Args:
            tree_depth (TreeDepth): The depth at which to set the descendants.
            value (dict[str, NodeT]): The descendants to set.

        Returns:
            None

        """
        if self._strict_public_ids:
            message = "Strict registry layers cannot be replaced publicly."
            raise TypeError(message)
        self._public_id_nodes = None
        self._descendants_at_tree_depth[tree_depth] = value

    def __getitem__(self, tree_depth: TreeDepth) -> Mapping[StateTag, NodeT]:
        """Retrieve the descendants at a specific depth.

        Args:
            tree_depth (TreeDepth): The depth to retrieve the descendants for.

        Returns:
            dict[str, NodeT]: A dictionary of descendants at the specified depth.

        """
        if self._strict_public_ids:
            return self._public_layers[tree_depth]
        return self._descendants_at_tree_depth[tree_depth]

    def __iter__(self) -> Iterator[TreeDepth]:
        """Return an iterator over the descendants at each depth.

        Returns:
            An iterator over the descendants at each depth.

        """
        return iter(self._descendants_at_tree_depth)

    def get_count(self) -> int:
        """Return the number of descendants for the current node.

        Returns:
            int: The number of descendants.

        """
        return self._number_of_descendants

    def contains_node(self, node: NodeT) -> bool:
        """Check if the descendants contain a specific node.

        Args:
            node (NodeT): The node to check for.

        Returns:
            bool: True if the descendants contain the node, False otherwise.

        """
        return (
            node.tree_depth in self._descendants_at_tree_depth
            and node.tag in self[node.tree_depth]
        )

    def has_tree_depth(self, tree_depth: TreeDepth) -> bool:
        """Return whether this registry currently stores nodes at ``tree_depth``."""
        return tree_depth in self._descendants_at_tree_depth

    def contains_tag_at_depth(
        self,
        *,
        tree_depth: TreeDepth,
        state_tag: StateTag,
    ) -> bool:
        """Return whether a node with ``state_tag`` is stored at ``tree_depth``."""
        return self.has_tree_depth(tree_depth) and state_tag in self[tree_depth]

    def node_at(self, *, tree_depth: TreeDepth, state_tag: StateTag) -> NodeT:
        """Return the node stored at one depth/tag pair."""
        return self[tree_depth][state_tag]

    def register_descendant(self, node: NodeT) -> None:
        """Register one node in the descendants bookkeeping."""
        self.add_descendant(node)

    def unregister_descendant(self, node: NodeT) -> None:
        """Remove one node from the descendants bookkeeping."""
        self.remove_descendant(node)

    def remove_descendant(self, node: NodeT) -> None:
        """Remove a descendant node from the tree.

        Args:
            node (NodeT): The node to be removed.

        Returns:
            None

        """
        if self._strict_public_ids:
            self._require_strict_lookup_valid()
            if self._descendants_at_tree_depth[node.tree_depth][node.tag] is not node:
                message = "Strict removal requires the registered object."
                raise ValueError(message)
        with self._membership_write(node.tree_depth):
            tree_depth = node.tree_depth
            fen = node.tag

            self._number_of_descendants -= 1
            removed = self._descendants_at_tree_depth[tree_depth].pop(fen)
            self._unregister_public_id(removed)
            self._number_of_descendants_at_tree_depth[tree_depth] -= 1
            if self._number_of_descendants_at_tree_depth[tree_depth] == 0:
                self._number_of_descendants_at_tree_depth.pop(tree_depth)
                self._descendants_at_tree_depth.pop(tree_depth)

    def empty(self) -> bool:
        """Check if the descendants are empty.

        Returns:
            bool: True if the number of descendants is 0, False otherwise.

        """
        return self._number_of_descendants == 0

    def add_descendant(self, node: NodeT) -> None:
        """Add a descendant node to the tree.

        Args:
            node (NodeT): The descendant node to be added.

        Returns:
            None

        """
        self.prepare_public_node_registration(node)
        with self._membership_write(node.tree_depth):
            tree_depth: TreeDepth = node.tree_depth
            node_tag: StateTag = node.tag

            if tree_depth in self._descendants_at_tree_depth:
                assert node_tag not in self._descendants_at_tree_depth[tree_depth]
                self._descendants_at_tree_depth[tree_depth][node_tag] = node
                self._number_of_descendants_at_tree_depth[tree_depth] += 1
            else:
                self._descendants_at_tree_depth[tree_depth] = {node_tag: node}
                self._number_of_descendants_at_tree_depth[tree_depth] = 1
            self._number_of_descendants += 1
            self._register_public_id(node)

    def __len__(self) -> int:
        """Return the number of descendants at the current depth.

        :return: The number of descendants at the current depth.
        :rtype: int
        """
        return len(self._descendants_at_tree_depth)

    def print_info(self) -> None:
        """Print information about the descendants.

        This method prints the number of descendants and their corresponding depths.
        It also prints the ID and fast representation of each descendant.

        Returns:
            None

        """
        print("---here are the ", self.get_count(), " descendants.")
        for tree_depth in self:
            print(
                "tree_depth: ",
                tree_depth,
                "| (",
                self._number_of_descendants_at_tree_depth[tree_depth],
                "descendants)",
            )  # ,                  end='| ')
            for descendant in self[tree_depth].values():
                print(descendant.id, descendant.tag, end=" ")
            print("")

    def print_stats(self) -> None:
        """Print the statistics of the descendants.

        This method prints the number of descendants at each depth.

        Returns:
            None

        """
        print("---here are the ", self.get_count(), " descendants")
        for tree_depth in self:
            print(
                "tree_depth: ",
                tree_depth,
                "| (",
                self._number_of_descendants_at_tree_depth[tree_depth],
                "descendants)",
            )

    def test(self) -> None:
        """Perform a series of assertions to validate the descendants data structure.

        It checks if the number of descendants at each depth matches the number of descendants stored.
        It also checks if the sum of the lengths of all descendants at each depth matches the total number of descendants.
        """
        assert set(self._descendants_at_tree_depth.keys()) == set(
            self._number_of_descendants_at_tree_depth
        )
        sum_ = 0
        for tree_depth in self:
            sum_ += len(self[tree_depth])
        assert self._number_of_descendants == sum_

        for tree_depth in self:
            assert self._number_of_descendants_at_tree_depth[tree_depth] == len(
                self[tree_depth]
            )


class RangedDescendants[NodeT: ITreeNode[Any]](Descendants[NodeT]):
    """Represent a collection of descendants with a range of depths.

    Attributes:
        min_tree_depth (int | None): The minimum depth in the range.
        max_tree_depth (int | None): The maximum depth in the range.

    """

    _min_tree_depth: int | None
    _max_tree_depth: int | None

    def __init__(self) -> None:
        """Initialize a Descendants object."""
        super().__init__()
        self._min_tree_depth = None
        self._max_tree_depth = None

    def _iter_public_nodes(self) -> Iterator[NodeT]:
        """Preserve the runtime's depth-range validation and insertion order."""
        # The former list construction rejected missing depths before reading IDs.
        for depth in self.range():
            _ = self[depth]
        for depth in self.range():
            yield from self[depth].values()

    def __str__(self) -> str:
        """Return a string representation of the Descendants object.

        The string includes information about each depth and its descendants.

        Returns:
            str: A string representation of the Descendants object.

        """
        string: str = ""
        for tree_depth in self:
            string += f"tree_depth: {tree_depth} | ({self._number_of_descendants_at_tree_depth[tree_depth]} descendants)\n"
            for descendant in self[tree_depth].values():
                string += f"{descendant.id} "
            string += "\n"
        return string

    def is_new_generation(self, tree_depth: TreeDepth) -> bool:
        """Check if the given depth is a new generation.

        Args:
            tree_depth (TreeDepth): The depth to check.

        Returns:
            bool: True if the depth is a new generation, False otherwise.

        """
        if self._min_tree_depth is not None:
            assert self._max_tree_depth is not None
            return tree_depth == self._max_tree_depth + 1
        return True

    def is_in_the_current_range(self, tree_depth: int) -> bool:
        """Check if the given tree_depth is within the current range.

        Args:
            tree_depth (int): The tree_depth to check.

        Returns:
            bool: True if the tree_depth is within the range, False otherwise.

        """
        if self._min_tree_depth is not None and self._max_tree_depth is not None:
            return self._max_tree_depth >= tree_depth >= self._min_tree_depth
        return False

    def is_in_the_acceptable_range(self, tree_depth: int) -> bool:
        """Check if the given tree_depth is within the acceptable range.

        Args:
            tree_depth (int): The tree_depth to check.

        Returns:
            bool: True if the tree_depth is within the acceptable range, False otherwise.

        """
        if self._min_tree_depth is not None and self._max_tree_depth is not None:
            return self._max_tree_depth + 1 >= tree_depth >= self._min_tree_depth
        return True

    def add_descendant(self, node: NodeT) -> None:
        """Add a descendant node to the tree.

        Args:
            node (NodeT): The descendant node to be added.

        Returns:
            None

        """
        self.prepare_public_node_registration(node)
        with self._membership_write(node.tree_depth):
            tree_depth: int = node.tree_depth
            node_tag: StateTag = node.tag

            assert self.is_in_the_acceptable_range(tree_depth)
            if self.is_in_the_current_range(tree_depth):
                if tree_depth in self._descendants_at_tree_depth:
                    assert node_tag not in self._descendants_at_tree_depth[tree_depth]
                self._descendants_at_tree_depth[tree_depth][node_tag] = node
                self._number_of_descendants_at_tree_depth[tree_depth] += 1
            else:  # tree_depth == len(self._descendants_at_tree_depth)
                assert self.is_new_generation(tree_depth)
                self._descendants_at_tree_depth[tree_depth] = {node_tag: node}
                self._number_of_descendants_at_tree_depth[tree_depth] = 1
                if self._max_tree_depth is not None:
                    self._max_tree_depth += 1
                else:
                    self._min_tree_depth = tree_depth
                    self._max_tree_depth = tree_depth
            self._number_of_descendants += 1
            self._register_public_id(node)

    def remove_descendant(self, node: NodeT) -> None:
        """Remove a descendant node from the tree.

        Args:
            node (NodeT): The node to be removed.

        Returns:
            None

        """
        if self._strict_public_ids:
            self._require_strict_lookup_valid()
            if self._descendants_at_tree_depth[node.tree_depth][node.tag] is not node:
                message = "Strict removal requires the registered object."
                raise ValueError(message)
        with self._membership_write(node.tree_depth):
            tree_depth: int = node.tree_depth
            fen = node.tag

            self._number_of_descendants -= 1
            removed = self._descendants_at_tree_depth[tree_depth].pop(fen)
            self._unregister_public_id(removed)
            self._number_of_descendants_at_tree_depth[tree_depth] -= 1
            if self._number_of_descendants_at_tree_depth[tree_depth] == 0:
                self._number_of_descendants_at_tree_depth.pop(tree_depth)
                self._descendants_at_tree_depth.pop(tree_depth)
                if tree_depth == self._max_tree_depth:
                    assert self._max_tree_depth is not None
                    self._max_tree_depth -= 1
                if tree_depth == self._min_tree_depth:
                    assert self._min_tree_depth is not None
                    self._min_tree_depth += 1
                assert self._max_tree_depth is not None
                assert self._min_tree_depth is not None
                if self._max_tree_depth < self._min_tree_depth:
                    self._max_tree_depth = None
                    self._min_tree_depth = None
                    assert self._number_of_descendants == 0

    def range(self) -> range:
        """Return a range object representing the depth range.

        The range starts from the minimum depth and ends at the maximum depth.

        Returns:
            range: A range object representing the depth range.

        """
        assert self._max_tree_depth is not None
        assert self._min_tree_depth is not None
        return range(self._min_tree_depth, self._max_tree_depth + 1)

    def merge(self, descendant_1: Self, descendant_2: Self) -> None:
        """Merge the descendants of two nodes into the current node.

        Args:
            descendant_1 (Self): The first descendant node.
            descendant_2 (Self): The second descendant node.

        Returns:
            None

        """
        if self._strict_public_ids:
            message = "Strict registry bulk replacement requires a fresh owner."
            raise TypeError(message)
        tree_depths_range = set(descendant_1.keys()) | set(descendant_2.keys())
        assert len(tree_depths_range) > 0
        self._min_tree_depth = min(tree_depths_range)
        self._max_tree_depth = max(tree_depths_range)
        self._public_id_nodes = None
        for tree_depth in tree_depths_range:
            if descendant_1.is_in_the_current_range(tree_depth):
                if descendant_2.is_in_the_current_range(tree_depth):
                    self._descendants_at_tree_depth[tree_depth] = {
                        **descendant_1[tree_depth],
                        **descendant_2[tree_depth],
                    }
                    self._number_of_descendants_at_tree_depth[tree_depth] = len(
                        self[tree_depth]
                    )
                    assert self._number_of_descendants_at_tree_depth[tree_depth] == len(
                        {**descendant_1[tree_depth], **descendant_2[tree_depth]}
                    )
                else:
                    self._descendants_at_tree_depth[tree_depth] = (
                        dict(descendant_1[tree_depth])
                        if descendant_1.strict_public_ids
                        else cast("dict[StateTag, NodeT]", descendant_1[tree_depth])
                    )
                    self._number_of_descendants_at_tree_depth[tree_depth] = (
                        descendant_1.number_of_descendants_at_tree_depth[tree_depth]
                    )
            else:
                self._descendants_at_tree_depth[tree_depth] = (
                    dict(descendant_2[tree_depth])
                    if descendant_2.strict_public_ids
                    else cast("dict[StateTag, NodeT]", descendant_2[tree_depth])
                )
                self._number_of_descendants_at_tree_depth[tree_depth] = (
                    descendant_2.number_of_descendants_at_tree_depth[tree_depth]
                )
            self._number_of_descendants += self._number_of_descendants_at_tree_depth[
                tree_depth
            ]

    def test(self) -> None:
        """Perform a test on the descendants object.

        This method checks the validity of the descendants object by asserting various conditions.
        If the `min_tree_depth` attribute is None, it asserts that `max_tree_depth` is also None and
        `number_of_descendants` is 0.
        Otherwise, it asserts that `max_tree_depth` and `min_tree_depth` are not None, and checks if all depths
        between `min_tree_depth` and `max_tree_depth` are present in `descendants_at_tree_depth` dictionary.
        Finally, it iterates over all depths in the descendants object and asserts that each depth
        is within the current range.

        Returns:
            None

        """
        super().test()
        if self._min_tree_depth is None:
            assert self._max_tree_depth is None
            assert self._number_of_descendants == 0
        else:
            assert self._max_tree_depth is not None
            assert self._min_tree_depth is not None
            for i in range(self._min_tree_depth, self._max_tree_depth + 1):
                assert i in self._descendants_at_tree_depth
        for tree_depth in self:
            assert self.is_in_the_current_range(tree_depth)

    def print_info(self) -> None:
        """Print information about the descendants.

        This method calls the `print_info` method of the parent class and then prints the count of descendants,
        the minimum depth, and the maximum depth.

        Returns:
            None

        """
        super().print_info()
        print(
            "---here are the ",
            self.get_count(),
            " descendants. min:",
            self._min_tree_depth,
            ". max:",
            self._max_tree_depth,
        )


class SortedDescendants[NodeT: ITreeNode[Any]](Descendants[NodeT]):
    # TODO: is there a difference between sorted descendant nd sorted value descendant? below?
    """Represent a class that stores sorted descendants of a tree node at different depths.

    Inherits from the Descendants class.
    """

    sorted_descendants_at_tree_depth: dict[int, dict[NodeT, float]]

    def __init__(self) -> None:
        """Initialize sorted descendants storage."""
        super().__init__()
        self.sorted_descendants_at_tree_depth = {}

    def update_value(self, node: NodeT, value: float) -> None:
        """Update the value of a descendant node.

        Args:
            node (NodeT): The descendant node.
            value (float): The new value for the descendant node.

        """
        self.sorted_descendants_at_tree_depth[node.tree_depth][node] = value

    def add_descendant_with_val(self, node: NodeT, value: float) -> None:
        """Add a descendant node with its corresponding value.

        Args:
            node (NodeT): The descendant node to add.
            value (float): The value of the descendant node.

        """
        super().add_descendant(node)
        tree_depth = node.tree_depth

        if tree_depth in self.sorted_descendants_at_tree_depth:
            assert node not in self.sorted_descendants_at_tree_depth[tree_depth]
            self.sorted_descendants_at_tree_depth[tree_depth][node] = value
        else:  # tree_depth == len(self._descendants_at_tree_depth)
            self.sorted_descendants_at_tree_depth[tree_depth] = {node: value}

        assert self.contains_node(node)

    def test(self) -> None:
        """Performs a test to ensure the integrity of the data structure."""
        super().test()
        assert len(self.sorted_descendants_at_tree_depth) == len(
            self._descendants_at_tree_depth
        )
        assert (
            self.sorted_descendants_at_tree_depth.keys()
            == self._descendants_at_tree_depth.keys()
        )
        for (
            tree_depth,
            sorted_descendants,
        ) in self.sorted_descendants_at_tree_depth.items():
            assert len(sorted_descendants) == len(
                self._descendants_at_tree_depth[tree_depth]
            )

    def print_info(self) -> None:
        """Print information about the sorted descendants."""
        super().print_info()
        print("sorted")
        for tree_depth in self:
            print(
                "tree_depth: ",
                tree_depth,
                "| (",
                self._number_of_descendants_at_tree_depth[tree_depth],
                "descendants)",
            )  # ,                  end='| ')
            for descendant, value in self.sorted_descendants_at_tree_depth[
                tree_depth
            ].items():
                print(descendant.id, descendant.tag, "(" + str(value) + ")", end=" ")
            print("")

    def remove_descendant(self, node: NodeT) -> None:
        """Remove a descendant node from the data structure.

        Args:
            node (NodeT): The descendant node to remove.

        """
        super().remove_descendant(node)
        tree_depth = node.tree_depth
        self.sorted_descendants_at_tree_depth[tree_depth].pop(node)
        if tree_depth not in self._number_of_descendants_at_tree_depth:
            self.sorted_descendants_at_tree_depth.pop(tree_depth)
        assert not self.contains_node(node)

    def contains_node(self, node: NodeT) -> bool:
        """Check if a descendant node is present in the data structure.

        Args:
            node (NodeT): The descendant node to check.

        Returns:
            bool: True if the descendant node is present, False otherwise.

        """
        reply_base = super().contains_node(node)
        rep = (
            node.tree_depth in self._descendants_at_tree_depth
            and node in self.sorted_descendants_at_tree_depth[node.tree_depth]
        )
        assert reply_base == rep
        return rep


class SortedValueDescendants[NodeT: ITreeNode[Any]](Descendants[NodeT]):
    """Represent a class for managing sorted descendants with associated values.

    Inherits from the `Descendants` class.
    """

    sorted_descendants_at_tree_depth: dict[TreeDepth, ValueSortedDict]

    def __init__(self) -> None:
        """Initialize a Sorted Value Descendants object."""
        super().__init__()
        self.sorted_descendants_at_tree_depth = {}

    def update_value(self, node: NodeT, value: float) -> None:
        """Update the value associated with a given node.

        Args:
            node (NodeT): The node to update the value for.
            value (float): The new value to associate with the node.

        Returns:
            None

        """
        self.sorted_descendants_at_tree_depth[node.tree_depth][node] = value

    def add_descendant_val(self, node: NodeT, value: float) -> None:
        """Add a descendant node with an associated value.

        Args:
            node (NodeT): The descendant node to add.
            value (float): The value associated with the descendant node.

        Returns:
            None

        """
        super().add_descendant(node)
        tree_depth = node.tree_depth

        if tree_depth in self.sorted_descendants_at_tree_depth:
            assert node not in self.sorted_descendants_at_tree_depth[tree_depth]
            self.sorted_descendants_at_tree_depth[tree_depth][node] = value
        else:
            self.sorted_descendants_at_tree_depth[tree_depth] = ValueSortedDict(
                {node: value}
            )

    def test(self) -> None:
        """Performs a test to ensure the integrity of the sorted descendants.

        Returns:
            None

        """
        super().test()
        assert len(self.sorted_descendants_at_tree_depth) == len(
            self._descendants_at_tree_depth
        )
        assert (
            self.sorted_descendants_at_tree_depth.keys()
            == self._descendants_at_tree_depth.keys()
        )
        for (
            tree_depth,
            sorted_descendants,
        ) in self.sorted_descendants_at_tree_depth.items():
            assert len(sorted_descendants) == len(
                self._descendants_at_tree_depth[tree_depth]
            )

    def print_info(self) -> None:
        """Print information about the sorted descendants.

        Returns:
            None

        """
        super().print_info()
        print("sorted")
        for tree_depth in self:
            print(
                "tree_depth: ",
                tree_depth,
                "| (",
                self._number_of_descendants_at_tree_depth[tree_depth],
                "descendants)",
            )
            for descendant, value in self.sorted_descendants_at_tree_depth[
                tree_depth
            ].items():
                print(str(descendant.id) + "(" + str(value) + ")", end=" ")
            print("")

    def remove_descendant(self, node: NodeT) -> None:
        """Remove a descendant node.

        Args:
            node (NodeT): The descendant node to remove.

        Returns:
            None

        """
        super().remove_descendant(node)
        tree_depth = node.tree_depth

        self.sorted_descendants_at_tree_depth[tree_depth].pop(node)
        if tree_depth not in self._number_of_descendants_at_tree_depth:
            self.sorted_descendants_at_tree_depth.pop(tree_depth)
