"""Test the indices used in the branch selector tree.

The main functions in this module are:
- `make_tree_from_file`: Creates a branch and value tree from a YAML file.
- `check_from_file`: Compares the indices computed from the tree with the expected indices from a YAML file.
- `check_index`: Tests the indices for a specific index computation type and tree file.
- `test_indices`: Runs the index tests for multiple index computation types and tree files.
"""

from collections.abc import Callable
from enum import Enum
from math import inf, isclose
from random import Random
from typing import TYPE_CHECKING, Any

import pytest
import yaml
from valanga import Color

import anemone.node_factory as node_factory
import anemone.search_factory as search_factories
import anemone.trees as trees
from anemone.indices.index_manager.factory import (
    create_exploration_index_manager,
)
from anemone.indices.index_manager.node_exploration_manager import (
    update_all_indices,
)
from anemone.indices.node_indices.index_data import IntervalExplo
from anemone.indices.node_indices.index_types import (
    IndexComputationType,
)
from anemone.node_evaluation.direct.node_direct_evaluator import (
    NodeDirectEvaluator,
)
from anemone.node_evaluation.tree.factory import (
    NodeTreeMinmaxEvaluationFactory,
)
from anemone.node_selector.node_selector import NodeSelector
from anemone.node_selector.opening_instructions import (
    OpeningInstruction,
    OpeningInstructions,
    create_instructions_to_open_all_branches,
)
from anemone.nodes.algorithm_node.algorithm_node import (
    AlgorithmNode,
)
from anemone.progress_monitor.progress_monitor import ProgressMonitor
from anemone.tree_manager.factory import create_algorithm_node_tree_manager
from anemone.tree_manager.tree_expander import (
    TreeExpansion,
    TreeExpansions,
)
from anemone.trees.factory import ValueTreeFactory
from tests.fake_yaml_game import (
    FakeYamlDynamics,
    FakeYamlState,
    MasterStateValueEvaluatorFromYaml,
    build_yaml_maps,
)

if TYPE_CHECKING:
    from pathlib import Path

    from anemone.dynamics.search_dynamics import SearchDynamics
    from anemone.nodes.itree_node import ITreeNode
    from anemone.trees.tree import (
        Tree,
    )
    from anemone.utils.small_tools import MyPath


class StopWhenTreeHasAllYamlNodes(ProgressMonitor[AlgorithmNode[FakeYamlState]]):
    """Provide StopWhenTreeHasAllYamlNodes test behavior."""

    def __init__(self, expected_node_count: int) -> None:
        """Initialize the test fixture."""
        self.expected_node_count = expected_node_count

    def should_we_continue(self, tree: Tree[AlgorithmNode[FakeYamlState]]) -> bool:
        """Return whether fewer than the expected YAML nodes exist."""
        n = sum(len(tree.descendants[d]) for d in tree.descendants)
        return n < self.expected_node_count

    def respectful_opening_instructions(
        self,
        opening_instructions: OpeningInstructions[AlgorithmNode[FakeYamlState]],
        tree: Tree[AlgorithmNode[FakeYamlState]],
    ) -> OpeningInstructions[AlgorithmNode[FakeYamlState]]:
        """Preserve the supplied opening instructions unchanged."""
        return opening_instructions

    def get_string_of_progress(self, tree: Tree[AlgorithmNode[FakeYamlState]]) -> str:
        """Format the current and expected YAML node counts."""
        n = sum(len(tree.descendants[d]) for d in tree.descendants)
        return f"{n}/{self.expected_node_count} nodes"

    def notify_percent_progress(
        self,
        tree: Tree[AlgorithmNode[FakeYamlState]],
        notify_percent_function: Callable[[int], None],
    ) -> None:
        """Leave progress notifications unused in this fixture."""
        return


def _pick_node_to_fully_open_bfs(tree: Tree[AlgorithmNode]) -> AlgorithmNode | None:
    for depth in tree.descendants:
        for node in tree.descendants[depth].values():
            # if node has at least one child missing, open it fully
            branches = node.state.branch_keys.get_all()
            if not branches:
                continue
            for bk in branches:
                if node.branches_children.get(bk) is None:
                    return node
    return None


def _instructions_open_all_children(
    node: AlgorithmNode,
) -> OpeningInstructions[AlgorithmNode]:
    # mimic OpeningInstructor.ALL_CHILDREN
    node.tree_node.all_branches_generated = True
    branches = node.state.branch_keys.get_all()
    return create_instructions_to_open_all_branches(
        branches_to_play=branches, node_to_open=node
    )


class OpenAllInBfsOrder(NodeSelector[AlgorithmNode[FakeYamlState]]):
    """Provide OpenAllInBfsOrder test behavior."""

    def choose_node_and_branch_to_open(
        self, tree: Tree[AlgorithmNode[FakeYamlState]], latest_tree_expansions: Any
    ) -> OpeningInstructions[AlgorithmNode[FakeYamlState]]:
        # BFS by depth
        """Select the first unopened branch in breadth-first order."""
        for depth in tree.descendants:
            for node in tree.descendants[depth].values():
                # all branches for this node (0..n-1)
                for bk in node.state.branch_keys.get_all():
                    # not opened yet?
                    child = node.branches_children.get(bk, None)
                    if child is None:
                        return OpeningInstructions(
                            {node.id: OpeningInstruction(node_to_open=node, branch=bk)}
                        )

        return OpeningInstructions({})


class TestResult(Enum):
    """Enumeration for the test results."""

    __test__ = False
    PASSED = 0
    FAILED = 1
    WARNING = 2


def build_tree_from_yaml_clean(
    file_path: str, index_computation: IndexComputationType
) -> Tree[AlgorithmNode[FakeYamlState]]:
    """Build a search tree from the YAML graph and requested index strategy."""
    with open(file_path) as stream:
        yaml_nodes = yaml.safe_load(stream)["nodes"]
    children_by_id, value_by_id = build_yaml_maps(yaml_nodes)
    expected_nodes = len(value_by_id)

    master_eval = MasterStateValueEvaluatorFromYaml(value_by_id=value_by_id)
    node_direct_eval = NodeDirectEvaluator(master_state_evaluator=master_eval)

    # factories like prod
    tree_node_factory = node_factory.TreeNodeFactory[Any]()

    dyn: SearchDynamics[FakeYamlState, Any] = FakeYamlDynamics()

    search_factory = search_factories.SearchFactory(
        node_selector_args=None,
        opening_type=None,
        random_generator=Random(0),
        dynamics=dyn,
        index_computation=index_computation,
    )

    algo_factory = node_factory.AlgorithmNodeFactory(
        tree_node_factory=tree_node_factory,
        state_representation_factory=None,
        node_tree_evaluation_factory=NodeTreeMinmaxEvaluationFactory(),
        exploration_index_data_create=search_factory.node_index_create,
    )

    tree_factory = ValueTreeFactory(
        node_factory=algo_factory,
        node_direct_evaluator=node_direct_eval,
    )

    tree_manager = create_algorithm_node_tree_manager(
        algorithm_node_factory=algo_factory,
        node_direct_evaluator=node_direct_eval,
        dynamics=dyn,
        index_computation=index_computation,
    )

    root_state = FakeYamlState(
        node_id=0, children_by_id=children_by_id, turn=Color.WHITE
    )
    tree = tree_factory.create(starting_state=root_state)

    # simple exploration loop (no recommender needed)
    expansions = TreeExpansions()
    expansions.add_creation(
        TreeExpansion(
            child_node=tree.root_node,
            parent_node=None,
            state_modifications=None,
            creation_child_node=True,
            branch_key=None,
        )
    )
    while tree.nodes_count < expected_nodes:
        node = _pick_node_to_fully_open_bfs(tree)
        if node is None:
            break

        instr = _instructions_open_all_children(node)

        expansions = tree_manager.expand_instructions(
            tree=tree, opening_instructions=instr
        )
        tree_manager.evaluate_expansions(tree_expansions=expansions)
        tree_manager.update_backward(tree_expansions=expansions)

    return tree


def _build_inline_yaml_tree(
    tmp_path: Path,
    *,
    nodes: list[dict[str, object]],
    index_computation: IndexComputationType,
) -> Tree[AlgorithmNode[FakeYamlState]]:
    tree_path = tmp_path / "inline_tree.yaml"
    tree_path.write_text(yaml.safe_dump({"nodes": nodes}), encoding="utf-8")
    return build_tree_from_yaml_clean(str(tree_path), index_computation)


def check_from_file(file_path: MyPath, tree: Tree[AlgorithmNode]) -> None:
    """Check the values in the given file against the values in the tree.

    Args:
        file_path (str): The path to the file containing the values to check.
        tree (ValueTree): The tree containing the values to compare against.

    Returns:
        None

    """
    with open(file_path) as file:
        tree_yaml = yaml.safe_load(file)
    print("tree", tree_yaml)
    yaml_nodes = tree_yaml["nodes"]

    tree_nodes: trees.RangedDescendants = tree.descendants

    tree_depth: int
    for tree_depth in tree_nodes:
        # TODO: Check that the depth iterator yields ascending depths.
        parent_node: ITreeNode
        for parent_node in tree_nodes[tree_depth].values():
            assert isinstance(parent_node, AlgorithmNode)
            yaml_index = eval(str(yaml_nodes[parent_node.id]["index"]))
            assert parent_node.exploration_index_data is not None
            print(
                f"id {parent_node.id} expected value {yaml_index} "
                f"|| computed value {parent_node.exploration_index_data.index}"
                f" {type(yaml_nodes[parent_node.id]['index'])}"
                f" {type(parent_node.exploration_index_data.index)}"
                f"{(yaml_index == parent_node.exploration_index_data.index)}"
            )
            if yaml_index is None:
                assert parent_node.exploration_index_data.index is None
            else:
                assert parent_node.exploration_index_data.index is not None
                assert isclose(
                    yaml_index, parent_node.exploration_index_data.index, abs_tol=1e-6
                )


def check_index(
    index_computation: IndexComputationType, tree_file: MyPath
) -> TestResult:
    """Compare computed exploration indices with the retained YAML expectations."""
    tree_path = f"tests/data/trees/{tree_file}/{tree_file}.yaml"

    tree = build_tree_from_yaml_clean(tree_path, index_computation)

    index_manager = create_exploration_index_manager(
        index_computation=index_computation
    )
    update_all_indices(tree, index_manager)

    file_index = (
        f"tests/data/trees/{tree_file}/{tree_file}_{index_computation.value}.yaml"
    )
    check_from_file(file_path=file_index, tree=tree)

    return TestResult.PASSED


@pytest.mark.integration
def test_indices() -> None:
    """Test the index computations on multiple tree files.

    This function iterates over a list of index computations and tree files,
    and performs a test for each combination. The results of the tests are
    stored in a dictionary.

    Returns:
        None

    """
    index_computations: list[IndexComputationType] = [
        IndexComputationType.MIN_GLOBAL_CHANGE,
        IndexComputationType.RECUR_ZIPF,
        IndexComputationType.MIN_LOCAL_CHANGE,
    ]

    tree_files = ["tree_1", "tree_2"]

    results: dict[TestResult, int] = {}
    for tree_file in tree_files:
        if tree_file == "tree_2":
            index_computations_ = [
                IndexComputationType.MIN_GLOBAL_CHANGE,
                IndexComputationType.MIN_LOCAL_CHANGE,
            ]
        else:
            index_computations_ = index_computations

        for index_computation in index_computations_:
            print(f"---testing {index_computation} on {tree_file}")
            res: TestResult = check_index(
                index_computation=index_computation, tree_file=tree_file
            )
            if res in results:
                results[res] += 1
            else:
                results[res] = 1
    print(f"finished Test: {results}")
    assert results[TestResult.PASSED] == 5


def test_interval_index_tracks_top_two_transitions_without_unrelated_non_top_two_noise(
    tmp_path: Path,
) -> None:
    """Characterize interval/local-min-change behavior across top-two transitions.

    A future cached-best/cached-second-best refactor could break these cases.

    The tree is a root with three leaf children. For the interval strategy on a
    WHITE parent:
    - the best child is constrained by the second-best child
    - every non-best child is constrained by the best child
    """

    def build_three_leaf_tree(
        *,
        child_scores: tuple[float, float, float],
    ) -> Tree[AlgorithmNode[FakeYamlState]]:
        score_0, score_1, score_2 = child_scores
        return _build_inline_yaml_tree(
            tmp_path,
            nodes=[
                {"id": 0, "parents": None, "value": 0.0},
                {"id": 1, "parents": 0, "value": score_0},
                {"id": 2, "parents": 0, "value": score_1},
                {"id": 3, "parents": 0, "value": score_2},
            ],
            index_computation=IndexComputationType.MIN_LOCAL_CHANGE,
        )

    def assert_interval_child(
        tree: Tree[AlgorithmNode[FakeYamlState]],
        *,
        branch: int,
        expected_index: float,
        expected_min: float,
        expected_max: float,
    ) -> None:
        child = tree.root_node.branches_children[branch]
        assert child is not None
        assert isinstance(child.exploration_index_data, IntervalExplo)

        assert child.exploration_index_data.index is not None
        assert isclose(
            child.exploration_index_data.index,
            expected_index,
            abs_tol=1e-6,
        )

        assert child.exploration_index_data.interval is not None
        assert child.exploration_index_data.interval.min_value is not None
        assert child.exploration_index_data.interval.max_value is not None
        assert isclose(
            child.exploration_index_data.interval.min_value,
            expected_min,
            abs_tol=1e-6,
        )
        assert child.exploration_index_data.interval.max_value == expected_max

    index_manager = create_exploration_index_manager(
        index_computation=IndexComputationType.MIN_LOCAL_CHANGE
    )

    tree = build_three_leaf_tree(child_scores=(0.90, 0.70, 0.10))
    update_all_indices(tree, index_manager)

    root = tree.root_node
    assert root.tree_evaluation.best_branch() == 0
    assert root.tree_evaluation.second_best_branch() == 1
    assert root.tree_evaluation.decision_ordered_branches() == [0, 1, 2]

    assert_interval_child(
        tree,
        branch=0,
        expected_index=0.0,
        expected_min=0.70,
        expected_max=inf,
    )
    assert_interval_child(
        tree,
        branch=1,
        expected_index=0.20,
        expected_min=0.90,
        expected_max=inf,
    )
    assert_interval_child(
        tree,
        branch=2,
        expected_index=0.80,
        expected_min=0.90,
        expected_max=inf,
    )

    tree = build_three_leaf_tree(child_scores=(0.90, 0.70, 0.20))
    update_all_indices(tree, index_manager)

    root = tree.root_node
    assert root.tree_evaluation.best_branch() == 0
    assert root.tree_evaluation.second_best_branch() == 1
    assert root.tree_evaluation.decision_ordered_branches() == [0, 1, 2]

    assert_interval_child(
        tree,
        branch=0,
        expected_index=0.0,
        expected_min=0.70,
        expected_max=inf,
    )
    assert_interval_child(
        tree,
        branch=1,
        expected_index=0.20,
        expected_min=0.90,
        expected_max=inf,
    )
    assert_interval_child(
        tree,
        branch=2,
        expected_index=0.70,
        expected_min=0.90,
        expected_max=inf,
    )

    tree = build_three_leaf_tree(child_scores=(0.90, 0.95, 0.20))
    update_all_indices(tree, index_manager)

    root = tree.root_node
    assert root.tree_evaluation.best_branch() == 1
    assert root.tree_evaluation.second_best_branch() == 0
    assert root.tree_evaluation.decision_ordered_branches() == [1, 0, 2]

    assert_interval_child(
        tree,
        branch=1,
        expected_index=0.0,
        expected_min=0.90,
        expected_max=inf,
    )
    assert_interval_child(
        tree,
        branch=0,
        expected_index=0.05,
        expected_min=0.95,
        expected_max=inf,
    )
    assert_interval_child(
        tree,
        branch=2,
        expected_index=0.75,
        expected_min=0.95,
        expected_max=inf,
    )

    tree = build_three_leaf_tree(child_scores=(0.90, 0.95, 0.93))
    update_all_indices(tree, index_manager)

    root = tree.root_node
    assert root.tree_evaluation.best_branch() == 1
    assert root.tree_evaluation.second_best_branch() == 2
    assert root.tree_evaluation.decision_ordered_branches() == [1, 2, 0]

    assert_interval_child(
        tree,
        branch=1,
        expected_index=0.0,
        expected_min=0.93,
        expected_max=inf,
    )
    assert_interval_child(
        tree,
        branch=2,
        expected_index=0.02,
        expected_min=0.95,
        expected_max=inf,
    )
    assert_interval_child(
        tree,
        branch=0,
        expected_index=0.05,
        expected_min=0.95,
        expected_max=inf,
    )


if __name__ == "__main__":
    test_indices()
