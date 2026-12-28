"""Actual Python adapters for the shared native-search fixtures.

Exact fixtures use explicit scalar patches; the tutorial profile retains the
real depth scaling. No Rust subprocess or independent search implementation here.
"""

import json
from pathlib import Path
from random import Random
from typing import Any

import pytest
from valanga import Color

from anemone import NodeValueUpdate, SearchArgs, create_search_with_tree_eval_factory
from anemone.debug.toy_scenarios import ToyNodeSpec, ToyScenarioSpec
from anemone.debug.toy_scenarios.adapters import (
    ToyDynamics,
    ToyState,
    ToyStateValueEvaluator,
)
from anemone.node_evaluation.tree.single_agent.factory import NodeMaxEvaluationFactory
from anemone.node_selector.composed.args import ComposedNodeSelectorArgs
from anemone.node_selector.node_selector_types import NodeSelectorType
from anemone.node_selector.opening_instructions import (
    OpeningType,
    create_instructions_to_open_all_branches,
)
from anemone.node_selector.priority_check.noop_args import NoPriorityCheckArgs
from anemone.node_selector.uniform.uniform import UniformArgs
from anemone.progress_monitor.progress_monitor import (
    StoppingCriterionTypes,
    TreeBranchLimitArgs,
)
from anemone.recommender_rule.recommender_rule import AlmostEqualLogistic
from anemone.tree_manager import InitialExpansionRejectedError, OpeningExpansionBudget


def _fixture(name: str) -> dict[str, Any]:
    path = Path(__file__).resolve().parents[1] / "specs/fixtures" / name
    return json.loads(path.read_text())


def _runtime(
    fixture: dict[str, Any], branch_limit: int = 100, *, opening_expansion: Any = None
) -> Any:
    scenario = ToyScenarioSpec(
        name="bilingual-r1",
        description=fixture["profile"],
        root_id="root",
        nodes={
            row["id"]: ToyNodeSpec(
                row["id"],
                "single",
                children=dict(row.get("children", [])),
                heuristic_value=row.get("estimate"),
                terminal_value=row.get("terminal"),
            )
            for row in fixture["nodes"]
        },
    )
    args = SearchArgs(
        node_selector=ComposedNodeSelectorArgs(
            type=NodeSelectorType.COMPOSED,
            priority=NoPriorityCheckArgs(type=NodeSelectorType.PRIORITY_NOOP),
            base=UniformArgs(type=NodeSelectorType.UNIFORM),
        ),
        opening_type=OpeningType.ALL_CHILDREN,
        stopping_criterion=TreeBranchLimitArgs(
            type=StoppingCriterionTypes.TREE_BRANCH_LIMIT,
            tree_branch_limit=branch_limit,
        ),
        recommender_rule=AlmostEqualLogistic(
            type="almost_equal_logistic", temperature=1
        ),
    )
    if opening_expansion is not None:
        args.opening_expansion = opening_expansion
    return create_search_with_tree_eval_factory(
        state_type=ToyState,
        dynamics=ToyDynamics(scenario),
        starting_state=ToyState(scenario, "root", turn=Color.WHITE),
        args=args,
        random_generator=Random(0),
        master_state_evaluator=ToyStateValueEvaluator(scenario),
        state_representation_factory=None,
        node_tree_evaluation_factory=NodeMaxEvaluationFactory(),
    )


def _nodes(runtime: Any) -> dict[str, Any]:
    descendants = runtime.tree.descendants
    return {
        node.state.node_id: node
        for depth in descendants.range()
        for node in descendants[depth].values()
    }


class _ExplicitNode:
    """A test-only node-opening policy, deliberately not labelled Uniform."""

    def __init__(self, node: Any, actions: list[str]) -> None:
        self.node = node
        self.actions = actions

    def prepare_selection_rollback(self) -> Any:
        """Return a no-op rollback for this stateless explicit proposal."""
        return lambda: None

    def choose_node_and_branch_to_open(
        self, tree: Any, latest_tree_expansions: Any
    ) -> Any:
        """Propose the named node's actions through the existing selector seam."""
        del tree, latest_tree_expansions
        return create_instructions_to_open_all_branches(self.actions, self.node)


def _open_exact(
    runtime: Any, fixture: dict[str, Any], name: str, *, complete: bool = False
) -> None:
    rows = {row["id"]: row for row in fixture["nodes"]}
    runtime.node_selector = _ExplicitNode(
        _nodes(runtime)[name], [action for action, _ in rows[name]["children"]]
    )
    if complete:
        runtime.step(
            expansion_budget=OpeningExpansionBudget(require_complete_initial_batch=True)
        )
    else:
        runtime.step()
    # Normal Python inference scales nonterminal scores. This explicit external
    # patch profile sets the exact mathematical inputs without changing production.
    runtime.apply_node_value_updates(
        [
            NodeValueUpdate(node_id=str(node.id), direct_value=rows[key]["estimate"])
            for key, node in _nodes(runtime).items()
            if not node.tree_evaluation.has_exact_value()
        ],
        allow_missing=False,
    )


def test_exact_seven_position_fixture() -> None:
    """Compare exact backup semantics using explicit openings and external patches."""
    fixture = _fixture("seven-exact.json")
    runtime = _runtime(fixture)
    for name, expected in zip(fixture["open_nodes"], fixture["expected"], strict=True):
        _open_exact(runtime, fixture, name)
        root = runtime.tree.root_node.tree_evaluation
        assert root.get_value().score == expected["score"]
        assert root.best_branch() == expected["action"]
        assert root.get_value().certainty.name.lower() == expected["certainty"]


@pytest.mark.parametrize("case_index", range(3))
def test_python_uniform_fixture(case_index: int) -> None:
    """Check actual tutorial scaling, layer proposals and reversed budget order."""
    fixture = _fixture("python-uniform.json")
    case = fixture["cases"][case_index]
    runtime = _runtime(fixture, branch_limit=case["budget"])
    edges = []
    while runtime.tree.branch_count < case["budget"]:
        runtime.step()
        edges.extend(
            [
                edge.parent_node.state.node_id,
                edge.branch_key,
                edge.child_node.state.node_id,
            ]
            for edge in runtime.latest_tree_expansions
        )
    root = runtime.tree.root_node.tree_evaluation
    assert root.get_value().score == pytest.approx(case["score"], rel=0, abs=1e-14)
    assert root.best_branch() == case["action"]
    assert root.get_value().certainty.name.lower() == case["certainty"]
    assert edges == case["edges"]


def test_diamond_shared_fixture() -> None:
    """Both parents and their common ancestor follow increases and decreases."""
    fixture = _fixture("diamond.json")
    runtime = _runtime(fixture)
    for name in fixture["open_nodes"]:
        _open_exact(runtime, fixture, name)
    nodes = _nodes(runtime)
    for patch in fixture["patches"]:
        runtime.apply_node_value_updates(
            [NodeValueUpdate(node_id=str(nodes["x"].id), direct_value=patch["score"])],
            allow_missing=False,
        )
        for name in ("root", "a", "b"):
            assert nodes[name].tree_evaluation.get_value().score == patch[name]


def _uniform_snapshot(runtime: Any) -> tuple[Any, ...]:
    """Include graph values, ordered links and selection state in refusal checks."""
    return (
        runtime.tree.nodes_count,
        runtime.tree.branch_count,
        runtime.node_selector.base.current_depth_to_expand,
        runtime.node_selector.latest_selection_report,
        tuple(
            (
                node.id,
                node.state.node_id,
                node.all_branches_generated,
                node.tree_evaluation.get_value(),
                tuple((action, child.id) for action, child in node.iter_child_links()),
                tuple(
                    (parent.id, tuple(sorted(actions)))
                    for parent, actions in node.iter_parent_items()
                ),
            )
            for node in _nodes(runtime).values()
        ),
    )


@pytest.mark.parametrize("field", ["remaining_branch_openings", "remaining_new_nodes"])
def test_uniform_complete_admission_fixture_and_retry(field: str) -> None:
    """Refused depth layers leave no trace; retry matches uninterrupted selection."""
    fixture = _fixture("python-uniform.json")
    live, control = _runtime(fixture), _runtime(fixture)
    for batch in fixture["complete_batches"]:
        before = _uniform_snapshot(live)
        previous_expansions = live.latest_tree_expansions
        with pytest.raises(InitialExpansionRejectedError):
            live.step(
                expansion_budget=OpeningExpansionBudget(
                    require_complete_initial_batch=True,
                    **{field: batch["capacity"] - 1},
                )
            )
        assert _uniform_snapshot(live) == before
        assert live.latest_tree_expansions is previous_expansions
        for runtime in (live, control):
            runtime.step(
                expansion_budget=OpeningExpansionBudget(
                    require_complete_initial_batch=True,
                    **{field: batch["capacity"]},
                )
            )
            edges = [
                [
                    edge.parent_node.state.node_id,
                    edge.branch_key,
                    edge.child_node.state.node_id,
                ]
                for edge in runtime.latest_tree_expansions
            ]
            assert edges == batch["edges"]
            value = runtime.tree.root_node.tree_evaluation.get_value()
            assert value.score == pytest.approx(batch["score"], rel=0, abs=1e-14)
            assert value.certainty.name.lower() == batch["certainty"]
            assert (
                runtime.tree.root_node.tree_evaluation.best_branch() == batch["action"]
            )
        assert _uniform_snapshot(live) == _uniform_snapshot(control)


def test_parallel_edge_propagation_fixture() -> None:
    """Two action links to one child both survive value and certainty propagation."""
    fixture = _fixture("parallel-edges.json")
    runtime = _runtime(fixture)
    _open_exact(runtime, fixture, "root")
    nodes = _nodes(runtime)
    children = list(nodes["root"].iter_child_links())
    assert len(children) == 2
    assert children[0][1] is children[1][1]
    runtime.apply_node_value_updates(
        [NodeValueUpdate(node_id=str(nodes["x"].id), direct_value=1)],
        allow_missing=False,
    )
    assert nodes["root"].tree_evaluation.get_value().score == 1
    assert nodes["root"].tree_evaluation.best_branch() == "a"
    _open_exact(runtime, fixture, "x")
    value = nodes["root"].tree_evaluation.get_value()
    assert value.score == 1 and value.certainty.name == "FORCED"
