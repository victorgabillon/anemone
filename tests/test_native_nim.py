"""Fixed-perspective Nim compatibility, independent of the legacy scalar profile."""

import json
from pathlib import Path
from random import Random
from typing import Any

import pytest
from atomheart.games.nim import NimDynamics, NimState
from valanga import Color, OverEvent, State

from anemone import (
    NodeValueUpdate,
    create_tree_and_value_branch_selector_with_tree_eval_factory,
)
from anemone.node_evaluation.tree.factory import NodeTreeMinmaxEvaluationFactory
from anemone.objectives import AdversarialZeroSumObjective
from anemone.tree_manager import OpeningExpansionBudget
from tests.integration.test_atomheart_nim_uniform_search import (
    _build_search_args,
    _NeutralNimEvaluator,
    _NimOverDetector,
)


class _FixedOverDetector(_NimOverDetector):
    def check_obvious_over_events(
        self, state: State
    ) -> tuple[OverEvent | None, float | None]:
        outcome, _ = super().check_obvious_over_events(state)
        if outcome is None:
            return None, None
        return outcome, 1.0 if outcome.winner == Color.WHITE else -1.0


class _FixedEvaluator(_NeutralNimEvaluator):
    def __init__(self) -> None:
        self.over = _FixedOverDetector()


def _nim_runtime(stones: int, turn: Color, branch_limit: int = 10000) -> Any:
    selector = create_tree_and_value_branch_selector_with_tree_eval_factory(
        state_type=NimState,
        dynamics=NimDynamics(),
        args=_build_search_args(search_depth=stones, tree_branch_limit=branch_limit),
        random_generator=Random(0),
        master_state_evaluator=_FixedEvaluator(),
        state_representation_factory=None,
        node_tree_evaluation_factory=NodeTreeMinmaxEvaluationFactory(
            objective=AdversarialZeroSumObjective()
        ),
        hooks=None,
    )
    return selector.create_tree_exploration(state=NimState(stones, turn))


def test_shared_nim_oracle_both_starters() -> None:
    """Use the shared search fixture and compare optimal sets, not policy tie choices."""
    fixture = json.loads(
        (
            Path(__file__).resolve().parents[1] / "specs/fixtures/nim-minimax-v1.json"
        ).read_text()
    )
    for case in fixture["cases"]:
        stones = int(case["stones"])
        turn = Color.WHITE if case["turn"] == "white" else Color.BLACK
        runtime = _nim_runtime(stones, turn)
        root = runtime.tree.root_node
        for _ in range(stones):
            if root.tree_evaluation.has_exact_value():
                break
            runtime.step()
        value = root.tree_evaluation.get_value()
        assert root.tree_evaluation.has_exact_value()
        assert value.over_event is not None
        winner = Color.WHITE if case["winner"] == "white" else Color.BLACK
        assert value.over_event.winner == winner
        assert value.score == (1.0 if winner == Color.WHITE else -1.0)
        optimal = sorted(
            action
            for action, child in root.iter_child_links()
            if child.tree_evaluation.get_value().over_event is not None
            and child.tree_evaluation.get_value().over_event.winner == winner
        )
        assert optimal == case["optimal_actions"]
        if stones:
            assert root.tree_evaluation.best_branch() in optimal


@pytest.mark.parametrize("turn", [Color.WHITE, Color.BLACK])
def test_winning_child_proves_incomplete_parent(turn: Color) -> None:
    """Ordinary reverse trimming opens take-three and immediately proves its win."""
    runtime = _nim_runtime(3, turn, branch_limit=1)
    runtime.step()
    root = runtime.tree.root_node
    assert not root.all_branches_generated
    value = root.tree_evaluation.get_value()
    assert value.certainty.name == "FORCED"
    assert value.over_event is not None and value.over_event.winner == turn
    assert root.tree_evaluation.best_branch() == 3


@pytest.mark.parametrize("complete", [True, False])
def test_shared_uniform_objective_order_and_stable_ties(complete: bool) -> None:
    """Use actual Uniform with fixed scalar inputs for both root perspectives."""
    fixture = json.loads(
        (
            Path(__file__).resolve().parents[1] / "specs/fixtures/nim-minimax-v1.json"
        ).read_text()
    )["uniform_ordering"]
    for case in fixture["cases"]:
        turn = Color.WHITE if case["turn"] == "white" else Color.BLACK
        runtime = _nim_runtime(int(fixture["stones"]), turn)
        runtime.step(
            expansion_budget=OpeningExpansionBudget(require_complete_initial_batch=True)
        )
        children = {
            node.state.stones: node
            for _, node in runtime.tree.root_node.iter_child_links()
        }
        runtime.apply_node_value_updates(
            [
                NodeValueUpdate(
                    node_id=str(children[int(row["stones"])].id),
                    direct_value=row["score"],
                )
                for row in fixture["estimates"]
            ],
            allow_missing=False,
        )
        undo = runtime.node_selector.prepare_selection_rollback()
        instructions = runtime.node_selector.choose_node_and_branch_to_open(
            tree=runtime.tree, latest_tree_expansions=runtime.latest_tree_expansions
        )
        if not complete:
            instructions = runtime.stopping_criterion.respectful_opening_instructions(
                opening_instructions=instructions, tree=runtime.tree
            )
        expected = [
            [int(stones), action]
            for stones in case["complete_parent_stones"]
            for action in (1, 2, 3)
        ]
        if not complete:
            expected.reverse()
        assert [
            [instruction.node_to_open.state.stones, instruction.branch]
            for instruction in instructions.values()
        ] == expected
        undo()
        runtime.step(
            expansion_budget=OpeningExpansionBudget(require_complete_initial_batch=True)
            if complete
            else None
        )
        # TreeExpansions groups created nodes before transposition connections;
        # its iteration is bookkeeping order, not opening-instruction order.
        actual = [
            [edge.parent_node.state.stones, edge.branch_key]
            for edge in runtime.latest_tree_expansions
        ]
        assert sorted(actual) == sorted(expected)
