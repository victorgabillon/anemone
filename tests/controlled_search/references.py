"""Tiny reference scenarios reusing existing game, graph and minimax adapters."""

from typing import Any

from atomheart.games.integer_reduction import (
    IntegerReductionDynamics,
    IntegerReductionState,
)
from atomheart.games.nim import NimDynamics
from valanga import Color

from anemone.tree_manager import OpeningExpansionBudget
from tests.controlled_search.runner import nodes, value
from tests.test_native_conformance import _ExplicitNode, _runtime
from tests.test_native_nim import _nim_runtime


def integer() -> list[dict]:
    """Materialize the four-state real rules as the existing declarative adapter."""
    dynamics = IntegerReductionDynamics()

    def name(n: int) -> str:
        return "root" if n == 4 else str(n)

    fixture: dict[str, Any] = {"profile": "integer-four-complete-v1", "nodes": []}
    for number in range(4, 0, -1):
        state = IntegerReductionState(number)
        row: dict[str, Any] = {"id": name(number), "estimate": 0}
        if number == 1:
            row["terminal"] = 1
        else:
            row["children"] = [
                [a, name(dynamics.step(state, a).next_state.value)]
                for a in dynamics.legal_actions(state).get_all()
            ]
        fixture["nodes"].append(row)
    runtime = _runtime(fixture)
    result = []

    def state_key(n: Any) -> list:
        return [n.tree_depth, 4 if n.state.node_id == "root" else int(n.state.node_id)]

    for _ in range(3):
        runtime.step(
            expansion_budget=OpeningExpansionBudget(require_complete_initial_batch=True)
        )
        result.append(
            [
                {
                    "state": state_key(n),
                    "terminal": n.state.is_game_over(),
                    "complete": n.all_branches_generated or n.state.is_game_over(),
                    "direct": value(n.tree_evaluation.direct_value),
                    "tree": value(n.tree_evaluation.tree_value),
                    "effective": value(n.tree_evaluation.get_value()),
                    "children": [
                        [a, state_key(c)]
                        for a, c in n.iter_child_links()
                        if c is not None
                    ],
                }
                for n in nodes(runtime)
            ]
        )
    assert result[-1][0]["effective"] == {"score": 1.0, "certainty": "forced"}
    return result


def nim() -> list[dict]:
    """Explicit mathematical ordering, fixed White perspective, both starters."""
    result = []
    for turn in [Color.WHITE, Color.BLACK]:
        for stones in [4, 5]:
            runtime = _nim_runtime(stones, turn)
            history = []

            def state_key(n: Any) -> list:
                return [
                    n.tree_depth,
                    n.state.stones,
                    "white" if n.state.turn == Color.WHITE else "black",
                ]

            for _ in range(32):
                if runtime.tree.root_node.tree_evaluation.has_exact_value():
                    break
                frontier = [
                    n
                    for n in nodes(runtime)
                    if not n.all_branches_generated
                    and not n.tree_evaluation.has_exact_value()
                ]
                selected = min(frontier, key=state_key)
                runtime.node_selector = _ExplicitNode(
                    selected, NimDynamics().legal_actions(selected.state).get_all()
                )
                runtime.step(
                    expansion_budget=OpeningExpansionBudget(
                        require_complete_initial_batch=True
                    )
                )
                history.append(
                    {
                        "selected": state_key(selected),
                        "nodes": [
                            {
                                "state": state_key(n),
                                "complete": n.all_branches_generated
                                or n.state.is_game_over(),
                                "direct": value(n.tree_evaluation.direct_value),
                                "tree": value(n.tree_evaluation.tree_value),
                                "effective": value(n.tree_evaluation.get_value()),
                                "children": [
                                    [a, state_key(c)]
                                    for a, c in n.iter_child_links()
                                    if c is not None
                                ],
                            }
                            for n in nodes(runtime)
                        ],
                    }
                )
            root = runtime.tree.root_node
            expected_winner = (
                turn
                if stones % 4
                else (Color.BLACK if turn == Color.WHITE else Color.WHITE)
            )
            assert root.tree_evaluation.has_exact_value()
            assert root.tree_evaluation.get_value().over_event.winner == expected_winner
            result.append(
                {
                    "turn": "white" if turn == Color.WHITE else "black",
                    "stones": stones,
                    "steps": history,
                }
            )
    return result


def summary(result: dict) -> dict:
    """Keep the shared Nim golden small; the runnable comparator checks full graphs."""
    return {
        "integer": result["integer"],
        "nim": [
            {
                "turn": case["turn"],
                "stones": case["stones"],
                "steps": [
                    {
                        "selected": row["selected"],
                        "root": row["nodes"][0]["effective"],
                        "nodes": len(row["nodes"]),
                        "edges": sum(len(n["children"]) for n in row["nodes"]),
                    }
                    for row in case["steps"]
                ],
            }
            for case in result["nim"]
        ],
    }
