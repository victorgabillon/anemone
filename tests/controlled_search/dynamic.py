"""Dynamic diamond through the existing declarative engine adapter."""

from typing import Any

from valanga.evaluations import Certainty, Value

from tests.controlled_search.runner import value
from tests.test_native_conformance import _fixture, _nodes, _open_exact, _runtime


class Evaluator:
    """Explicit mathematical inputs; neutralize only the tutorial depth scale."""

    def __init__(self, base: Any, score: float) -> None:
        """Reuse terminal detection and replace the requested shared prediction."""
        self.over = base.over
        self.score = score

    def evaluate_batch_items(self, items: Any) -> list[Value]:
        """Issue ordered estimates without changing game or terminal facts."""
        return [
            Value(
                score=self.score * 0.99999999**n.tree_depth,
                certainty=Certainty.ESTIMATE,
            )
            for n in items
        ]


def capture(runtime: Any) -> list:
    """Small graph view in the existing R8 vocabulary."""
    return [
        {
            "state": [n.tree_depth, n.state.node_id],
            "direct": value(n.tree_evaluation.direct_value),
            "tree": value(n.tree_evaluation.tree_value),
            "effective": value(n.tree_evaluation.get_value()),
            "generation": n.tree_evaluation.direct_evaluation_version,
            "complete": n.all_branches_generated,
            "parents": [p.state.node_id for p, _ in n.iter_parent_items()],
            "children": [
                [b, c.state.node_id] for b, c in n.iter_child_links() if c is not None
            ],
        }
        for n in sorted(_nodes(runtime).values(), key=lambda n: n.id)
    ]


def diamond() -> list:
    """Shared increases/decreases change A to B while every parent is updated."""
    fixture = _fixture("diamond.json")
    runtime = _runtime(fixture)
    for name in fixture["open_nodes"]:
        _open_exact(runtime, fixture, name, complete=True)
    phases = []
    base = runtime.tree_manager.node_evaluator.master_state_value_evaluator
    for score, expected_action in [(7.0, "A"), (1.0, "B")]:
        before = capture(runtime)
        runtime.set_evaluator(Evaluator(base, score))
        assert capture(runtime) == before
        x = _nodes(runtime)["x"]
        report = runtime.reevaluate_nodes([x, x])
        assert report.reevaluated_count == 1
        recommendation = runtime.tree.root_node.tree_evaluation.best_branch()
        assert recommendation == expected_action
        phases.append(
            {
                "generation": runtime.evaluator_version,
                "graph": capture(runtime),
                "recommendation": recommendation,
            }
        )
    return phases
