"""Search a small decision tree with Anemone's public domain adapters.

Run with Python 3.14 and algorhino-anemone 0.9.0. No GUI or neural runtime.
"""

from random import Random
from typing import TYPE_CHECKING

from valanga import Color

from anemone import SearchArgs, create_search_with_tree_eval_factory
from anemone.debug.toy_scenarios import ToyNodeSpec, ToyScenarioSpec
from anemone.debug.toy_scenarios.adapters import (
    ToyDynamics,
    ToyState,
    ToyStateValueEvaluator,
)
from anemone.node_evaluation.tree.single_agent.factory import NodeMaxEvaluationFactory
from anemone.node_selector.composed.args import ComposedNodeSelectorArgs
from anemone.node_selector.node_selector_types import NodeSelectorType
from anemone.node_selector.opening_instructions import OpeningType
from anemone.node_selector.priority_check.noop_args import NoPriorityCheckArgs
from anemone.node_selector.uniform.uniform import UniformArgs
from anemone.progress_monitor.progress_monitor import (
    StoppingCriterionTypes,
    TreeBranchLimitArgs,
)
from anemone.recommender_rule.recommender_rule import AlmostEqualLogistic

if TYPE_CHECKING:
    from anemone import SearchRuntime
    from anemone.nodes.algorithm_node.algorithm_node import AlgorithmNode

# begin-game
GAME = ToyScenarioSpec(
    name="look-beyond-the-prediction",
    description="A looks promising; B reaches the better terminal reward.",
    root_id="root",
    nodes={
        "root": ToyNodeSpec("root", "single", children={"A": "a", "B": "b"}),
        "a": ToyNodeSpec(
            "a", "single", children={"a1": "a1", "a2": "a2"}, heuristic_value=9.0
        ),
        "b": ToyNodeSpec(
            "b", "single", children={"b1": "b1", "b2": "b2"}, heuristic_value=5.0
        ),
        "a1": ToyNodeSpec("a1", "single", terminal_value=1.0),
        "a2": ToyNodeSpec("a2", "single", terminal_value=0.0),
        "b1": ToyNodeSpec("b1", "single", terminal_value=6.0),
        "b2": ToyNodeSpec("b2", "single", terminal_value=4.0),
    },
)
# end-game


# begin-configuration-function
def configuration(branch_limit: int) -> SearchArgs:
    """Configure the seven-position example with a materialized-edge budget."""
    # begin-configuration
    return SearchArgs(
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
            type="almost_equal_logistic", temperature=1.0
        ),
    )
    # end-configuration


# end-configuration-function


# begin-execution-function
def build_search(
    args: SearchArgs, rng: Random
) -> SearchRuntime[AlgorithmNode[ToyState]]:
    """Wire the shared toy domain to the real single-agent search engine."""
    # begin-execution
    return create_search_with_tree_eval_factory(
        state_type=ToyState,
        dynamics=ToyDynamics(GAME),
        starting_state=ToyState(GAME, "root", turn=Color.WHITE),
        args=args,
        random_generator=rng,
        master_state_evaluator=ToyStateValueEvaluator(GAME),
        state_representation_factory=None,
        node_tree_evaluation_factory=NodeMaxEvaluationFactory(),
    )
    # end-execution


# end-execution-function


def run(branch_limit: int) -> tuple[str, float]:
    """Return the recommended root action and root value for a fresh search."""
    rng = Random(0)
    runtime = build_search(configuration(branch_limit), rng)
    result = runtime.explore(rng)
    recommendation = result.branch_recommendation
    return recommendation.recommended_name, recommendation.evaluation.score


def main() -> None:
    """Compare a shallow search with a fully explored six-edge tree."""
    for budget in (2, 6):
        action, value = run(budget)
        print(f"budget={budget}: action={action}, root value={value:.1f}")


if __name__ == "__main__":
    main()
