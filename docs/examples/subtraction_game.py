"""Build a two-player take-away game with public Anemone and Valanga APIs.

Standalone: Python 3.14+, algorhino-anemone 0.9.0 (Valanga 0.3.0).
Players take one or two stones; the player taking the last stone wins.
"""

from dataclasses import dataclass
from random import Random
from typing import TYPE_CHECKING

from valanga import BranchKey, Color, Outcome, OverEvent, State, Transition
from valanga.evaluations import Certainty, Value

from anemone import SearchArgs, create_search
from anemone.node_evaluation.direct.protocols import MasterStateValueEvaluator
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
    from collections.abc import Sequence

    from valanga.evaluations import EvalItem

    from anemone import SearchRuntime
    from anemone.nodes.algorithm_node import AlgorithmNode


# begin-state
@dataclass(frozen=True)
class Position:
    """Immutable game state, including the player whose turn comes next."""

    stones: int
    turn: Color = Color.WHITE

    @property
    def tag(self) -> tuple[int, Color]:
        """Share information only between identical piles and players."""
        return self.stones, self.turn

    def is_game_over(self) -> bool:
        """End play when the pile is empty."""
        return self.stones == 0

    def pprint(self) -> str:
        """Describe a position for search logging."""
        return f"{self.stones} stones; {self.turn.name} to play"


# end-state
# begin-actions
class Actions:
    """A resettable Valanga branch-key generator in a fixed action order."""

    sort_branch_keys = False

    def __init__(self, keys: tuple[int, ...]) -> None:
        """Store the small, eagerly generated set of legal actions."""
        self.keys = keys
        self.index = 0

    @property
    def all_generated_keys(self) -> tuple[int, ...]:
        """Expose the complete action set."""
        return self.keys

    def __iter__(self) -> Actions:
        """Restart iteration, as required by this generator's consumer."""
        self.index = 0
        return self

    def __next__(self) -> int:
        """Yield the next action, or finish the iteration."""
        if self.index == len(self.keys):
            raise StopIteration
        key = self.keys[self.index]
        self.index += 1
        return key

    def more_than_one(self) -> bool:
        """Report whether the player has a choice."""
        return len(self.keys) > 1

    def get_all(self) -> tuple[int, ...]:
        """Return all legal actions without consuming the iterator."""
        return self.keys

    def copy_with_reset(self) -> Actions:
        """Return an independent iterator over the same legal actions."""
        return Actions(self.keys)


# end-actions
# begin-outcome
def terminal_result(state: Position) -> tuple[OverEvent[Color] | None, float | None]:
    """Return terminal metadata and a score from White's fixed perspective."""
    if not state.is_game_over():
        return None, None
    # The next player has no stones to take: the previous player won.
    winner = Color.BLACK if state.turn == Color.WHITE else Color.WHITE
    return OverEvent(outcome=Outcome.WIN, winner=winner), (
        1.0 if winner == Color.WHITE else -1.0
    )


# end-outcome
# begin-dynamics
class Rules:
    """Implement Valanga's ordinary, depth-independent Dynamics contract."""

    def legal_actions(self, state: Position) -> Actions:
        """Allow taking one or two stones, without taking more than remain."""
        return Actions(tuple(range(1, min(2, state.stones) + 1)))

    def step(self, state: Position, action: BranchKey) -> Transition[Position]:
        """Validate a move and create a new state without changing the parent."""
        if action not in self.legal_actions(state).get_all():
            message = "Take one or two available stones"
            raise ValueError(message)
        next_turn = Color.BLACK if state.turn == Color.WHITE else Color.WHITE
        next_state = Position(state.stones - int(action), next_turn)
        event, _ = terminal_result(next_state)
        return Transition(
            next_state=next_state,
            is_over=next_state.is_game_over(),
            over_event=event,
        )

    def action_name(self, state: Position, action: BranchKey) -> str:
        """Use a decimal action name in recommendations."""
        return str(action)

    def action_from_name(self, state: Position, name: str) -> int:
        """Parse and validate a human-readable action."""
        action = int(name)
        if action not in self.legal_actions(state).get_all():
            message = "No such legal action"
            raise ValueError(message)
        return action


# end-dynamics
# begin-evaluation
class TerminalDetector:
    """Recognize real outcomes separately from heuristic predictions."""

    def check_obvious_over_events(
        self, state: State
    ) -> tuple[OverEvent[Color] | None, float | None]:
        """Supply the explicit terminal score used by the search engine."""
        if not isinstance(state, Position):
            message = "Expected a subtraction Position"
            raise TypeError(message)
        return terminal_result(state)


class Evaluator(MasterStateValueEvaluator):
    """Predict zero for every nonterminal position; let search discover wins."""

    over = TerminalDetector()

    def evaluate(self, state: State) -> Value:
        """Return an estimate, never a terminal certificate."""
        return Value(score=0.0, certainty=Certainty.ESTIMATE, over_event=None)

    def evaluate_batch_items[ItemStateT: State](
        self, items: Sequence[EvalItem[ItemStateT]]
    ) -> list[Value]:
        """Apply the same evaluator to each state in a search batch."""
        return [self.evaluate(item.state) for item in items]


# end-evaluation
# begin-search
def build_search(stones: int, rng: Random) -> SearchRuntime[AlgorithmNode[Position]]:
    """Build a small adversarial search with a generous finite edge allowance."""
    if not 1 <= stones <= 8:
        message = "This tutorial accepts starting piles from 1 to 8"
        raise ValueError(message)
    args = SearchArgs(
        node_selector=ComposedNodeSelectorArgs(
            type=NodeSelectorType.COMPOSED,
            priority=NoPriorityCheckArgs(type=NodeSelectorType.PRIORITY_NOOP),
            base=UniformArgs(type=NodeSelectorType.UNIFORM),
        ),
        opening_type=OpeningType.ALL_CHILDREN,
        stopping_criterion=TreeBranchLimitArgs(
            type=StoppingCriterionTypes.TREE_BRANCH_LIMIT, tree_branch_limit=128
        ),
        recommender_rule=AlmostEqualLogistic(
            type="almost_equal_logistic", temperature=1.0
        ),
    )
    return create_search(
        state_type=Position,
        dynamics=Rules(),
        starting_state=Position(stones),
        args=args,
        random_generator=rng,
        master_state_value_evaluator=Evaluator(),
        state_representation_factory=None,
    )


def run(stones: int = 5) -> tuple[str, float]:
    """Explore one fresh game and return the move and root score."""
    rng = Random(0)
    result = build_search(stones, rng).explore(rng)
    move = result.branch_recommendation
    return move.recommended_name, move.evaluation.score


# end-search
if __name__ == "__main__":
    take, value = run()
    print(f"stones=5: take={take}, root value={value:.1f} (White)")
