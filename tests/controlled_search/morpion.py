"""Opt-in test adapters over real Atomheart; no production defaults change."""

from dataclasses import dataclass, replace
from typing import Any

from atomheart.games.morpion import MorpionDynamics, MorpionState
from atomheart.games.morpion.canonical import (
    _transform_move_rooted,
    apply_rooted_symmetry,
)
from atomheart.games.morpion.checkpoints import MorpionStateCheckpointCodec
from atomheart.games.morpion.dynamics import _ListBranchKeyGen, transform_action_rooted
from valanga import SOLO, Outcome, OverEvent
from valanga.evaluations import Certainty, Value


def geometry(board: MorpionState, symmetry: int = 0) -> tuple:
    """Full stored-frame geometry, mapped by an existing rooted D4 transform."""
    return (
        tuple(
            sorted(
                _transform_move_rooted(move, symmetry) for move in board.played_moves
            )
        ),
        tuple(sorted(apply_rooted_symmetry(point, symmetry) for point in board.points)),
    )


def canonical(board: MorpionState) -> tuple[tuple, tuple[int, ...]]:
    """Return full canonical geometry and ALL maps to that geometry."""
    images = tuple(geometry(board, symmetry) for symmetry in range(8))
    key = min(images)
    return key, tuple(i for i, image in enumerate(images) if image == key)


def mapped_action(action: tuple, symmetries: tuple[int, ...]) -> tuple:
    """Map a full action to its canonical-parent stabilizer-orbit key."""
    return min(transform_action_rooted(action, symmetry) for symmetry in symmetries)


@dataclass(frozen=True)
class State:
    """The existing test adapter: real Morpion state plus exact terminal/solo turn."""

    board: MorpionState
    is_terminal: bool = False
    turn: Any = SOLO

    @property
    def tag(self) -> tuple:
        """Use full geometry for this explicit test identity, never a digest."""
        return canonical(self.board)[0]

    def is_game_over(self) -> bool:
        """Return the retained terminal fact."""
        return self.is_terminal

    def pprint(self) -> str:
        """Render the underlying game state."""
        return self.board.pprint()


class Dynamics:
    """Forward all game work; matched modes only adapt the public action order."""

    def __init__(self, matched: bool = False) -> None:
        """Initialize the existing game adapter without changing production defaults."""
        self.inner = MorpionDynamics()
        self.matched = matched

    def legal_actions(self, state: State) -> Any:
        """Order representative actions only for the explicit compatibility profile."""
        actions = self.inner.legal_actions(state.board)
        if not self.matched:
            return actions
        _, symmetries = canonical(state.board)
        return _ListBranchKeyGen(
            sorted(
                actions.get_all(), key=lambda action: mapped_action(action, symmetries)
            )
        )

    def step(self, state: State, action: Any) -> Any:
        """Apply the actual Atomheart transition."""
        result = self.inner.step(state.board, action)
        return replace(result, next_state=State(result.next_state, result.is_over))

    def action_name(self, state: State, action: Any) -> str:
        """Delegate action naming to Atomheart."""
        return self.inner.action_name(state.board, action)

    def action_from_name(self, state: State, name: str) -> Any:
        """Delegate action decoding to Atomheart."""
        return self.inner.action_from_name(state.board, name)


class Evaluator:
    """Cheap symmetry-invariant raw lines; engine default scaling remains intact."""

    def __init__(self, offset: float = 0.0) -> None:
        """Initialize the existing game adapter without changing production defaults."""
        self.over = self
        self.offset = offset
        self.requests: list[Any] = []

    def check_obvious_over_events(self, state: State) -> tuple[Any, Any]:
        """Supply the real terminal outcome and achieved move count."""
        if state.is_terminal:
            return (
                OverEvent(
                    outcome=Outcome.WIN, winner=None, termination="no_legal_moves"
                ),
                float(state.board.moves),
            )
        return None, None

    def evaluate_batch_items(self, items: Any) -> list[Value]:
        """Supply ordered deterministic line-count predictions."""
        items = tuple(items)
        for node in items:
            lines, points = canonical(node.state.board)[0]
            self.requests.append(
                [
                    [
                        node.tree_depth,
                        [list(x) for x in lines],
                        [list(x) for x in points],
                    ],
                    float(node.state.board.moves) + self.offset,
                ]
            )
        return [
            Value(
                score=float(node.state.board.moves) + self.offset,
                certainty=Certainty.ESTIMATE,
            )
            for node in items
        ]


class Codec:
    """Forward checkpoint encoding/reconstruction to Atomheart's real codec."""

    def __init__(self) -> None:
        """Initialize the existing game adapter without changing production defaults."""
        self.inner = MorpionStateCheckpointCodec()
        self.dynamics = MorpionDynamics()

    def wrap(self, board: MorpionState) -> State:
        """Wrap a restored board with exact terminality."""
        return State(board, self.dynamics.is_terminal_state(board))

    def dump_anchor_ref(self, state: State) -> object:
        """Delegate anchor encoding to the existing game codec."""
        return self.inner.dump_anchor_ref(state.board)

    def dump_delta_from_parent(
        self, *, parent_state: State, child_state: State, branch_from_parent: Any = None
    ) -> object:
        """Delegate delta encoding to the existing game codec."""
        return self.inner.dump_delta_from_parent(
            parent_state=parent_state.board,
            child_state=child_state.board,
            branch_from_parent=branch_from_parent,
        )

    def load_anchor_ref(self, anchor_ref: object) -> State:
        """Restore an anchor through the existing game codec."""
        return self.wrap(self.inner.load_anchor_ref(anchor_ref))

    def load_child_from_delta(
        self, *, parent_state: State, delta_ref: object, branch_from_parent: Any = None
    ) -> State:
        """Restore a child through the existing game codec."""
        return self.wrap(
            self.inner.load_child_from_delta(
                parent_state=parent_state.board,
                delta_ref=delta_ref,
                branch_from_parent=branch_from_parent,
            )
        )

    def dump_state_summary(self, state: State) -> object:
        """Retain the opt-in identity in the restored descendant registry."""
        return replace(self.inner.dump_state_summary(state.board), tag=state.tag)

    def dump_state_parent_branch_for_checkpoint(
        self, branch_from_parent: Any
    ) -> object:
        """Delegate parent-action encoding."""
        return self.inner.dump_state_parent_branch_for_checkpoint(branch_from_parent)


def reference_actions(board: MorpionState) -> tuple:
    """Independent full scan shared by published 0.3.2 and optimized R6."""
    return tuple(sorted(MorpionDynamics()._enumerate_raw_actions(board)))
