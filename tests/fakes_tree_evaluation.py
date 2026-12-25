"""Shared test doubles for tree-evaluation-focused unit tests."""

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

from valanga import Color
from valanga.evaluations import Certainty, Value


def set_estimate_value(
    node_eval: Any,
    *,
    score: float,
    also_minmax: bool = True,
) -> None:
    """Set explicit ESTIMATE Value on a node evaluation test fixture."""
    value = Value(
        score=score,
        certainty=Certainty.ESTIMATE,
        over_event=None,
    )
    node_eval.direct_value = value
    if also_minmax:
        node_eval.minmax_value = value


@dataclass
class FakeOverEvent:
    """Small over-event stub for unit tests."""

    outcome: str | None = None
    winner: Color | None = None
    termination: str | None = None
    _is_over: bool = False

    def is_over(self) -> bool:
        """Return whether the configured test outcome is over."""
        return self._is_over

    def is_win(self) -> bool:
        """Return whether the outcome has ended with a winner."""
        return self._is_over and self.winner is not None

    def is_draw(self) -> bool:
        """Return whether the outcome has ended without a winner."""
        return self._is_over and self.winner is None

    def is_win_for(self, role: Color) -> bool:
        """Return whether the supplied role won the test outcome."""
        return self._is_over and self.winner is role

    def is_loss_for(self, role: Color) -> bool:
        """Return whether the supplied role lost the test outcome."""
        return self._is_over and self.winner is not None and self.winner is not role

    def becomes_over(
        self,
        *,
        outcome: str | None,
        winner: Color | None,
        termination: str | None,
    ) -> None:
        """Store the supplied terminal outcome on the fixture."""
        self._is_over = True
        self.outcome = outcome
        self.winner = winner
        self.termination = termination


@dataclass
class FakeChildEvaluation:
    """Child evaluation used by NodeMinmaxEvaluation unit tests."""

    value_white: float
    over_event: FakeOverEvent = field(default_factory=FakeOverEvent)
    direct_value: Value | None = None
    minmax_value: Value | None = None
    best_branch_sequence: list[Any] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Initialize canonical evaluation values for the test fixture."""
        canonical_value = Value(
            score=self.value_white,
            certainty=(
                Certainty.TERMINAL if self.over_event.is_over() else Certainty.ESTIMATE
            ),
            over_event=self.over_event if self.over_event.is_over() else None,
        )
        if self.direct_value is None:
            self.direct_value = canonical_value
        if self.minmax_value is None:
            self.minmax_value = self.direct_value

    def set_value(self, score: float) -> None:
        """Keep float bridge and canonical Values aligned in test mutations."""
        self.value_white = score
        canonical_value = Value(
            score=score,
            certainty=(
                Certainty.TERMINAL if self.over_event.is_over() else Certainty.ESTIMATE
            ),
            over_event=self.over_event if self.over_event.is_over() else None,
        )
        self.direct_value = canonical_value
        self.minmax_value = canonical_value

    def get_value_candidate(self) -> Value | None:
        """Return the backed-up value, falling back to its direct evaluation."""
        if self.minmax_value is not None:
            return self.minmax_value
        return self.direct_value

    def get_value(self) -> Value:
        """Return the fixture value and require it to be present."""
        candidate = self.get_value_candidate()
        assert candidate is not None, "FakeChildEvaluation has no Value candidate"
        return candidate

    def get_score(self) -> float:
        """Return the scalar score of the fixture value."""
        return self.get_value().score

    def has_exact_value(self) -> bool:
        """Return whether the fixture value is terminal or forced."""
        value = self.get_value_candidate()
        return value is not None and value.certainty in (
            Certainty.TERMINAL,
            Certainty.FORCED,
        )

    def is_terminal(self) -> bool:
        """Return whether the fixture has a terminal value."""
        value = self.get_value_candidate()
        return value is not None and value.certainty == Certainty.TERMINAL

    def has_over_event(self) -> bool:
        """Return whether the fixture value carries a terminal outcome."""
        value = self.get_value_candidate()
        return value is not None and value.over_event is not None

    def _effective_over_event(self) -> FakeOverEvent | None:
        candidate = self.get_value_candidate()
        if candidate is not None and candidate.over_event is not None:
            return candidate.over_event
        return self.over_event

    def is_win_for(self, role: Color) -> bool:
        """Return whether the supplied role won the test outcome."""
        over = self._effective_over_event()
        return over is not None and over.is_win_for(role)

    def is_loss_for(self, role: Color) -> bool:
        """Return whether the supplied role lost the test outcome."""
        over = self._effective_over_event()
        return over is not None and over.is_loss_for(role)

    def is_draw(self) -> bool:
        """Return whether the outcome has ended without a winner."""
        over = self._effective_over_event()
        return over is not None and over.is_draw()


@dataclass
class FakeChildNode:
    """Minimal child node API expected by tree-evaluation tests."""

    node_id: int
    tree_evaluation: FakeChildEvaluation

    @property
    def id(self) -> int:
        """Return the fixture id."""
        return self.node_id

    @property
    def tree_node(self) -> Any:
        """Return the fixture tree node."""
        return SimpleNamespace(id=self.node_id)

    def is_over(self) -> bool:
        """Return whether the configured test outcome is over."""
        return self.tree_evaluation.is_terminal()
