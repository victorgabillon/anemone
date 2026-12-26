"""Runtime budgets for materialized opening expansion."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import cast


class InitialExpansionRejectedError(RuntimeError):
    """A complete initial batch could not be admitted before mutation."""

    def __init__(self, reason: str) -> None:
        """Keep the machine-readable refusal reason."""
        self.reason = reason
        super().__init__(reason)


@dataclass(slots=True)
class OpeningExpansionBudget:
    """Budget consumed by actual materialized tree-edge openings."""

    remaining_branch_openings: int | None = None
    remaining_new_nodes: int | None = None
    require_complete_initial_batch: bool = False
    resource_stop: Callable[[], str | None] | None = None
    retain_continuation_edges: bool = True
    observe_k64: bool = False

    def __post_init__(self) -> None:
        """Reject noninteger capacities, including booleans."""
        for capacity in (self.remaining_branch_openings, self.remaining_new_nodes):
            if capacity is not None and (
                isinstance(capacity, bool)
                or not isinstance(cast("object", capacity), int)
                or capacity < 0
            ):
                message = "Expansion capacities must be nonnegative integers or None"
                raise ValueError(message)
        if (
            self.remaining_new_nodes is not None
            and not self.require_complete_initial_batch
        ):
            message = "Node capacity requires complete initial-batch admission"
            raise ValueError(message)

    def admit_initial_batch(self, count: int) -> None:
        """Conservatively reserve room for all initials without consuming it.

        Each initial can create at most one node. No continuation runs until the
        entire admitted batch has opened. A refusal consumes no RNG or capacity.
        """
        reason = self.resource_stop() if self.resource_stop is not None else None
        if (
            reason is None
            and self.remaining_branch_openings is not None
            and count > self.remaining_branch_openings
        ):
            reason = "complete_initial_branch_capacity"
        if (
            reason is None
            and self.remaining_new_nodes is not None
            and count > self.remaining_new_nodes
        ):
            reason = "complete_initial_node_capacity"
        if reason is not None:
            raise InitialExpansionRejectedError(reason)

    def continuation_stop_reason(self) -> str | None:
        """Check cheap consumer-owned resources before every further decision.

        Node exhaustion conservatively stops even an existing-edge-only suffix.
        Callers check actual terminality first. No global resource scan belongs
        in this callback; use a deadline, cancellation flag or cached accounting.
        """
        if self.resource_stop is not None:
            reason = self.resource_stop()
            if reason is not None:
                return reason
        if self.remaining_new_nodes == 0:
            return "unique_node_capacity"
        return None

    def record_node_creation(self, *, created: bool) -> None:
        """Charge actual creations, never transpositions or existing traversal."""
        if created and self.remaining_new_nodes is not None:
            assert self.remaining_new_nodes > 0, "Unadmitted node creation"
            self.remaining_new_nodes -= 1

    @classmethod
    def unlimited(cls) -> OpeningExpansionBudget:
        """Return an unlimited expansion budget."""
        return cls()

    @classmethod
    def from_tree_limits(
        cls,
        *,
        tree_branch_limit: int | None,
        current_branch_count: int,
    ) -> OpeningExpansionBudget:
        """Create a runtime budget from current tree-count limits."""
        if tree_branch_limit is None:
            return cls.unlimited()
        remaining_branch_openings = max(tree_branch_limit - current_branch_count, 0)
        return cls(remaining_branch_openings=remaining_branch_openings)

    def can_open_branch(self) -> bool:
        """Return whether one more branch edge may be materialized."""
        return (
            self.remaining_branch_openings is None or self.remaining_branch_openings > 0
        )

    def reserve_branch_opening(self) -> bool:
        """Reserve capacity for one materialized branch edge."""
        if not self.can_open_branch():
            return False
        if self.remaining_branch_openings is not None:
            self.remaining_branch_openings -= 1
        return True


def reserve_branch_opening(
    budget: OpeningExpansionBudget | None,
) -> bool:
    """Reserve one branch opening from ``budget`` when one is provided."""
    if budget is None:
        return True
    return budget.reserve_branch_opening()


__all__ = [
    "InitialExpansionRejectedError",
    "OpeningExpansionBudget",
    "reserve_branch_opening",
]
