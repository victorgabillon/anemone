"""Recursive statistical estimates for maximization, never certified bounds."""

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from enum import StrEnum
from itertools import chain
from statistics import mean
from types import MappingProxyType

from .reachable import ReachableEvidenceError, _finite_score, _validate_id


def _validate_type(value: object, expected: type[object], message: str) -> None:
    if not isinstance(value, expected):
        raise ReachableEvidenceError(message)


class StatisticalSource(StrEnum):
    """Record the computation's origin, independently of search certainty."""

    EXACT_INPUT = "exact_input"
    DIRECT_SEED = "direct_seed"
    RECURSIVE = "recursive"


@dataclass(frozen=True, slots=True)
class StatisticalInput:
    """Consumer-authenticated scalar facts in the node's utility coordinates.

    ``exact`` is an authoritative exact value, not a bound or a prediction.
    ``fully_expanded`` must come from opening bookkeeping, never child presence.
    Missing opening information is allowed only at exact nodes or childless
    seeds, where it cannot affect this calculation. Supplied facts are always
    validated, even when the recurrence does not use them.
    """

    direct: float | None = None
    exact: float | None = None
    fully_expanded: bool | None = None
    terminal: bool = False

    def __post_init__(self) -> None:
        """Reject nonfinite values, ambiguous flags and unproven terminals."""
        for field in ("direct", "exact"):
            value = getattr(self, field)
            if value is not None:
                object.__setattr__(self, field, _finite_score(value))
        if self.fully_expanded is not None:
            _validate_type(
                self.fully_expanded, bool, "Opening completeness must be bool or None."
            )
        _validate_type(self.terminal, bool, "Terminality must be bool.")
        if self.terminal and self.exact is None:
            message = "A terminal requires an authoritative exact value."
            raise ReachableEvidenceError(message)


@dataclass(frozen=True, slots=True)
class StatisticalEstimate:
    """Two statistical scalars and their origin; no witness or proof semantics.

    Equality of the scalars never establishes exactness or a reliable training
    target. In particular DIRECT_SEED is the input prediction copied twice.
    """

    pessimistic: float
    optimistic: float
    source: StatisticalSource

    def __post_init__(self) -> None:
        """Validate scalars and the recurrence's numerical ordering invariant."""
        for field in ("pessimistic", "optimistic"):
            object.__setattr__(self, field, _finite_score(getattr(self, field)))
        if self.pessimistic > self.optimistic:
            message = "Statistical estimates require pessimistic <= optimistic."
            raise ReachableEvidenceError(message)
        _validate_type(
            self.source, StatisticalSource, "Supply an explicit StatisticalSource."
        )


def reduce_statistical(
    local: StatisticalInput,
    children: Iterable[StatisticalEstimate],
) -> StatisticalEstimate:
    """Reduce children already transformed to the parent's utility coordinates.

    Every occurrence has equal weight: two represented actions reaching the
    same child count twice. The caller must not accidentally duplicate edges.
    Exact input overrides estimates, but children are still consumed/validated.
    A childless non-exact node is a seed even if marked fully expanded.
    """
    _validate_type(local, StatisticalInput, "Supply explicit StatisticalInput facts.")
    iterator = iter(children)
    try:
        first = next(iterator)
    except StopIteration:
        if local.exact is not None:
            return StatisticalEstimate(
                local.exact, local.exact, StatisticalSource.EXACT_INPUT
            )
        if local.direct is None:
            message = "A non-exact childless seed requires a direct evaluation."
            raise ReachableEvidenceError(message) from None
        return StatisticalEstimate(
            local.direct, local.direct, StatisticalSource.DIRECT_SEED
        )

    if local.terminal:
        message = "A terminal cannot have represented children."
        raise ReachableEvidenceError(message)

    upper = float("-inf")

    def lower_values() -> Iterator[float]:
        nonlocal upper
        for child in chain((first,), iterator):
            _validate_type(
                child,
                StatisticalEstimate,
                "Each represented child needs a StatisticalEstimate.",
            )
            upper = max(upper, child.optimistic)
            yield child.pessimistic

    # statistics.mean accumulates float ratios exactly: order-independent,
    # without overflowing a finite mean or storing a list of child estimates.
    lower = mean(lower_values())
    if local.exact is not None:
        return StatisticalEstimate(
            local.exact, local.exact, StatisticalSource.EXACT_INPUT
        )
    if local.fully_expanded is None:
        message = "A non-exact node with children requires opening completeness."
        raise ReachableEvidenceError(message)
    if not local.fully_expanded:
        if local.direct is None:
            message = (
                "A partially expanded non-exact node requires a direct evaluation."
            )
            raise ReachableEvidenceError(message)
        upper = max(upper, local.direct)
    return StatisticalEstimate(lower, upper, StatisticalSource.RECURSIVE)


def recursive_estimates[NodeT](
    nodes_bottom_up: Iterable[NodeT],
    *,
    node_id: Callable[[NodeT], str],
    child_ids: Callable[[NodeT], Iterable[str]],
    local_input: Callable[[NodeT], StatisticalInput],
    to_parent: Callable[[NodeT, str, float], float] | None = None,
) -> Mapping[str, StatisticalEstimate]:
    """Compute a frozen DAG in O(V + E) work once bottom-up order is available.

    IDs occur once; every concrete child must precede every parent. Repeated
    child references count once per occurrence (represented action). Shared
    descendants are computed once. No states, paths or adjacency copy are kept.

    By default all scalars use one common coordinate system. ``to_parent`` may
    supply a deterministic increasing affine edge transformation, e.g. reward
    plus nonnegative discount. It receives parent, child ID and scalar. Distinct
    actions to the same child must share that transform; otherwise the consumer
    must use reduce_statistical with its own edge-aware traversal. Nonlinear or
    perspective-reversing transforms do not implement this MAX recurrence.

    Returned values are statistical estimates only. No search/evidence value,
    exactness flag, training target or live policy is changed. The graph and
    extractor facts must stay fixed throughout the pass.
    """
    results: dict[str, StatisticalEstimate] = {}

    def children(node: NodeT, key: str) -> Iterator[StatisticalEstimate]:
        for child_id in child_ids(node):
            _validate_id(child_id)
            if child_id == key or child_id not in results:
                message = (
                    f"Child {child_id!r} of {key!r} is missing or not earlier in "
                    "the bottom-up input; cycles and forward references are unsupported."
                )
                raise ReachableEvidenceError(message)
            child = results[child_id]
            if to_parent is not None:
                child = StatisticalEstimate(
                    to_parent(node, child_id, child.pessimistic),
                    to_parent(node, child_id, child.optimistic),
                    child.source,
                )
            yield child

    for node in nodes_bottom_up:
        key = node_id(node)
        _validate_id(key)
        if key in results:
            message = f"Duplicate evidence node ID {key!r}."
            raise ReachableEvidenceError(message)
        results[key] = reduce_statistical(local_input(node), children(node, key))
    return MappingProxyType(results)
