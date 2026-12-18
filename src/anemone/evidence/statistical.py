"""Recursive statistical estimates for maximization, never certified bounds."""

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from enum import StrEnum
from itertools import chain
from statistics import mean

# Deliberate package-internal reuse; these helpers are not public API.
from .reachable import (
    ReachableEvidenceError,
    _finite_score,  # pyright: ignore[reportPrivateUsage]
    _fold_bottom_up,  # pyright: ignore[reportPrivateUsage]
)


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
        if (
            self.source
            in (StatisticalSource.EXACT_INPUT, StatisticalSource.DIRECT_SEED)
            and self.pessimistic != self.optimistic
        ):
            message = "Exact inputs and direct seeds require equal endpoints."
            raise ReachableEvidenceError(message)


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
    to_parent: Callable[[NodeT, str, StatisticalEstimate], StatisticalEstimate]
    | None = None,
    reducer: Callable[
        [StatisticalInput, Iterable[StatisticalEstimate]], StatisticalEstimate
    ] = reduce_statistical,
) -> Mapping[str, StatisticalEstimate]:
    """Compute a frozen DAG in O(V + E) work once bottom-up order is available.

    IDs occur once; every concrete child must precede every parent. Repeated
    child references count once per occurrence (represented action). Shared
    descendants are computed once. No states, paths or adjacency copy are kept.

    ``to_parent`` receives parent, child ID and the whole child estimate. For
    player-relative coordinates, retain the pair for the same player and use
    (-U, -L) when perspective changes. Determine this from authenticated player
    metadata, never depth parity. The single MAX reducer then gives the dual
    MIN recurrence in a fixed perspective. Direct/exact inputs must already be
    in each node's own coordinates. Positive affine edge conversions are also
    possible; distinct actions to one child must share the conversion here.
    Coordinate conversions must preserve the child's source provenance.

    ``reducer`` replaces only the local mathematics, independently of topology
    and coordinates. It must return a StatisticalEstimate and owns its exact,
    seed and partial-opening rules. The default implements the documented
    recurrence. Its minimax sandwich property is not promised for other policies.

    Returned values are statistical estimates only. No search/evidence value,
    exactness flag, training target or live policy is changed. The graph and
    extractor facts must stay fixed throughout the pass.
    """

    def reduce_node(
        node: NodeT,
        _key: str,
        children: Iterable[tuple[str, StatisticalEstimate]],
    ) -> StatisticalEstimate:
        def transformed_children() -> Iterator[StatisticalEstimate]:
            for child_id, child in children:
                transformed = (
                    child if to_parent is None else to_parent(node, child_id, child)
                )
                _validate_type(
                    transformed,
                    StatisticalEstimate,
                    "A coordinate transformation must return a StatisticalEstimate.",
                )
                if transformed.source is not child.source:
                    message = (
                        "Coordinate transformations must preserve source provenance."
                    )
                    raise ReachableEvidenceError(message)
                yield transformed

        result = reducer(local_input(node), transformed_children())
        _validate_type(
            result, StatisticalEstimate, "A reducer must return a StatisticalEstimate."
        )
        return result

    return _fold_bottom_up(
        nodes_bottom_up, node_id=node_id, child_ids=child_ids, reduce_node=reduce_node
    )
