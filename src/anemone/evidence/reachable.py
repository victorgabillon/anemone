"""Observational extrema on an explored DAG, independent of search values."""

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from types import MappingProxyType


class ObservationOrder(StrEnum):
    """Choose an extremum in one fixed scalar utility perspective."""

    MAX = "max"
    MIN = "min"


class ReachableEvidenceError(ValueError):
    """Reject invalid observations, references or bottom-up input."""


def _validate_id(node_id: object) -> None:
    if not isinstance(node_id, str) or not node_id:
        message = "Evidence node IDs must be nonempty strings."
        raise ReachableEvidenceError(message)


def _validate_order(order: object) -> None:
    if not isinstance(order, ObservationOrder):
        message = "Supply an explicit ObservationOrder.MAX or ObservationOrder.MIN."
        raise ReachableEvidenceError(message)


def _finite_score(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        message = "Evidence scores must be finite real scalars, not booleans."
        raise ReachableEvidenceError(message)
    try:
        score = float(value)
    except OverflowError as error:
        message = "Evidence scores must be representable as finite floats."
        raise ReachableEvidenceError(message) from error
    if not isfinite(score):
        message = "Evidence scores must be finite."
        raise ReachableEvidenceError(message)
    return score if score else 0.0


@dataclass(frozen=True, slots=True)
class ReachableObservation:
    """A finite score and its source ID, with no reference to a graph object."""

    score: float
    source_id: str

    def __post_init__(self) -> None:
        """Validate the observation and canonicalize signed zero."""
        _validate_id(self.source_id)
        object.__setattr__(self, "score", _finite_score(self.score))


def reduce_reachable(
    node_id: str,
    local_value: float | None,
    children: Iterable[ReachableObservation | None],
    *,
    order: ObservationOrder,
) -> ReachableObservation | None:
    """Reduce one local observation and already reduced children without mutation.

    Ties select the lexicographically smallest source ID in both orders. None
    denotes absence, never zero. The caller owns graph validation and can reuse
    this function for several quantities in an existing bottom-up traversal.
    An accessible extremum is not a minimax guarantee or an exactness proof.
    """
    _validate_id(node_id)
    _validate_order(order)
    best = (
        ReachableObservation(local_value, node_id) if local_value is not None else None
    )
    for candidate in children:
        if candidate is None:
            continue
        if best is None:
            best = candidate
            continue
        better_score = (
            candidate.score > best.score
            if order is ObservationOrder.MAX
            else candidate.score < best.score
        )
        if better_score or (
            candidate.score == best.score and candidate.source_id < best.source_id
        ):
            best = candidate
    return best


def _child_observations(
    node_id: str,
    child_ids: Iterable[str],
    results: Mapping[str, ReachableObservation | None],
) -> Iterator[ReachableObservation | None]:
    for child_id in child_ids:
        _validate_id(child_id)
        if child_id == node_id or child_id not in results:
            message = (
                f"Child {child_id!r} of {node_id!r} is missing or not earlier in "
                "the bottom-up input; cycles and forward references are unsupported."
            )
            raise ReachableEvidenceError(message)
        yield results[child_id]


# Used by statistical.py; keep this package-internal helper private.
def _fold_bottom_up[NodeT, ResultT](  # pyright: ignore[reportUnusedFunction]
    nodes_bottom_up: Iterable[NodeT],
    *,
    node_id: Callable[[NodeT], str],
    child_ids: Callable[[NodeT], Iterable[str]],
    reduce_node: Callable[[NodeT, str, Iterable[tuple[str, ResultT]]], ResultT],
) -> Mapping[str, ResultT]:
    """Admit an ordered DAG with pluggable, possibly short-circuiting policies."""
    results: dict[str, ResultT] = {}
    children_validated = False

    def child_results(
        parent_id: str, references: Iterable[str]
    ) -> Iterator[tuple[str, ResultT]]:
        nonlocal children_validated
        for child_id in references:
            _validate_id(child_id)
            if child_id == parent_id or child_id not in results:
                reference_error = (
                    f"Child {child_id!r} of {parent_id!r} is missing or not earlier in "
                    "the bottom-up input; cycles and forward references are unsupported."
                )
                raise ReachableEvidenceError(reference_error)
            yield child_id, results[child_id]
        children_validated = True

    for node in nodes_bottom_up:
        key = node_id(node)
        _validate_id(key)
        if key in results:
            message = f"Duplicate evidence node ID {key!r}."
            raise ReachableEvidenceError(message)
        children_validated = False
        children = child_results(key, child_ids(node))
        result = reduce_node(node, key, children)
        # A policy may short-circuit (e.g. at an exact node). Admission still
        # validates every reference; no adjacency list needs to be retained.
        for _ in children:
            pass
        # A swallowed validation error closes the generator before this marker
        # is set. Exhaustion alone therefore cannot certify valid references.
        if not children_validated:
            message = f"Child-reference validation did not complete for {key!r}."
            raise ReachableEvidenceError(message)
        results[key] = result
    return MappingProxyType(results)


def best_reachable[NodeT](
    nodes_bottom_up: Iterable[NodeT],
    *,
    node_id: Callable[[NodeT], str],
    child_ids: Callable[[NodeT], Iterable[str]],
    local_value: Callable[[NodeT], float | None],
    order: ObservationOrder,
) -> Mapping[str, ReachableObservation | None]:
    """Reduce an explored DAG stream with every child preceding all its parents.

    Each ID must occur exactly once and all concrete children must be included.
    Missing references, cycles and incorrect ordering fail closed. Disconnected
    components and repeated edges to the same child are supported. The stream
    and extractors are consumed once; no graph copy or state access is required.

    The read-only result contains every ID, including None for no observation.
    It owns only strings, scalars and immutable observations, not input nodes.
    Input facts and utility semantics must already be authenticated by the
    caller. Extractors must not mutate the graph or materialize lazy states.
    """
    _validate_order(order)
    results: dict[str, ReachableObservation | None] = {}
    for node in nodes_bottom_up:
        key = node_id(node)
        _validate_id(key)
        if key in results:
            message = f"Duplicate evidence node ID {key!r}."
            raise ReachableEvidenceError(message)
        results[key] = reduce_reachable(
            key,
            local_value(node),
            _child_observations(key, child_ids(node), results),
            order=order,
        )
    return MappingProxyType(results)
