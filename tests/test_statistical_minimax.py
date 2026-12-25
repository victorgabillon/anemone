"""Independent fixed-perspective and strategy oracles for the relative MAX fold."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cache
from itertools import product
from random import Random
from statistics import median
from typing import Any, cast

import pytest

from anemone.evidence import (
    ReachableEvidenceError,
    StatisticalEstimate,
    StatisticalInput,
    StatisticalSource,
    recursive_estimates,
    reduce_statistical,
)


@dataclass(frozen=True)
class Position:
    """Provide Position test behavior."""

    key: str
    player: int  # +1 MAX / -1 MIN in a fixed reference player's perspective.
    children: tuple[str, ...] = ()
    direct: float | None = 0
    exact: float | None = None
    full: bool | None = True
    terminal: bool = False


def relative_facts(node: Position) -> StatisticalInput:
    """Express this position's scalar inputs in its player-relative coordinates."""
    return StatisticalInput(
        direct=None if node.direct is None else node.player * node.direct,
        exact=None if node.exact is None else node.player * node.exact,
        fully_expanded=node.full,
        terminal=node.terminal,
    )


def production(rows: list[Position]) -> Mapping[str, StatisticalEstimate]:
    """Compute statistical estimates with the production coordinate transform."""
    players = {node.key: node.player for node in rows}

    def to_parent(
        parent: Position, child_id: str, child: StatisticalEstimate
    ) -> StatisticalEstimate:
        if parent.player == players[child_id]:
            return child
        return StatisticalEstimate(-child.optimistic, -child.pessimistic, child.source)

    return recursive_estimates(
        rows,
        node_id=lambda node: node.key,
        child_ids=lambda node: node.children,
        local_input=relative_facts,
        to_parent=to_parent,
    )


def fixed_pair(node: Position, result: StatisticalEstimate) -> tuple[float, float]:
    """Return estimate endpoints in the fixed player perspective."""
    if node.player == 1:
        return result.pessimistic, result.optimistic
    return -result.optimistic, -result.pessimistic


def reference(rows: list[Position]) -> dict[str, tuple[Fraction, Fraction]]:
    """Use explicit MIN/MAX equations, exact rational means and no edge transforms."""
    nodes = {node.key: node for node in rows}

    @cache
    def visit(key: str) -> tuple[Fraction, Fraction]:
        node = nodes[key]
        if node.exact is not None:
            return Fraction(node.exact), Fraction(node.exact)
        if not node.children:
            assert node.direct is not None
            return Fraction(node.direct), Fraction(node.direct)
        pairs = [visit(child) for child in node.children]
        if node.player == 1:
            lower = sum(p[0] for p in pairs) / len(pairs)
            upper = max(p[1] for p in pairs)
            if not node.full:
                assert node.direct is not None
                upper = max(upper, Fraction(node.direct))
        else:
            lower = min(p[0] for p in pairs)
            upper = sum(p[1] for p in pairs) / len(pairs)
            if not node.full:
                assert node.direct is not None
                lower = min(lower, Fraction(node.direct))
        return lower, upper

    return {key: visit(key) for key in nodes}


def minimax(
    rows: list[Position], *, include_partial_direct: bool
) -> dict[str, Fraction]:
    """Ordinary minimax on the fixed frontier, cutting off at authoritative facts."""
    nodes = {node.key: node for node in rows}

    @cache
    def solve(key: str) -> Fraction:
        node = nodes[key]
        if node.exact is not None:
            return Fraction(node.exact)
        if not node.children:
            assert node.direct is not None
            return Fraction(node.direct)
        values = [solve(child) for child in node.children]
        if include_partial_direct and not node.full:
            assert node.direct is not None
            values.append(Fraction(node.direct))
        return (max if node.player == 1 else min)(values)

    return {key: solve(key) for key in nodes}


def mixed_graph() -> list[Position]:
    """Build a small graph with alternating player perspectives."""
    return [
        Position("a", 1, direct=8),
        Position("b", -1, direct=-4),
        Position("c", 1, direct=2),
        Position("d", -1, direct=6),
        Position("m", -1, ("a", "b", "c")),
        Position("x", 1, ("a", "c")),
        Position("shared", 1, ("m", "x", "d")),
        Position("n", -1, ("shared", "m")),
        Position("root", 1, ("n", "shared", "shared")),
    ]


def assert_oracles(rows: list[Position]) -> None:
    """Compare production estimates with independent recursive and minimax oracles."""
    result, expected = production(rows), reference(rows)
    represented = minimax(rows, include_partial_direct=False)
    augmented = minimax(rows, include_partial_direct=True)
    for node in rows:
        lower, upper = fixed_pair(node, result[node.key])
        assert (lower, upper) == pytest.approx(tuple(map(float, expected[node.key])))
        assert lower <= float(represented[node.key]) <= upper
        assert lower <= float(augmented[node.key]) <= upper
        if node.exact is not None:
            assert lower == upper == node.exact
            assert result[node.key].source is StatisticalSource.EXACT_INPUT


def test_variable_branching_extra_turns_transpositions_and_multiple_depths() -> None:
    """Verify variable branching extra turns transpositions and multiple depths."""
    rows = mixed_graph()
    assert_oracles(rows)
    result = production(rows)
    assert fixed_pair(rows[-1], result["root"]) == pytest.approx((2 / 9, 8))
    assert result["m"].pessimistic == -2
    assert result["m"].optimistic == 4
    # Same shared node arrives through opposite-player and same-player parents;
    # it also occurs at different distances from root. No parity rule suffices.
    reordered = [rows[i] for i in (3, 0, 2, 1, 5, 4, 6, 7, 8)]
    assert production(reordered) == result


@pytest.mark.parametrize(
    "full,direct,expected",
    [
        (True, 130, (80, 90)),
        (False, 50, (50, 90)),
        (False, 130, (80, 90)),
    ],
)
def test_min_partial_direct_enters_lower_extremum(
    full: bool, direct: float, expected: tuple[float, float]
) -> None:
    """Verify min partial direct enters lower extremum."""
    rows = [
        Position("a", 1, direct=100),
        Position("b", -1, direct=80),
        Position("root", -1, ("a", "b"), direct=direct, full=full),
    ]
    assert fixed_pair(rows[-1], production(rows)["root"]) == expected
    assert_oracles(rows)


@pytest.mark.parametrize("player", [-1, 1])
def test_exact_nonterminal_is_an_authoritative_cutoff_in_either_perspective(
    player: int,
) -> None:
    """Verify exact nonterminal is an authoritative cutoff in either perspective."""
    rows = [
        Position("child", -player, direct=100),
        Position("root", player, ("child",), direct=900, exact=-20, full=None),
    ]
    assert_oracles(rows)
    assert fixed_pair(rows[-1], production(rows)["root"]) == (-20, -20)
    # A descendant-only heuristic minimax of 100 is a DIFFERENT game: the
    # sandwich theorem must respect the same authoritative cutoff as L and U.
    assert (
        minimax(
            [replace(row, exact=None, full=True) for row in rows],
            include_partial_direct=False,
        )["root"]
        == 100
    )


@pytest.mark.parametrize("player", [-1, 1])
def test_exact_terminal_without_neural_or_opening_data(player: int) -> None:
    """Verify exact terminal without neural or opening data."""
    row = Position("terminal", player, direct=None, exact=7, full=None, terminal=True)
    assert_oracles([row])
    assert production([row])[row.key] == StatisticalEstimate(
        player * 7, player * 7, StatisticalSource.EXACT_INPUT
    )


@pytest.mark.parametrize("partial", [False, True])
def test_random_acyclic_games_against_independent_fixed_perspective_oracles(
    partial: bool,
) -> None:
    """Verify random acyclic games against independent fixed perspective oracles."""
    rng = Random(8652)
    for _ in range(40):
        rows = []
        for i in range(20):
            children = (
                tuple(str(rng.randrange(i)) for _ in range(rng.randrange(5)))
                if i
                else ()
            )
            rows.append(
                Position(
                    str(i),
                    rng.choice((-1, 1)),
                    children,
                    direct=rng.randrange(-50, 51),
                    exact=rng.randrange(-50, 51) if rng.randrange(8) == 0 else None,
                    full=not partial or bool(rng.randrange(2)),
                )
            )
        assert_oracles(rows)


def test_uniform_vs_optimal_interpretation_by_enumerating_pure_strategies() -> None:
    """Verify uniform vs optimal interpretation by enumerating pure strategies."""
    rows = mixed_graph()
    nodes = {node.key: node for node in rows}

    def strategies(player: int) -> list[dict[str, int]]:
        choices = [node for node in rows if node.children and node.player == player]
        return [
            dict(zip((node.key for node in choices), indices, strict=True))
            for indices in product(*(range(len(node.children)) for node in choices))
        ]

    def payoff(
        max_policy: Mapping[str, int] | None, min_policy: Mapping[str, int] | None
    ) -> Fraction:
        @cache
        def visit(key: str) -> Fraction:
            node = nodes[key]
            if not node.children:
                return Fraction(node.direct)
            policy = max_policy if node.player == 1 else min_policy
            if policy is None:  # Uniform over represented ACTIONS, with multiplicity.
                return sum(visit(child) for child in node.children) / len(node.children)
            return visit(node.children[policy[key]])

        return visit("root")

    max_policies, min_policies = strategies(1), strategies(-1)
    uniform_max_vs_best_min = min(payoff(None, policy) for policy in min_policies)
    best_max_vs_uniform_min = max(payoff(policy, None) for policy in max_policies)
    value = max(min(payoff(a, b) for b in min_policies) for a in max_policies)
    assert uniform_max_vs_best_min == Fraction(2, 9)
    assert value == best_max_vs_uniform_min == 8
    result = fixed_pair(rows[-1], production(rows)["root"])
    assert result == pytest.approx(
        (float(uniform_max_vs_best_min), float(best_max_vs_uniform_min))
    )
    assert result[0] <= value <= result[1]


def test_aggregation_is_replaceable_without_changing_traversal_or_coordinates() -> None:
    """Verify aggregation is replaceable without changing traversal or coordinates."""
    rows = [
        Position("a", 1, direct=0),
        Position("b", 1, direct=2),
        Position("c", 1, direct=10),
        Position("root", 1, ("a", "b", "c")),
    ]
    calls = []

    def median_policy(
        local: StatisticalInput, children: Iterable[StatisticalEstimate]
    ) -> StatisticalEstimate:
        children = tuple(children)
        calls.append(local)
        default = reduce_statistical(local, children)
        if default.source is not StatisticalSource.RECURSIVE:
            return default
        return replace(
            default, pessimistic=median(child.pessimistic for child in children)
        )

    result = recursive_estimates(
        rows,
        node_id=lambda n: n.key,
        child_ids=lambda n: n.children,
        local_input=relative_facts,
        reducer=median_policy,
    )
    assert result["root"].pessimistic == 2
    assert production(rows)["root"].pessimistic == 4
    assert len(calls) == len(rows)


@pytest.mark.parametrize("children", [("missing",), ("leaf", "missing"), ("root",)])
def test_short_circuit_policy_cannot_bypass_topology_validation(
    children: tuple[object, ...],
) -> None:
    """Verify short circuit policy cannot bypass topology validation."""
    rows = [Position("leaf", 1), Position("root", 1, children)]
    with pytest.raises(ReachableEvidenceError):
        recursive_estimates(
            rows,
            node_id=lambda n: n.key,
            child_ids=lambda n: n.children,
            local_input=relative_facts,
            reducer=lambda local, children: StatisticalEstimate(
                1, 1, StatisticalSource.DIRECT_SEED
            ),
        )


def test_policy_return_type_is_checked() -> None:
    """Verify policy return type is checked."""
    with pytest.raises(ReachableEvidenceError, match="reducer must return"):
        recursive_estimates(
            [Position("leaf", 1)],
            node_id=lambda n: n.key,
            child_ids=lambda n: n.children,
            local_input=relative_facts,
            reducer=lambda local, children: cast("Any", 1),
        )


@pytest.mark.parametrize(
    "children", [("missing",), ("leaf", "missing"), ("root",), ("",), (1,)]
)
def test_swallowed_child_validation_error_still_rejects_graph(
    children: tuple[object, ...],
) -> None:
    """Verify swallowed child validation error still rejects graph."""
    caught = []

    def fallback(
        local: StatisticalInput, estimates: Iterable[StatisticalEstimate]
    ) -> StatisticalEstimate:
        try:
            tuple(estimates)
        except ReachableEvidenceError as error:
            caught.append(error)
        return StatisticalEstimate(1, 1, StatisticalSource.DIRECT_SEED)

    with pytest.raises(ReachableEvidenceError, match="validation did not complete"):
        recursive_estimates(
            [Position("leaf", 1), Position("root", 1, children)],
            node_id=lambda node: node.key,
            child_ids=lambda node: node.children,
            local_input=relative_facts,
            reducer=fallback,
        )
    assert len(caught) == 1
