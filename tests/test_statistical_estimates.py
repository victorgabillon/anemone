"""Hand calculations and independent oracles for the statistical recurrence."""

import gc
import math
import weakref
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import permutations
from random import Random
from typing import Any, cast, get_type_hints

import pytest
from valanga.evaluations import Certainty, Value

from anemone.evidence import (
    ObservationOrder,
    ReachableEvidenceError,
    StatisticalEstimate,
    StatisticalInput,
    StatisticalSource,
    best_reachable,
    live_child_ids,
    recursive_estimates,
    reduce_statistical,
    snapshot_nodes_bottom_up,
)
from anemone.node_evaluation.tree.single_agent.node_max_evaluation import (
    NodeMaxEvaluation,
)
from anemone.nodes.algorithm_node.algorithm_node import AlgorithmNode
from anemone.nodes.tree_node import TreeNode
from anemone.training_export import TrainingNodeSnapshot, TrainingTreeSnapshot


@dataclass
class Row:
    """Provide Row test behavior."""

    key: str
    children: tuple[str, ...] = ()
    direct: float | None = None
    exact: float | None = None
    full: bool | None = None
    terminal: bool = False

    def facts(self) -> StatisticalInput:
        """Return the explicit statistical inputs attached to this test row."""
        return StatisticalInput(self.direct, self.exact, self.full, self.terminal)


def compute(rows: Iterable[Row]) -> Mapping[str, StatisticalEstimate]:
    """Reduce the supplied rows through the production statistical implementation."""
    return recursive_estimates(
        rows,
        node_id=lambda row: row.key,
        child_ids=lambda row: row.children,
        local_input=Row.facts,
    )


def pair(value: StatisticalEstimate) -> tuple[float, float]:
    """Return pessimistic and optimistic estimate endpoints."""
    return value.pessimistic, value.optimistic


@pytest.mark.parametrize("terminal", [False, True])
@pytest.mark.parametrize("direct", [None, 900])
def test_authoritative_exact_overrides_direct(
    terminal: bool, direct: float | None
) -> None:
    """Verify authoritative exact overrides direct."""
    result = compute([Row("e", direct=direct, exact=7, terminal=terminal)])["e"]
    assert pair(result) == (7, 7)
    assert result.source is StatisticalSource.EXACT_INPUT


def test_exact_nonterminal_with_children_and_missing_direct_or_opening() -> None:
    """Verify exact nonterminal with children and missing direct or opening."""
    rows = [Row("leaf", direct=999), Row("root", ("leaf",), exact=4)]
    assert pair(compute(rows)["root"]) == (4, 4)


@pytest.mark.parametrize("full", [False, True, None])
def test_childless_seed_never_infers_exactness(full: bool | None) -> None:
    """Verify childless seed never infers exactness."""
    result = compute([Row("n", direct=0, full=full)])["n"]
    assert pair(result) == (0, 0)
    assert result.source is StatisticalSource.DIRECT_SEED


@pytest.mark.parametrize(
    ("full", "direct", "expected"),
    [(True, 130, 100), (True, None, 100), (False, 130, 130), (False, 10, 100)],
)
def test_hand_calculated_expansion_cases(
    full: bool, direct: float | None, expected: float
) -> None:
    """Verify hand calculated expansion cases."""
    rows = [
        Row("a", exact=100, terminal=True),
        Row("b", direct=80),
        Row("root", ("a", "b"), direct=direct, full=full),
    ]
    result = compute(rows)["root"]
    assert pair(result) == (90, expected)
    assert result.source is StatisticalSource.RECURSIVE


def test_recursive_local_mean_is_neither_leaf_mean_nor_mean_of_search_maxima() -> None:
    """Verify recursive local mean is neither leaf mean nor mean of search maxima."""
    rows = [
        Row("a", direct=0),
        Row("b", direct=100),
        Row("c", direct=80),
        Row("left", ("a", "b"), full=True),
        Row("root", ("left", "c"), full=True),
    ]
    result = compute(rows)
    assert pair(result["left"]) == (50, 100)
    assert pair(result["root"]) == (65, 100)
    assert result["root"].pessimistic != (0 + 100 + 80) / 3
    assert result["root"].pessimistic != (100 + 80) / 2


def test_transposition_and_repeated_actions_have_explicit_multiplicity() -> None:
    """Verify transposition and repeated actions have explicit multiplicity."""
    rows = [
        Row("a", direct=0),
        Row("shared", direct=90),
        Row("left", ("a", "shared"), full=True),
        Row("right", ("shared",), full=True),
        Row("root", ("left", "right", "right"), full=True),
    ]
    assert pair(compute(rows)["root"]) == (75, 90)
    assert compute([rows[i] for i in (1, 0, 3, 2, 4)]) == compute(rows)
    rows[-1] = replace(rows[-1], children=("left", "right"))
    assert pair(compute(rows)["root"]) == (67.5, 90)


def test_full_transition_reevaluation_and_lower_only_change() -> None:
    """Verify full transition reevaluation and lower only change."""
    rows = [
        Row("a", direct=100),
        Row("b", direct=80),
        Row("parent", ("a", "b"), direct=130, full=False),
        Row("root", ("parent",), full=True),
    ]
    assert pair(compute(rows)["root"]) == (90, 130)
    rows[2] = replace(rows[2], full=True)
    assert pair(compute(rows)["root"]) == (90, 100)
    rows[1] = replace(rows[1], direct=60)
    assert pair(compute(rows)["root"]) == (80, 100)
    rows[0] = replace(rows[0], exact=25)
    assert pair(compute(rows)["root"]) == (42.5, 60)


def test_equal_recursive_estimates_are_not_exact() -> None:
    """Verify equal recursive estimates are not exact."""
    result = compute([Row("a", exact=4), Row("p", ("a",), full=True)])["p"]
    assert pair(result) == (4, 4)
    assert result.source is StatisticalSource.RECURSIVE


@pytest.mark.parametrize("truth", [10, 200])
def test_both_estimates_can_be_on_same_side_of_truth(truth: float) -> None:
    """Verify both estimates can be on same side of truth."""
    result = compute(
        [Row("a", direct=100), Row("b", direct=80), Row("p", ("a", "b"), full=True)]
    )["p"]
    assert not result.pessimistic <= truth <= result.optimistic


def test_affine_edge_coordinates_include_reward_and_discount() -> None:
    """Verify affine edge coordinates include reward and discount."""
    rows = [
        Row("a", direct=20),
        Row("b", exact=10),
        Row("p", ("a", "b"), direct=3, full=False),
        Row("r", ("p",), full=True),
    ]
    result = recursive_estimates(
        rows,
        node_id=lambda row: row.key,
        child_ids=lambda row: row.children,
        local_input=Row.facts,
        to_parent=lambda _parent, _child, value: StatisticalEstimate(
            2 + 0.5 * value.pessimistic, 2 + 0.5 * value.optimistic, value.source
        ),
    )
    assert pair(result["p"]) == (9.5, 12)
    assert pair(result["r"]) == (6.75, 8)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, True, "1", 10**400])
def test_invalid_supplied_scalars_fail_even_if_unused(bad: Any) -> None:
    """Verify invalid supplied scalars fail even if unused."""
    with pytest.raises(ReachableEvidenceError):
        StatisticalInput(direct=bad, exact=3)
    with pytest.raises(ReachableEvidenceError):
        StatisticalInput(exact=bad)
    with pytest.raises(ReachableEvidenceError):
        StatisticalEstimate(bad, 4, StatisticalSource.RECURSIVE)
    with pytest.raises(ReachableEvidenceError):
        StatisticalEstimate(0, bad, StatisticalSource.RECURSIVE)


@pytest.mark.parametrize(
    "rows",
    [
        [Row("missing_direct")],
        [Row("a", direct=1), Row("p", ("a",), direct=3)],
        [Row("a", direct=1), Row("p", ("a",), full=False)],
        [Row("terminal", direct=1, terminal=True)],
        [Row("a", direct=1), Row("p", ("a",), exact=2, terminal=True)],
        [Row("a", direct=1), Row("a", direct=2)],
        [Row("p", ("missing",), exact=5)],
        [Row("p", ("a",), full=True), Row("a", direct=1)],
        [Row("p", ("p",), exact=5)],
        [Row("a", ("b",), exact=5), Row("b", ("a",), exact=5)],
        [Row("", direct=1)],
        [Row(cast("str", 3), direct=1)],
        [Row("a", direct=1), Row("p", ("",), exact=5)],
    ],
)
def test_missing_or_inconsistent_graph_fails_closed(rows: list[Row]) -> None:
    """Verify missing or inconsistent graph fails closed."""
    with pytest.raises(ReachableEvidenceError):
        compute(rows)


@pytest.mark.parametrize("flag", [0, 1, "false", [], {}])
def test_flags_are_not_coerced(flag: Any) -> None:
    """Verify flags are not coerced."""
    with pytest.raises(ReachableEvidenceError):
        StatisticalInput(direct=1, fully_expanded=flag)
    with pytest.raises(ReachableEvidenceError):
        StatisticalInput(exact=1, terminal=flag)


def test_invalid_pair_and_child_are_rejected() -> None:
    """Verify invalid pair and child are rejected."""
    with pytest.raises(ReachableEvidenceError):
        reduce_statistical(cast("Any", {}), [])
    with pytest.raises(ReachableEvidenceError):
        StatisticalEstimate(10, 5, StatisticalSource.RECURSIVE)
    with pytest.raises(ReachableEvidenceError):
        StatisticalEstimate(1, 1, cast("StatisticalSource", "direct_seed"))
    for children in ([None], [1]):
        with pytest.raises(ReachableEvidenceError):
            reduce_statistical(StatisticalInput(exact=3), cast("Any", children))


@pytest.mark.parametrize(
    "source", [StatisticalSource.EXACT_INPUT, StatisticalSource.DIRECT_SEED]
)
def test_point_sources_require_equal_endpoints(source: StatisticalSource) -> None:
    """Verify point sources require equal endpoints."""
    with pytest.raises(ReachableEvidenceError, match="require equal endpoints"):
        StatisticalEstimate(80, 120, source)
    assert StatisticalEstimate(80, 80, source).source is source


@pytest.mark.parametrize(
    "source,replacement",
    [(a, b) for a in StatisticalSource for b in StatisticalSource if a is not b],
)
def test_coordinate_transform_cannot_relabel_source(
    source: StatisticalSource, replacement: StatisticalSource
) -> None:
    """Verify coordinate transform cannot relabel source."""
    rows = [Row("a", direct=1), Row("b", direct=1)]
    rows.append(
        Row(
            "child",
            ("a", "b") if source is StatisticalSource.RECURSIVE else (),
            direct=1,
            exact=1 if source is StatisticalSource.EXACT_INPUT else None,
            full=True,
        )
    )
    rows.append(Row("parent", ("child",), full=True))
    with pytest.raises(ReachableEvidenceError, match="preserve source provenance"):
        recursive_estimates(
            rows,
            node_id=lambda row: row.key,
            child_ids=lambda row: row.children,
            local_input=Row.facts,
            to_parent=lambda parent, key, child: (
                StatisticalEstimate(child.pessimistic, child.optimistic, replacement)
                if key == "child"
                else child
            ),
        )


def test_transform_result_is_checked_before_custom_reduction() -> None:
    """Verify transform result is checked before custom reduction."""

    def consume(
        local: StatisticalInput, children: Iterable[StatisticalEstimate]
    ) -> StatisticalEstimate:
        tuple(children)
        return StatisticalEstimate(1, 1, StatisticalSource.DIRECT_SEED)

    with pytest.raises(ReachableEvidenceError, match="coordinate transformation"):
        recursive_estimates(
            [Row("leaf", direct=1), Row("parent", ("leaf",), full=True)],
            node_id=lambda row: row.key,
            child_ids=lambda row: row.children,
            local_input=Row.facts,
            to_parent=lambda parent, key, child: cast("Any", None),
            reducer=consume,
        )


def test_transform_cannot_return_nonfinite_or_reverse_an_ordered_pair() -> None:
    """Verify transform cannot return nonfinite or reverse an ordered pair."""
    rows = [Row("a", direct=1), Row("b", direct=3)]
    rows += [Row("p", ("a", "b"), full=True), Row("r", ("p",), full=True)]
    for transform in (
        lambda p, c, v: StatisticalEstimate(-v.pessimistic, -v.optimistic, v.source),
        lambda p, c, v: StatisticalEstimate(v.pessimistic, math.inf, v.source),
    ):
        with pytest.raises(ReachableEvidenceError):
            recursive_estimates(
                rows,
                node_id=lambda row: row.key,
                child_ids=lambda row: row.children,
                local_input=Row.facts,
                to_parent=transform,
            )


def test_order_independence_large_values_and_cancellation() -> None:
    """Verify order independence large values and cancellation."""
    for values in ((1e308, 1e308, -1e308), (1e300, 1.0, -1e300)):
        expected = float(sum(map(Fraction, values)) / len(values))
        rows = [Row(str(i), direct=v) for i, v in enumerate(values)]
        for leaves in permutations(rows):
            for children in permutations(row.key for row in rows):
                result = compute([*leaves, Row("root", children, full=True)])["root"]
                assert result.pessimistic == expected
                assert result.optimistic == max(values)
    assert math.copysign(1, compute([Row("n", direct=-0.0)])["n"].pessimistic) == 1


def test_random_dags_against_independent_recursive_fraction_oracle() -> None:
    """Verify random dags against independent recursive fraction oracle."""
    rng = Random(4001)
    for _ in range(25):
        rows = []
        for i in range(15):
            children = (
                tuple(str(rng.randrange(i)) for _ in range(rng.randrange(4)))
                if i
                else ()
            )
            rows.append(
                Row(
                    str(i),
                    children,
                    rng.randrange(-100, 100),
                    full=bool(rng.randrange(2)),
                )
            )
        by_id = {row.key: row for row in rows}

        def oracle(
            key: str, lookup: dict[str, Row] = by_id
        ) -> tuple[Fraction, Fraction]:
            row = lookup[key]
            assert row.direct is not None
            direct = Fraction(row.direct)
            if not row.children:
                return direct, direct
            pairs = [oracle(child) for child in row.children]
            lower = sum(p[0] for p in pairs) / len(pairs)
            upper = max(p[1] for p in pairs)
            return lower, upper if row.full else max(direct, upper)

        result = compute(rows)
        for key, actual in result.items():
            expected = oracle(key)
            assert actual.pessimistic == pytest.approx(float(expected[0]))
            assert actual.optimistic == float(expected[1])


def test_deep_stream_does_not_recurse_and_does_not_retain_nodes() -> None:
    """Verify deep stream does not recurse and does not retain nodes."""
    leaf = Row("0", direct=7)
    reference = weakref.ref(leaf)

    def rows(initial: Row) -> Iterable[Row]:
        yield initial
        for i in range(1, 2500):
            yield Row(str(i), (str(i - 1),), full=True)

    result = compute(rows(leaf))
    del leaf
    gc.collect()
    assert reference() is None
    assert pair(result["2499"]) == (7, 7)
    with pytest.raises(TypeError):
        cast("Any", result)["0"] = None
    assert compute([]) == {}


def test_each_node_and_edge_extractor_is_consumed_once() -> None:
    """Verify each node and edge extractor is consumed once."""
    rows = [Row("leaf", direct=7), Row("root", ("leaf", "leaf"), full=True)]
    visits: list[str] = []
    edges: list[str] = []

    def facts(row: Row) -> StatisticalInput:
        visits.append(row.key)
        return row.facts()

    def children(row: Row) -> Iterable[str]:
        for key in row.children:
            edges.append(key)
            yield key

    result = recursive_estimates(
        iter(rows),
        node_id=lambda row: row.key,
        child_ids=children,
        local_input=facts,
    )
    assert pair(result["root"]) == (7, 7)
    assert visits == ["leaf", "root"]
    assert edges == ["leaf", "leaf"]


def test_snapshot_requires_explicit_consumer_opening_information() -> None:
    """Verify snapshot requires explicit consumer opening information."""
    leaf = TrainingNodeSnapshot(
        "leaf", ("root",), (), 1, None, 80, None, 80, "direct_self", None, False, False
    )
    root = TrainingNodeSnapshot(
        "root", (), ("leaf",), 0, None, 130, 80, 130, "direct_self", 80, False, False
    )
    snapshot = TrainingTreeSnapshot("root", (root, leaf))

    def run(opening: Mapping[str, bool]) -> Mapping[str, StatisticalEstimate]:
        return recursive_estimates(
            snapshot_nodes_bottom_up(snapshot),
            node_id=lambda n: n.node_id,
            child_ids=lambda n: n.child_ids,
            local_input=lambda n: StatisticalInput(
                direct=n.direct_value_scalar, fully_expanded=opening.get(n.node_id)
            ),
        )

    with pytest.raises(ReachableEvidenceError, match="opening completeness"):
        run({})
    assert pair(run({"root": False})["root"]) == (80, 130)
    assert pair(run({"root": True})["root"]) == (80, 80)
    assert root.target_value_scalar == 80


class ForbiddenState:
    """Fail if statistical propagation tries to materialize a state."""

    def get(self) -> Any:
        """Reject accidental state materialization during metadata-only reduction."""
        error_message = "Statistical propagation must not materialize states"
        raise AssertionError(error_message)


def test_live_metadata_read_only_preserves_search_and_existing_evidence() -> None:
    """Verify live metadata read only preserves search and existing evidence."""
    nodes = []
    for i, value in enumerate((130, 100, 80)):
        structural = TreeNode[AlgorithmNode[Any], Any](
            id_=i,
            tree_depth_=0 if i == 0 else 1,
            state_handle_=ForbiddenState(),
            parent_nodes_=None,
        )
        evaluation = NodeMaxEvaluation(
            tree_node=structural,
            direct_value=Value(
                value, Certainty.FORCED if i == 2 else Certainty.ESTIMATE
            ),
        )
        nodes.append(AlgorithmNode(structural, evaluation, None, None))
    root, a, b = nodes
    root.set_child_for_branch(1, a)
    root.set_child_for_branch(2, b)
    root.set_child_for_branch(3, None)
    root.set_unopened_branches((3,))
    a.add_parent(1, root)
    b.add_parent(2, root)
    ordered = [a, b, root]

    def direct(node: AlgorithmNode[Any]) -> float:
        value = node.tree_evaluation.direct_value
        assert value is not None
        return value.score

    def exact(node: AlgorithmNode[Any]) -> float | None:
        value = node.tree_evaluation.direct_value
        assert value is not None
        return value.score if value.certainty is Certainty.FORCED else None

    def fingerprint() -> str:
        return repr(
            [
                (
                    n.tree_evaluation.direct_value,
                    n.tree_evaluation.tree_value,
                    n.tree_evaluation.decision_ordering_,
                    n.tree_evaluation.pv_state_,
                    tuple(
                        (key, child.id if child is not None else None)
                        for key, child in n.iter_child_links()
                    ),
                    n.all_branches_generated,
                    n.tree_node.non_opened_branches_,
                )
                for n in nodes
            ]
        )

    before = fingerprint()
    evidence = best_reachable(
        ordered,
        node_id=lambda n: str(n.id),
        child_ids=live_child_ids,
        local_value=exact,
        order=ObservationOrder.MAX,
    )
    result = recursive_estimates(
        ordered,
        node_id=lambda n: str(n.id),
        child_ids=live_child_ids,
        local_input=lambda n: StatisticalInput(
            direct(n), exact=exact(n), fully_expanded=n.all_branches_generated
        ),
    )
    assert pair(result["0"]) == (90, 130)
    assert fingerprint() == before
    assert evidence == best_reachable(
        ordered,
        node_id=lambda n: str(n.id),
        child_ids=live_child_ids,
        local_value=exact,
        order=ObservationOrder.MAX,
    )
    assert root.tree_evaluation.direct_value == Value(130, Certainty.ESTIMATE)


def test_runtime_annotations_resolve() -> None:
    """Verify runtime annotations resolve."""
    for target in (
        StatisticalInput,
        StatisticalEstimate,
        recursive_estimates,
        reduce_statistical,
    ):
        assert get_type_hints(target)
