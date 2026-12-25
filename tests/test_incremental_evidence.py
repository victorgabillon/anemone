"""Incremental/batch/oracle parity and native runtime lifecycle regressions."""

import gc
import weakref
from typing import TYPE_CHECKING, Any, get_type_hints

import pytest
from valanga.evaluations import Certainty, Value

from anemone.evidence import (
    ObservationOrder,
    ReachableEvidenceError,
    ReachableEvidencePropagator,
    ReachableObservation,
    best_reachable,
    live_child_ids,
    live_nodes_bottom_up,
    live_terminal_score,
)
from anemone.prepared_evaluator import RuntimeInvalidated
from anemone.tree_exploration import TreeExploration
from anemone.tree_manager.tree_expander import TreeExpansion, TreeExpansions
from tests.test_reachable_evidence import (
    _connect,
    _node,
    _propagate_search_values,
    _search_facts,
    _terminal,
    _tree,
)

if TYPE_CHECKING:
    from pathlib import Path


def shell(nodes: list[Any]) -> Any:
    """Use a native runtime shell for metadata-only expansion-log fixtures."""
    search = object.__new__(TreeExploration)
    search.tree = _tree(nodes)
    search.tree.nodes_count = len(nodes)
    search.tree.branch_count = sum(n.child_link_count() for n in nodes)
    search.latest_tree_expansions = TreeExpansions()
    search._prepared_evaluator_invalidated = False
    return search


def wave(search: Any, edges: list[tuple[Any, Any, bool]]) -> None:
    """Apply authentic structural links/counts and a native creation/connection log."""
    log = TreeExpansions()
    for parent, child, creation in edges:
        _connect(parent, child)
        search.tree.branch_count += 1
        if creation:
            search.tree.nodes_count += 1
            search.tree.descendants.descendants_at_tree_depth.setdefault(
                child.tree_depth, {}
            )[str(child.id)] = child
        log.record(TreeExpansion(child, parent, None, creation, child.id))
    search.latest_tree_expansions = log


def parity(
    search: Any, evidence: Any, order: Any, local: Any = live_terminal_score
) -> None:
    """Check every node against batch and independent transitive reachability."""
    nodes = list(live_nodes_bottom_up(search.tree))
    before = _search_facts(nodes)
    batch = best_reachable(
        nodes,
        node_id=lambda n: str(n.id),
        child_ids=live_child_ids,
        local_value=local,
        order=order,
    )
    for node in nodes:
        pending, seen, values = [node], set(), []
        while pending:
            child = pending.pop()
            if child.id in seen:
                continue
            seen.add(child.id)
            score = local(child)
            if score is not None:
                values.append((score, str(child.id)))
            pending.extend(child.iter_child_nodes())
        expected = None
        if values:
            score = (max if order is ObservationOrder.MAX else min)(
                v for v, _ in values
            )
            expected = ReachableObservation(
                score, min(k for v, k in values if v == score)
            )
        assert evidence.for_node(node) == batch[str(node.id)] == expected
    assert _search_facts(nodes) == before


@pytest.mark.parametrize("order", list(ObservationOrder))
def test_every_wave_diamond_connection_only_ties_and_multiple_depths(
    order: Any,
) -> None:
    """Verify every wave diamond connection only ties and multiple depths."""
    root = _node(0, 0, Value(90.0, Certainty.ESTIMATE))
    search = shell([root])
    evidence = ReachableEvidencePropagator(search, order=order)
    parity(search, evidence, order)
    left, right = [_node(i, 1, Value(0.0, Certainty.ESTIMATE)) for i in (1, 2)]
    leaf = _node(30, 2, _terminal(75))
    wave(search, [(root, left, True), (root, right, True), (left, leaf, True)])
    with pytest.raises(ReachableEvidenceError, match="Unconsumed"):
        evidence.for_node(root)
    evidence.update()
    parity(search, evidence, order)
    wave(search, [(right, leaf, False)])
    assert evidence.update().created == 0
    assert evidence.for_node(right) == ReachableObservation(75, "30")
    parity(search, evidence, order)
    # Equal score, lexicographically better witness must propagate.
    tied = _node(10, 2, _terminal(75))
    wave(search, [(right, tied, True)])
    evidence.update()
    assert evidence.for_node(root) == ReachableObservation(75, "10")
    parity(search, evidence, order)
    improved = _node(40, 2, _terminal(80 if order is ObservationOrder.MAX else 65))
    wave(search, [(left, improved, True), (right, improved, False)])
    evidence.update()
    parity(search, evidence, order)


def test_masked_terminal_wave_ignores_unchanged_value_and_pv() -> None:
    """Verify masked terminal wave ignores unchanged value and pv."""
    root, optimistic, branch = [
        _node(i, depth, Value(score, Certainty.ESTIMATE))
        for i, depth, score in [(0, 0, 0), (1, 1, 90), (2, 1, 0)]
    ]
    terminal = _node(3, 2, _terminal(75))
    _connect(root, optimistic)
    _connect(root, branch)
    _connect(branch, terminal)
    nodes = [root, optimistic, branch, terminal]
    _propagate_search_values(nodes, [terminal])
    search = shell(nodes)
    evidence = ReachableEvidencePropagator(search, order=ObservationOrder.MAX)
    previous = (
        root.tree_evaluation.effective_value,
        repr(root.tree_evaluation.pv_state_),
    )
    newer = _node(4, 2, _terminal(80))
    wave(search, [(branch, newer, True)])
    nodes.append(newer)
    _propagate_search_values(nodes, [newer])
    assert (
        root.tree_evaluation.effective_value,
        repr(root.tree_evaluation.pv_state_),
    ) == previous
    evidence.update()
    assert evidence.for_node(root) == ReachableObservation(80, "4")
    parity(search, evidence, ObservationOrder.MAX)


@pytest.mark.parametrize("order", list(ObservationOrder))
def test_generic_local_observations_can_be_removed_or_worsened_explicitly(
    order: Any,
) -> None:
    """Verify generic local observations can be removed or worsened explicitly."""
    root, child = [_node(i, i, Value(0.0, Certainty.ESTIMATE)) for i in range(2)]
    _connect(root, child)
    search = shell([root, child])
    facts = {0: 12.0, 1: 40.0}

    def local(node: Any) -> float | None:
        return facts.get(node.id)

    evidence = ReachableEvidencePropagator(search, order=order, local_value=local)
    for new in (8.0, -2.0, None):
        if new is None:
            facts.pop(1)
        else:
            facts[1] = new
        evidence.update(local_changes=[child])
        parity(search, evidence, order, local)


@pytest.mark.parametrize(
    "value", [_terminal(0), Value(12, Certainty.FORCED), Value(0, Certainty.ESTIMATE)]
)
def test_root_and_absent_evidence(value: Any) -> None:
    """Verify root and absent evidence."""
    root = _node(0, 0, value)
    search = shell([root])
    evidence = ReachableEvidencePropagator(search, order=ObservationOrder.MAX)
    parity(search, evidence, ObservationOrder.MAX)
    assert evidence.update().recomputed == 0


def test_no_observation_stops_before_grandparent() -> None:
    """Verify no observation stops before grandparent."""
    root, parent = [_node(i, i, Value(0, Certainty.ESTIMATE)) for i in range(2)]
    _connect(root, parent)
    search = shell([root, parent])
    evidence = ReachableEvidencePropagator(search, order=ObservationOrder.MAX)
    child = _node(2, 2, Value(90, Certainty.ESTIMATE))
    wave(search, [(parent, child, True)])
    work = evidence.update()
    assert (work.created, work.recomputed, work.changed, work.ancestors) == (1, 2, 0, 1)


def test_two_independent_quantities_share_one_native_expansion() -> None:
    """Verify two independent quantities share one native expansion."""
    root = _node(0, 0, Value(0, Certainty.ESTIMATE))
    search = shell([root])
    terminal = ReachableEvidencePropagator(search, order=ObservationOrder.MAX)

    def local(node: Any) -> float:
        return float(-node.tree_depth)

    other = ReachableEvidencePropagator(
        search, order=ObservationOrder.MIN, local_value=local
    )
    child = _node(1, 1, _terminal(8))
    wave(search, [(root, child, True)])
    terminal.update()
    other.update()
    parity(search, terminal, ObservationOrder.MAX)
    parity(search, other, ObservationOrder.MIN, local)
    assert terminal.for_node(root) == ReachableObservation(8, "1")
    assert other.for_node(root) == ReachableObservation(-1, "1")


@pytest.mark.parametrize(
    "problem", ["skipped-wave", "reused-id", "nan", "cycle", "missing-parent"]
)
def test_invalid_update_refuses_all_subsequent_reads(problem: str) -> None:
    """Verify invalid update refuses all subsequent reads."""
    root = _node(0, 0, Value(0, Certainty.ESTIMATE))
    search = shell([root])
    evidence = ReachableEvidencePropagator(search, order=ObservationOrder.MAX)
    first = _node(1, 1, Value(0, Certainty.ESTIMATE))
    wave(search, [(root, first, True)])
    if problem == "skipped-wave":
        wave(search, [(first, _node(2, 2, _terminal(1)), True)])
    elif problem == "reused-id":
        first.tree_node.id_ = 0
    elif problem == "nan":
        first.tree_evaluation.direct_value = _terminal(float("nan"))
    elif problem == "cycle":
        first.tree_node.tree_depth_ = 0
    else:
        first.tree_node.parent_nodes_ = None
    with pytest.raises(ValueError):
        evidence.update()
    with pytest.raises(ReachableEvidenceError, match="failed"):
        evidence.for_node(root)


def test_runtime_identity_rollback_and_invalid_installation() -> None:
    """Verify runtime identity rollback and invalid installation."""
    root = _node(0, 0, _terminal(1))
    search = shell([root])
    evidence = ReachableEvidencePropagator(search, order=ObservationOrder.MAX)
    search._prepared_evaluator_invalidated = True
    with pytest.raises(RuntimeInvalidated):
        evidence.for_node(root)
    # A different valid runtime exercises rollback without resetting invalidation.
    search = shell([root])
    evidence = ReachableEvidencePropagator(search, order=ObservationOrder.MAX)
    search.tree = _tree([_node(0, 0, _terminal(2))])
    with pytest.raises(ReachableEvidenceError, match="replaced tree"):
        evidence.for_node(root)
    fresh = ReachableEvidencePropagator(search, order=ObservationOrder.MAX)
    assert fresh.for_node(search.tree.root_node) == ReachableObservation(2, "0")
    with pytest.raises(ReachableEvidenceError, match="replaced evidence node"):
        fresh.for_node(root)


def test_propagator_does_not_keep_runtime_or_nodes_alive() -> None:
    """Verify propagator does not keep runtime or nodes alive."""
    root = _node(0, 0, _terminal(1))
    search = shell([root])
    evidence = ReachableEvidencePropagator(search, order=ObservationOrder.MAX)
    owner_ref, node_ref = weakref.ref(search), weakref.ref(root)
    del search, root
    gc.collect()
    assert owner_ref() is node_ref() is None
    with pytest.raises(ReachableEvidenceError, match="expired"):
        evidence.update()


def test_step_failure_invalidates_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify step failure invalidates evidence."""
    root = _node(0, 0, Value(0, Certainty.ESTIMATE))
    search = shell([root])
    evidence = ReachableEvidencePropagator(search, order=ObservationOrder.MAX)

    def broken() -> None:
        error_message = "interrupted expansion"
        raise RuntimeError(error_message)

    monkeypatch.setattr(search, "step", broken)
    with pytest.raises(RuntimeError, match="interrupted"):
        evidence.step()
    with pytest.raises(ReachableEvidenceError, match="failed"):
        evidence.for_node(root)


def test_fixed_budget_real_search_and_cold_restore_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify fixed budget real search and cold restore parity."""
    from anemone.checkpoints import (
        build_search_checkpoint_payload,
        checkpoint_payload_to_jsonable,
        load_search_from_checkpoint_payload,
    )
    from anemone.checkpoints.state_handles import CheckpointBackedStateHandle
    from anemone.node_evaluation.tree.single_agent.factory import (
        NodeMaxEvaluationFactory,
    )
    from tests.fake_yaml_game import FakeYamlDynamics
    from tests.scientific_refresh_helpers import Evaluator, runtime, snapshot
    from tests.test_checkpoint_load import (
        _ConcreteFakeYamlState,
        _FakeIncrementalStateCheckpointCodec,
    )
    from tests.test_refresh_scopes import _build_args

    graph = {0: [1, 2], 1: [3, 4], 2: [4, 5], 3: [], 4: [7], 5: [8], 7: [], 8: []}
    values = {i: float(i) for i in graph}
    control, enabled = runtime(graph, values), runtime(graph, values)
    evidence = ReachableEvidencePropagator(enabled, order=ObservationOrder.MAX)
    codec = _FakeIncrementalStateCheckpointCodec(graph)

    def payload(search: Any) -> Any:
        return build_search_checkpoint_payload(search, state_codec=codec)

    for iteration in range(3):
        left, right = control.step(), evidence.step()
        assert (left.selected_node_id, left.nodes_added) == (
            right.selected_node_id,
            right.nodes_added,
        )
        assert snapshot(control) == snapshot(enabled)
        assert checkpoint_payload_to_jsonable(
            payload(control)
        ) == checkpoint_payload_to_jsonable(payload(enabled))
        parity(enabled, evidence, ObservationOrder.MAX)
        if iteration == 1:
            for search in (control, enabled):
                search.set_evaluator(Evaluator({i: float(100 + i) for i in graph}))
                search.reevaluate_nodes(list(live_nodes_bottom_up(search.tree)))
            parity(enabled, evidence, ObservationOrder.MAX)
    parity(enabled, evidence, ObservationOrder.MAX)
    restored = load_search_from_checkpoint_payload(
        payload(enabled),
        state_codec=codec,
        dynamics=FakeYamlDynamics(),
        args=_build_args(),
        state_type=_ConcreteFakeYamlState,
        master_state_value_evaluator=Evaluator(values),
        node_tree_evaluation_factory=NodeMaxEvaluationFactory(),
    )

    def forbid_state(_handle: Any) -> Any:
        error_message = "Evidence reconstructed a checkpoint position"
        raise AssertionError(error_message)

    with monkeypatch.context() as patch:
        patch.setattr(CheckpointBackedStateHandle, "get", forbid_state)
        rebuilt = ReachableEvidencePropagator(restored, order=ObservationOrder.MAX)
        parity(restored, rebuilt, ObservationOrder.MAX)
    assert checkpoint_payload_to_jsonable(
        payload(restored)
    ) == checkpoint_payload_to_jsonable(payload(enabled))


def test_native_prepared_install_keeps_evidence_and_scientific_contents() -> None:
    """Verify native prepared install keeps evidence and scientific contents."""
    from anemone.checkpoints import build_search_checkpoint_payload
    from tests.test_prepared_evaluator import Codec, native_bytes, prepared_case, stage

    source, prepared, candidate, owner = prepared_case(None)
    evidence = ReachableEvidencePropagator(owner, order=ObservationOrder.MAX)
    nodes = list(live_nodes_bottom_up(owner.tree))
    before = {n.id: evidence.for_node(n) for n in nodes}
    evaluations = [n.tree_evaluation for n in nodes]
    stage(source, prepared, candidate, owner).install()
    assert all(
        n.tree_evaluation is not old for n, old in zip(nodes, evaluations, strict=True)
    )
    assert {n.id: evidence.for_node(n) for n in nodes} == before
    parity(owner, evidence, ObservationOrder.MAX)
    original = native_bytes(owner)
    evidence.step()
    assert native_bytes(owner) != original
    parity(owner, evidence, ObservationOrder.MAX)
    assert build_search_checkpoint_payload(owner, state_codec=Codec())


def test_public_incremental_annotations_resolve() -> None:
    """Verify public incremental annotations resolve."""
    for method in (
        ReachableEvidencePropagator.__init__,
        ReachableEvidencePropagator.for_node,
        ReachableEvidencePropagator.update,
        ReachableEvidencePropagator.step,
    ):
        assert get_type_hints(method)


@pytest.mark.parametrize("layout", ["split", "node_records"])
def test_nonempty_terminal_evidence_survives_prepared_install(
    tmp_path: Path, layout: str
) -> None:
    """Verify nonempty terminal evidence survives prepared install."""
    from anemone.checkpoints import (
        load_search_from_sharded_checkpoint,
        load_sharded_search_checkpoint,
        write_sharded_search_checkpoint,
    )
    from anemone.node_evaluation.tree.single_agent.factory import (
        NodeMaxEvaluationFactory,
    )
    from anemone.prepared_evaluator import (
        prepare_evaluator_context,
        stage_evaluator_context,
    )
    from anemone.prepared_evaluator.native import fingerprint
    from tests.test_checkpoint_materialize import read_limits
    from tests.test_prepared_evaluator import IDENTITY, args, limits
    from tests.test_prepared_evaluator_generic import (
        CounterCodec,
        CounterDynamics,
        CounterEvaluator,
        CounterState,
        fixture,
        freeze,
    )

    _, payload = fixture(None, depth=6)
    # Freeze and restore the same persisted records. CounterCodec's in-memory
    # summary uses a different mapping order from canonical JSON; native exact
    # fingerprints retain that order. Do not mix the pre-write payload with the
    # frozen post-write source or bypass the installation admission check.
    write_sharded_search_checkpoint(
        payload, tmp_path, layout=layout, node_count_per_shard=3, encoder="stdlib"
    )
    source = freeze(
        load_sharded_search_checkpoint(tmp_path, limits=read_limits()), None
    )
    owner = load_search_from_sharded_checkpoint(
        tmp_path,
        state_codec=CounterCodec(),
        dynamics=CounterDynamics(),
        args=args(None),
        state_type=CounterState,
        master_state_value_evaluator=CounterEvaluator(),
        node_tree_evaluation_factory=NodeMaxEvaluationFactory(),
    )

    def owner_stamp() -> str:
        return fingerprint(
            owner.tree,
            owner.node_selector.base,
            owner.latest_tree_expansions,
            owner.evaluator_version,
            None,
        )

    # Establish eligibility before evidence exists, then prove observation has
    # not changed the source/selector/RNG identity used by prepared installation.
    assert owner_stamp() == source.native_fingerprint
    evidence = ReachableEvidencePropagator(owner, order=ObservationOrder.MAX)
    before = evidence.for_node(owner.tree.root_node)
    assert before is not None
    assert owner_stamp() == source.native_fingerprint
    candidate = CounterEvaluator(True)
    prepared = prepare_evaluator_context(
        source, evaluator=candidate, evaluation_identity=IDENTITY, limits=limits()
    )
    assert prepared.skipped_terminal_count > 0
    stage_evaluator_context(
        owner,
        current_source=source,
        prepared=prepared,
        evaluator=candidate,
        evaluation_identity=IDENTITY,
        limits=limits(),
    ).install()
    assert evidence.for_node(owner.tree.root_node) == before
    parity(owner, evidence, ObservationOrder.MAX)
