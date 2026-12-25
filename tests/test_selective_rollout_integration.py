"""Selective allocation through real Linoo, nodes, evaluation and checkpoint IO."""

from __future__ import annotations

from dataclasses import replace
from random import Random
from typing import Any

import pytest
from valanga import Color

from anemone import create_search_with_tree_eval_factory
from anemone.checkpoints import (
    CheckpointRestoreError,
    ShardedCheckpointManifestError,
    build_search_checkpoint_payload,
    checkpoint_payload_to_jsonable,
    load_checkpoint_json_payload,
    load_search_from_checkpoint_payload,
    load_search_from_sharded_checkpoint,
    load_sharded_search_checkpoint,
    write_checkpoint_json_payload,
    write_sharded_search_checkpoint,
)
from anemone.node_evaluation.direct import scale_nonterminal_score
from anemone.node_evaluation.tree.single_agent.factory import NodeMaxEvaluationFactory
from anemone.rollouts import (
    FirstLegalPreferOpenableActionSelector,
    RandomOpenableActionSelector,
    RolloutAllocationConfig,
    RolloutStopReason,
    ZipfRolloutAllocator,
)
from anemone.tree_manager import (
    OpeningExpansionConfig,
    OpeningExpansionKind,
    RolloutActionSelectorKind,
    RolloutExpansionConfig,
)
from tests.fake_yaml_game import FakeYamlDynamics, MasterStateValueEvaluatorFromYaml
from tests.test_checkpoint_load import (
    _build_linoo_args,
    _ConcreteFakeYamlState,
    _FakeIncrementalStateCheckpointCodec,
)
from tests.test_checkpoint_rollout_rng import _decode_json

_GRAPH = {
    0: list(range(1, 21)),
    **{i: [i + 20, i + 40] for i in range(1, 21)},
    **{i: [] for i in range(21, 61)},
}
# The best root action (19 -> state 20) remains unallocated by injected policies.
_VALUES = {i: (500.0 if i == 20 else float(i)) for i in _GRAPH}
_RECOVERY_PATHS = ("typed", "json", "sharded", "split", "streaming", "streaming_split")


def _args() -> Any:
    args = _build_linoo_args()
    args.stopping_criterion.tree_branch_limit = 100
    args.opening_expansion = OpeningExpansionConfig(
        kind=OpeningExpansionKind.ROLLOUT,
        rollout=RolloutExpansionConfig(
            max_extra_steps=1,
            action_selector_kind=RolloutActionSelectorKind.RANDOM_OPENABLE,
            random_seed=61,
            allocation=RolloutAllocationConfig(count=2, random_seed=19),
        ),
    )
    return args


def _kwargs(args: Any) -> dict[str, Any]:
    return dict(
        state_type=_ConcreteFakeYamlState,
        dynamics=FakeYamlDynamics(),
        args=args,
        random_generator=Random(17),
        state_representation_factory=None,
        node_tree_evaluation_factory=NodeMaxEvaluationFactory(),
    )


def _runtime(args: Any, **overrides: Any) -> Any:
    return create_search_with_tree_eval_factory(
        starting_state=_ConcreteFakeYamlState(0, _GRAPH, Color.WHITE),
        master_state_evaluator=MasterStateValueEvaluatorFromYaml(_VALUES),
        **_kwargs(args),
        **overrides,
    )


def _payload(runtime: Any) -> Any:
    return build_search_checkpoint_payload(
        runtime, state_codec=_FakeIncrementalStateCheckpointCodec(_GRAPH)
    )


def _restore(
    payload: Any, args: Any, path: str, directory: Any, **overrides: Any
) -> Any:
    kwargs = dict(
        **_kwargs(args),
        **overrides,
        state_codec=_FakeIncrementalStateCheckpointCodec(_GRAPH),
        master_state_value_evaluator=MasterStateValueEvaluatorFromYaml(_VALUES),
        state_cache_capacity=0,
    )
    if path == "json":
        filename = directory / "checkpoint.json"
        write_checkpoint_json_payload(payload, filename)
        raw, _ = load_checkpoint_json_payload(filename)
        payload = _decode_json(raw)
    elif path != "typed":
        write_sharded_search_checkpoint(
            payload,
            directory,
            layout="split" if path in {"split", "streaming_split"} else "node_records",
            node_count_per_shard=7,
            encoding="jsonl",
        )
        if path.startswith("streaming"):
            return load_search_from_sharded_checkpoint(directory, **kwargs)
        payload = load_sharded_search_checkpoint(directory)
    return load_search_from_checkpoint_payload(payload, **kwargs)


def test_twenty_initial_children_two_continuations_all_evaluated_and_backed_up(
    monkeypatch: Any,
) -> None:
    """Verify twenty initial children two continuations all evaluated and backed up."""
    phases: list[str] = []
    contexts: list[Any] = []

    def allocate(context: Any, rng: Random) -> tuple[int, ...]:
        phases.append("allocate")
        contexts.append(context)
        assert len(context.candidate_actions) == 20
        assert context.parent_node.all_branches_generated
        for _, child in context.parent_node.iter_child_links():
            assert child.tree_evaluation.direct_value is None
        return (0, 1)

    continuation = RandomOpenableActionSelector(Random(37))
    runtime = _runtime(
        _args(), rollout_allocator=allocate, rollout_action_selector=continuation
    )
    manager_type = type(runtime.tree_manager)
    for name in (
        "evaluate_expansions",
        "update_backward",
        "refresh_exploration_indices",
    ):
        original = getattr(manager_type, name)

        def record(
            self: Any,
            *args: Any,
            _name: str = name,
            _original: Any = original,
            **kwargs: Any,
        ) -> Any:
            phases.append(_name)
            if _name in {"evaluate_expansions", "update_backward"}:
                batch = args[0] if args else kwargs["tree_expansions"]
                assert len(list(batch)) == 22
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(manager_type, name, record)
    runtime.step()
    report = runtime.tree_manager.latest_rollout_report
    root = runtime.tree.root_node
    assert phases == [
        "allocate",
        "evaluate_expansions",
        "update_backward",
        "refresh_exploration_indices",
    ]
    assert len(contexts) == 1
    assert (
        runtime.tree_manager.opening_expansion_executor.rollout_action_selector
        is continuation
    )
    assert (report.initial_edge_count, report.path_count, report.extra_edge_count) == (
        20,
        2,
        2,
    )
    assert root.all_branches_generated and root.unopened_branch_count() == 0
    assert len(list(root.iter_child_links())) == 20
    assert (
        sum(
            bool(list(child.iter_child_links())) for _, child in root.iter_child_links()
        )
        == 2
    )
    for expansion in runtime.latest_tree_expansions:
        assert expansion.child_node.tree_evaluation.direct_value is not None
    assert root.tree_evaluation.best_branch() == 19
    unallocated = dict(root.iter_child_links())[19]
    assert 19 not in report.allocation_reports[0].selected_actions
    # Nonterminal predictions retain Anemone's existing depth scaling. Check
    # exact propagation of this unallocated child's value through the full batch.
    direct_value = unallocated.tree_evaluation.direct_value
    assert direct_value is not None
    assert direct_value.score == scale_nonterminal_score(500.0, 1)
    assert root.tree_evaluation.get_value().score == direct_value.score
    assert all(
        path.stop_reason == RolloutStopReason.TERMINAL for path in report.path_reports
    )
    assert all(path.end_is_terminal for path in report.path_reports)
    # Evidence is captured before evaluation; this fake evaluator never certifies.
    assert all(path.end_is_exact is False for path in report.path_reports)


@pytest.mark.parametrize("path", _RECOVERY_PATHS)
@pytest.mark.parametrize("allocation", ["uniform", "zipf_distinct", "zipf_tied"])
def test_checkpoint_continuation_and_eviction(
    tmp_path: Any, path: str, allocation: str
) -> None:
    """Verify checkpoint continuation and eviction."""
    args = _args()
    allocator = ZipfRolloutAllocator(
        lambda context: {
            action: (0.0 if allocation == "zipf_tied" else -float(action))
            for action in context.candidate_actions
        }
    )
    overrides = {"rollout_allocator": allocator} if allocation != "uniform" else {}
    live = _runtime(args, **overrides)
    live.step()
    payload = _payload(live)
    assert payload.allocation_rng_state is not None
    assert payload.allocation_rng_state != payload.rollout_rng_state
    restored = _restore(payload, args, path, tmp_path, **overrides)
    # A zero-capacity decoded-state cache forces repeated lazy rematerialization.
    assert restored.tree.root_node.state.tag == restored.tree.root_node.state.tag
    assert checkpoint_payload_to_jsonable(
        _payload(restored)
    ) == checkpoint_payload_to_jsonable(_payload(live))
    for _ in range(3):
        assert restored.step().selected_node_id == live.step().selected_node_id
        assert (
            restored.tree_manager.latest_rollout_report
            == live.tree_manager.latest_rollout_report
        )
        assert checkpoint_payload_to_jsonable(
            _payload(restored)
        ) == checkpoint_payload_to_jsonable(_payload(live))


@pytest.mark.parametrize("path", _RECOVERY_PATHS)
@pytest.mark.parametrize("remove_state", [False, True])
def test_allocation_rng_configuration_mismatch_is_refused(
    tmp_path: Any, path: str, remove_state: bool
) -> None:
    """Verify allocation rng configuration mismatch is refused."""
    args = _args()
    payload = _payload(_runtime(args))
    if remove_state:
        payload.allocation_rng_state = None
    else:
        args.opening_expansion = replace(
            args.opening_expansion,
            rollout=replace(args.opening_expansion.rollout, allocation=None),
        )
    with pytest.raises(ValueError, match="allocation RNG/configuration mismatch"):
        _restore(payload, args, path, tmp_path)


@pytest.mark.parametrize("path", _RECOVERY_PATHS)
@pytest.mark.parametrize("injected", [False, True])
@pytest.mark.parametrize("omit_key", [False, True])
def test_missing_selective_continuation_rng_is_rejected(
    tmp_path: Any, monkeypatch: Any, path: str, injected: bool, omit_key: bool
) -> None:
    """Verify missing selective continuation rng is rejected."""
    import anemone.checkpoints.sharded_encode as sharded_encode

    args = _args()
    overrides = {}
    if injected:
        # Inspect the actual override even when configuration names a deterministic
        # built-in selector; recovery must not depend solely on that enum.
        args.opening_expansion = replace(
            args.opening_expansion,
            rollout=replace(
                args.opening_expansion.rollout,
                action_selector_kind=RolloutActionSelectorKind.FIRST_OPENABLE,
            ),
        )
        overrides["rollout_action_selector"] = RandomOpenableActionSelector(Random(71))
    live = _runtime(args, **overrides)
    live.step()
    payload = _payload(live)
    assert payload.rollout_rng_state is not None
    assert payload.allocation_rng_state is not None
    payload.rollout_rng_state = None
    if omit_key and path == "json":
        payload = checkpoint_payload_to_jsonable(payload)
        del payload["rollout_rng_state"]
    elif omit_key and path != "typed":
        write = sharded_encode._write_json_shard

        def omit_continuation_state(data: Any, **kwargs: Any) -> Any:
            if kwargs.get("kind") == "metadata":
                data = {k: v for k, v in data.items() if k != "rollout_rng_state"}
            return write(data, **kwargs)

        monkeypatch.setattr(
            sharded_encode, "_write_json_shard", omit_continuation_state
        )
    if injected:
        selector = RandomOpenableActionSelector(Random(999))
        overrides["rollout_action_selector"] = selector
        before = selector.random_generator.getstate()
    expected_error: type[ValueError] = CheckpointRestoreError
    expected_message = "missing continuation RNG state"
    if omit_key and path == "split":
        # Materialized split loading requires complete metadata before runtime
        # restoration. Preserve that earlier rejection of an absent stored key.
        expected_error = ShardedCheckpointManifestError
        expected_message = "incomplete_split_metadata"
    with pytest.raises(expected_error, match=expected_message):
        _restore(payload, args, path, tmp_path, **overrides)
    if injected:
        assert selector.random_generator.getstate() == before


@pytest.mark.parametrize("path", _RECOVERY_PATHS)
@pytest.mark.parametrize("injected", [False, True])
def test_selective_deterministic_continuation_needs_no_rng(
    tmp_path: Any, path: str, injected: bool
) -> None:
    """Verify selective deterministic continuation needs no rng."""
    args = _args()
    overrides = {}
    if injected:
        # A deterministic override is valid despite a stochastic config default.
        overrides["rollout_action_selector"] = FirstLegalPreferOpenableActionSelector()
    else:
        args.opening_expansion = replace(
            args.opening_expansion,
            rollout=replace(
                args.opening_expansion.rollout,
                action_selector_kind=RolloutActionSelectorKind.FIRST_OPENABLE,
            ),
        )
    live = _runtime(args, **overrides)
    live.step()
    payload = _payload(live)
    assert payload.rollout_rng_state is None
    assert payload.allocation_rng_state is not None
    restored = _restore(payload, args, path, tmp_path, **overrides)
    for _ in range(3):
        assert restored.step().selected_node_id == live.step().selected_node_id
        assert (
            restored.tree_manager.latest_rollout_report
            == live.tree_manager.latest_rollout_report
        )
        assert checkpoint_payload_to_jsonable(
            _payload(restored)
        ) == checkpoint_payload_to_jsonable(_payload(live))


def test_injected_allocator_requires_opt_in() -> None:
    """Verify injected allocator requires opt in."""
    args = _args()
    args.opening_expansion = replace(
        args.opening_expansion,
        rollout=replace(args.opening_expansion.rollout, allocation=None),
    )
    with pytest.raises(ValueError, match="opt-in"):
        _runtime(args, rollout_allocator=lambda context, rng: ())


def test_debug_wrapper_preserves_report_and_allocation_rng() -> None:
    """Verify debug wrapper preserves report and allocation rng."""
    from anemone.debug.observable.observable_tree_manager import (
        ObservableAlgorithmNodeTreeManager,
    )

    runtime = _runtime(_args())
    manager = runtime.tree_manager
    runtime.tree_manager = ObservableAlgorithmNodeTreeManager(manager)
    runtime.step()
    assert runtime.tree_manager.latest_rollout_report is manager.latest_rollout_report
    payload = _payload(runtime)
    assert (
        payload.allocation_rng_state
        == manager.opening_expansion_executor.allocation_random_generator.getstate()
    )


def test_restore_injected_continuation_selector_uses_saved_rng() -> None:
    """Verify restore injected continuation selector uses saved rng."""
    args = _args()
    live_selector = RandomOpenableActionSelector(Random(71))
    live = _runtime(args, rollout_action_selector=live_selector)
    live.step()
    restored_selector = RandomOpenableActionSelector(Random(999))
    restored = load_search_from_checkpoint_payload(
        _payload(live),
        **_kwargs(args),
        state_codec=_FakeIncrementalStateCheckpointCodec(_GRAPH),
        master_state_value_evaluator=MasterStateValueEvaluatorFromYaml(_VALUES),
        rollout_action_selector=restored_selector,
    )
    assert (
        restored_selector.random_generator.getstate()
        == live_selector.random_generator.getstate()
    )
    assert (
        restored_selector
        is restored.tree_manager.opening_expansion_executor.rollout_action_selector
    )
    live.step()
    restored.step()
    assert (
        restored.tree_manager.latest_rollout_report
        == live.tree_manager.latest_rollout_report
    )
