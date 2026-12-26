"""Complete admission, natural continuations and passive K64 evidence."""

from __future__ import annotations

from dataclasses import replace
from random import Random
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from anemone.node_selector.composed.composed_node_selector import ComposedNodeSelector
from anemone.node_selector.priority_check.no_priority_check import NoPriorityCheck
from anemone.rollouts import (
    FirstLegalPreferOpenableActionSelector,
    RandomLegalPreferOpenableActionSelector,
    RolloutAllocationConfig,
)
from anemone.tree_manager import InitialExpansionRejectedError, OpeningExpansionBudget
from anemone.tree_manager.opening_expansion_config import RolloutActionSelectorKind
from tests.test_checkpoint_rollout_rng import (
    _args,
    _payload,
    _restore,
    _rng_states,
    _runtime,
    _tree,
)
from tests.test_linoo_alternating import _signature
from tests.test_rollout_opening_expansion_executor import (
    _Dynamics,
    _executor,
    _instructions,
    _Node,
    _NodeFactory,
    _State,
    _Tree,
)
from tests.test_selective_rollouts import _case

if TYPE_CHECKING:
    from pathlib import Path


def _budget(**kwargs: Any) -> OpeningExpansionBudget:
    return OpeningExpansionBudget(require_complete_initial_batch=True, **kwargs)


@pytest.mark.parametrize("support", ["missing", None, 1])
def test_unsupported_rollback_refuses_without_selection(support: object) -> None:
    """Absent and malformed optional methods retain the same explicit refusal."""
    base: Any = SimpleNamespace()
    if support != "missing":
        base.prepare_selection_rollback = support
    selector: ComposedNodeSelector[Any] = ComposedNodeSelector(
        priority_check=NoPriorityCheck(), base=base
    )
    with pytest.raises(TypeError, match="requires a reversible no-priority selector"):
        selector.prepare_selection_rollback()
    assert selector.latest_selection_report is None


@pytest.mark.parametrize("field", ["remaining_branch_openings", "remaining_new_nodes"])
def test_refused_batch_never_opens_or_draws(field: str) -> None:
    """One short slot cannot silently turn all-children into partial opening."""
    root, tree, executor, opened = _case(3, count=1, steps=None)
    before = executor.allocation_random_generator.getstate()
    with pytest.raises(InitialExpansionRejectedError, match="complete_initial"):
        executor.expand(
            tree=tree,
            opening_instructions=_instructions(root, [0, 1, 2]),
            budget=_budget(**{field: 2}),
        )
    assert tree.nodes_count == 1 and not opened and not root.branches_children
    assert executor.allocation_random_generator.getstate() == before


@pytest.mark.parametrize("count", [1, 2])
def test_exact_initial_capacity_opens_all_and_interrupts_only_path(count: int) -> None:
    """Admission spends actual nodes; unallocated siblings survive interruption."""
    root, tree, executor, opened = _case(3, count=count, steps=None)
    executor.stop_on_existing_node = False
    budget = _budget(remaining_new_nodes=3)
    executor.expand(
        tree=tree, opening_instructions=_instructions(root, [0, 1, 2]), budget=budget
    )
    assert opened == [(0, 0), (0, 1), (0, 2)]
    assert root.all_branches_generated and tree.nodes_count == 4
    assert budget.remaining_new_nodes == 0
    assert executor.last_report.path_count == count
    for path in executor.last_report.path_reports:
        assert path.stop_reason == "resource_interrupted"
        assert path.resource_stop_reason == "unique_node_capacity"
        assert path.extra_edge_count == path.traversal_count == 0
        assert path.end_is_terminal is False
    assert executor.last_report.initial_edge_count == 3


def test_terminal_initial_wins_over_exhausted_capacity() -> None:
    """A terminal selected child consumes its one allocation without replacement."""
    root, tree, executor, _ = _case(
        1, count=1, steps=None, node_factory=_NodeFactory(terminal_tags={"root:0"})
    )
    executor.expand(
        tree=tree,
        opening_instructions=_instructions(root, [0]),
        budget=_budget(remaining_new_nodes=1),
    )
    (path,) = executor.last_report.path_reports
    assert path.stop_reason == "terminal" and path.end_is_terminal
    assert path.continuation_executed is False and path.resource_stop_reason is None
    assert path.extra_edge_count == path.traversal_count == 0


@pytest.mark.parametrize("length,capacity", [(63, 64), (64, 65), (300, 301), (300, 71)])
def test_natural_terminal_and_k64_do_not_change_rng_or_path(
    length: int, capacity: int
) -> None:
    """A >256 chain finishes naturally, identically with or without observation."""
    results = []
    for observe in (False, True):
        tags = ["root" + ":0" * n for n in range(length + 2)]
        root = _Node(0, _State("root"), 0)
        tree = _Tree(root)
        rng = Random(23)
        opened: list[tuple[int, int]] = []
        executor = replace(
            _executor(
                dynamics=_Dynamics({tag: [0] for tag in tags[:-1]}),
                max_extra_steps=None,
                node_factory=_NodeFactory(terminal_tags={tags[-1]}),
                opened=opened,
                action_selector=RandomLegalPreferOpenableActionSelector(rng),
            ),
            allocation_config=RolloutAllocationConfig(1, 29),
            stop_on_existing_node=False,
        )
        executor.expand(
            tree=tree,
            opening_instructions=_instructions(root, [0]),
            budget=_budget(
                remaining_new_nodes=capacity,
                observe_k64=observe,
                retain_continuation_edges=False,
            ),
        )
        (path,) = executor.last_report.path_reports
        assert path.extra_edge_count == capacity - 1 and path.end_depth == capacity
        assert path.end_is_terminal == (capacity == length + 1)
        assert path.stop_reason == (
            "terminal" if capacity == length + 1 else "resource_interrupted"
        )
        assert path.created_node_count == capacity and not path.continuation_edges
        results.append(
            (
                opened,
                rng.getstate(),
                executor.allocation_random_generator.getstate(),
                path,
            )
        )
    assert results[0][:3] == results[1][:3]
    plain, observed = results[0][3], results[1][3]
    assert plain == replace(observed, k64_observation=None)
    if length >= 64:
        assert observed.k64_observation.depth == 65
        assert observed.k64_observation.is_terminal == (length == 64)
    else:
        assert observed.k64_observation is None


def test_resource_check_interrupts_existing_edge_traversal() -> None:
    """Traversal consumes no node/edge slot but must still observe cancellation."""
    calls = []

    class Selector:
        def choose_action(self, context: Any) -> int:
            calls.append(context.current_node.id)
            return 0

    root, tree, executor, _ = _case(
        1,
        count=1,
        steps=None,
        selector=Selector(),
        node_factory=_NodeFactory(preopened_branches_by_tag={"root:0": {0}}),
    )
    executor.stop_on_existing_node = False
    executor.dynamics.legal_by_tag["root:0:preopened:0"] = [0]
    executor.expand(
        tree=tree,
        opening_instructions=_instructions(root, [0]),
        budget=_budget(resource_stop=lambda: "cancelled" if calls else None),
    )
    (path,) = executor.last_report.path_reports
    assert path.traversal_count == 1 and path.extra_edge_count == 0
    assert (
        path.stop_reason == "resource_interrupted"
        and path.resource_stop_reason == "cancelled"
    )
    assert len(calls) == 1


def test_transposed_initials_do_not_consume_two_node_slots() -> None:
    """Two action candidates remain distinct even when their child is shared."""
    root, tree, executor, _ = _case(
        2,
        count=2,
        steps=None,
        node_factory=_NodeFactory(terminal_tags={"root:0:0"}),
        selector=FirstLegalPreferOpenableActionSelector(),
    )
    original = executor.dynamics.step
    executor.dynamics.step = lambda state, action, **kwargs: original(
        state, 0, **kwargs
    )
    executor.stop_on_existing_node = False
    budget = _budget(remaining_new_nodes=3)
    executor.expand(
        tree=tree, opening_instructions=_instructions(root, [0, 1]), budget=budget
    )
    assert root.branches_children[0] is root.branches_children[1]
    assert tree.nodes_count == 3 and budget.remaining_new_nodes == 1
    report = executor.last_report
    assert report.initial_edge_count == 2 and report.path_count == 2
    assert report.extra_edge_count == report.traversal_count == 1
    assert all(p.end_is_terminal for p in report.path_reports)


def _selective_args() -> Any:
    args = _args(RolloutActionSelectorKind.RANDOM_LEGAL_PREFER_OPENABLE, None)
    args.opening_expansion = replace(
        args.opening_expansion,
        rollout=replace(
            args.opening_expansion.rollout, allocation=RolloutAllocationConfig(1, 29)
        ),
    )
    return args


@pytest.mark.parametrize("accepted_steps", [0, 2])
def test_native_refusal_restores_next_selection_and_all_rngs(
    accepted_steps: int,
) -> None:
    """Reject before any expansion, then match the untouched control exactly."""
    args = _selective_args()
    live, control = _runtime(args), _runtime(args)
    for _ in range(accepted_steps):
        live.step(expansion_budget=_budget(remaining_new_nodes=5))
        control.step(expansion_budget=_budget(remaining_new_nodes=5))
    before = _payload(live)
    with pytest.raises(InitialExpansionRejectedError):
        live.step(expansion_budget=_budget(remaining_new_nodes=0))
    after = _payload(live)
    assert before.rng_state == after.rng_state
    assert before.rollout_rng_state == after.rollout_rng_state
    assert before.allocation_rng_state == after.allocation_rng_state
    assert _tree(live) == _tree(control)
    a = live.step(expansion_budget=_budget(remaining_new_nodes=5))
    b = control.step(expansion_budget=_budget(remaining_new_nodes=5))
    assert a.selector_report.selected_node_candidate_source in {
        "direct_self",
        "tree_child",
    }
    if accepted_steps == 0:
        assert a.selector_report.selected_node_candidate_source == "direct_self"
    assert (
        a.selector_report.selected_node_candidate_source
        == b.selector_report.selected_node_candidate_source
    )
    assert _signature(a.selector_report) == _signature(b.selector_report)
    assert _tree(live) == _tree(control) and _rng_states(live) == _rng_states(control)
    assert (
        live.tree_manager.latest_rollout_report
        == control.tree_manager.latest_rollout_report
    )


@pytest.mark.parametrize("layout", ["json", "sharded"])
def test_interrupted_prefix_cold_restore_continues_normally(
    tmp_path: Path, layout: str
) -> None:
    """An incomplete rollout is a finalized step, not a pending recovered path."""
    args = _selective_args()
    live = _runtime(args)
    live.step(expansion_budget=_budget(remaining_new_nodes=5, observe_k64=True))
    assert (
        live.tree_manager.latest_rollout_report.path_reports[0].stop_reason
        == "resource_interrupted"
    )
    payload = _payload(live)
    restored = _restore(payload, args, layout, tmp_path)
    for _ in range(3):
        a = live.step(expansion_budget=_budget(remaining_new_nodes=20))
        b = restored.step(expansion_budget=_budget(remaining_new_nodes=20))
        assert _signature(a.selector_report) == _signature(b.selector_report)
        assert _tree(live) == _tree(restored)
        assert _rng_states(live) == _rng_states(restored)
        assert (
            _payload(live).allocation_rng_state
            == _payload(restored).allocation_rng_state
        )


@pytest.mark.parametrize("capacity", [True, False, -1, 1.5, "3"])
def test_node_capacity_is_strict_integer(capacity: Any) -> None:
    """Booleans cannot accidentally become scientific capacity limits."""
    with pytest.raises(ValueError, match="nonnegative integers"):
        _budget(remaining_new_nodes=capacity)


def test_native_branch_limit_cannot_be_bypassed() -> None:
    """An explicit resource budget cannot disable native materialized-edge limits."""
    args = _selective_args()
    args.stopping_criterion.tree_branch_limit = 0
    live = _runtime(args)
    before = _payload(live)
    with pytest.raises(InitialExpansionRejectedError, match="branch_capacity"):
        live.step(expansion_budget=_budget(remaining_new_nodes=100))
    after = _payload(live)
    assert live.tree.nodes_count == 1 and live.tree.branch_count == 0
    assert before.rng_state == after.rng_state
    assert before.allocation_rng_state == after.allocation_rng_state
    assert before.rollout_rng_state == after.rollout_rng_state


def test_native_interrupted_batch_evaluates_unallocated_children() -> None:
    """All twenty initials receive normal values even when the sole path stops."""
    from tests.scientific_refresh_helpers import reference, snapshot
    from tests.test_selective_rollout_integration import _args as integration_args
    from tests.test_selective_rollout_integration import _runtime as integration_runtime

    args = integration_args()
    args.opening_expansion = replace(
        args.opening_expansion,
        rollout=replace(
            args.opening_expansion.rollout,
            max_extra_steps=None,
            stop_on_existing_node=False,
            allocation=RolloutAllocationConfig(1, 29),
        ),
    )
    runtime = integration_runtime(args)
    runtime.step(expansion_budget=_budget(remaining_new_nodes=20))
    report = runtime.tree_manager.latest_rollout_report
    assert report.initial_edge_count == 20 and report.path_count == 1
    assert report.path_reports[0].resource_stop_reason == "unique_node_capacity"
    assert runtime.tree.root_node.all_branches_generated
    assert all(
        child.tree_evaluation.direct_value is not None
        for child in runtime.tree.root_node.branches_children.values()
    )
    assert snapshot(runtime) == reference(runtime)
