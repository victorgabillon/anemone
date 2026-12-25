"""Small structural tests for opt-in initial-action allocation."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from itertools import permutations
from random import Random
from types import SimpleNamespace
from typing import Any

import pytest

from anemone.rollouts import (
    FirstLegalPreferOpenableActionSelector,
    RolloutAllocationConfig,
    RolloutAllocationContext,
    RolloutOpeningExpansionExecutor,
    RolloutStopReason,
    ZipfRolloutAllocator,
    uniform_rollout_allocation,
)
from anemone.tree_manager import OpeningExpansionBudget
from tests.test_rollout_opening_expansion_executor import (
    _Dynamics,
    _executor,
    _instructions,
    _Node,
    _NodeFactory,
    _State,
    _Tree,
)


def _case(
    size: int = 4,
    *,
    count: int = 2,
    seed: int = 17,
    steps: int | None = 1,
    node_factory: Any = None,
    selector: Any = None,
) -> tuple[Any, Any, Any, list[tuple[int, int]]]:
    root = _Node(id=0, state=_State("root"), tree_depth=0)
    dynamics = _Dynamics(
        {"root": list(range(size)), **{f"root:{i}": [0] for i in range(size)}}
    )
    opened: list[tuple[int, int]] = []
    legacy = _executor(
        dynamics=dynamics,
        max_extra_steps=steps,
        opened=opened,
        node_factory=node_factory,
        action_selector=selector,
    )
    executor = replace(legacy, allocation_config=RolloutAllocationConfig(count, seed))
    return root, _Tree(root), executor, opened


@pytest.mark.parametrize("size", [0, 1, 2, 5, 20])
@pytest.mark.parametrize("count", [0, 1, 2, 6])
def test_open_all_then_continue_subset(size: int, count: int) -> None:
    """Verify open all then continue subset."""
    root, tree, executor, opened = _case(size, count=count)
    expansions = executor.expand(
        tree=tree, opening_instructions=_instructions(root, list(range(size)))
    )
    report = executor.last_report
    selected_count = min(size, count)
    assert opened[:size] == [(root.id, action) for action in range(size)]
    assert report.initial_edge_count == size
    assert report.path_count == selected_count
    assert report.extra_edge_count == selected_count
    assert len(list(expansions)) == size + selected_count
    assert (
        sum(bool(child.branches_children) for child in root.branches_children.values())
        == selected_count
    )
    if size:
        event = report.allocation_reports[0]
        assert event.candidate_actions == tuple(range(size))
        assert len(set(event.selected_actions)) == selected_count
        assert root.all_branches_generated and not root.non_opened_branches
        for path, action in zip(
            report.path_reports, event.selected_actions, strict=True
        ):
            assert (
                path.parent_node_id,
                path.initial_action,
                path.allocation_index,
            ) == (str(root.id), action, 0)
            assert path.start_node_id == str(root.branches_children[action].id)
            assert path.continuation_executed is True
    else:
        assert report.allocation_reports == ()


def test_uniform_uses_sampling_without_replacement() -> None:
    """Verify uniform uses sampling without replacement."""
    context = RolloutAllocationContext(None, tuple(range(20)), 2)
    assert uniform_rollout_allocation(context, Random(41)) == tuple(
        Random(41).sample(range(20), 2)
    )
    assert uniform_rollout_allocation(replace(context, count=0), Random(41)) == ()


def test_zipf_fixed_ranks_and_no_shuffle_for_distinct_scores() -> None:
    """Verify zipf fixed ranks and no shuffle for distinct scores."""
    calls: list[Any] = []
    draws: list[tuple[float, ...]] = []

    class CaptureRng(Random):
        def shuffle(self, x: Any) -> None:
            pytest.fail("Distinct scores must not consume tie-breaking draws")

        def choices(self, population: Any, weights: Any = None, **kwargs: Any) -> Any:
            draws.append(tuple(weights))
            return [population[0]]

    def scores(context: Any) -> Any:
        calls.append(context)
        return {"b": 8.0, "a": 9.0, "c": 1.0}

    context = RolloutAllocationContext(None, ("a", "b", "c"), 2)
    assert ZipfRolloutAllocator(scores)(context, CaptureRng(0)) == ("a", "b")
    assert calls == [context]
    assert draws == [(1, 1 / 2, 1 / 3), (1 / 2, 1 / 3)]


def test_zipf_shuffles_only_equal_score_groups() -> None:
    """Verify zipf shuffles only equal score groups."""
    groups: list[tuple[str, ...]] = []

    class ReverseTiesRng(Random):
        def shuffle(self, x: Any) -> None:
            groups.append(tuple(x))
            x.reverse()

        def choices(self, population: Any, weights: Any = None, **kwargs: Any) -> Any:
            return [population[0]]

    context = RolloutAllocationContext(None, ("e", "c", "a", "d", "b"), 5)
    allocator = ZipfRolloutAllocator(
        lambda _: {"a": 9.0, "b": 9.0, "c": 5.0, "d": 1.0, "e": 1.0}
    )
    assert allocator(context, ReverseTiesRng(0)) == ("b", "a", "c", "d", "e")
    assert groups == [("a", "b"), ("e", "d")]


def test_equal_score_zipf_is_exchangeable_for_every_two_rank_draw() -> None:
    # Exhaust all tie permutations for each possible ordered pair of sampled
    # ranks. Every pair of action labels must occur equally often, regardless of
    # the Zipf probability of that rank draw. No Monte Carlo threshold is needed.
    """Verify equal score zipf is exchangeable for every two rank draw."""
    context = RolloutAllocationContext(None, (0, 1, 2, 3), 2)
    allocator = ZipfRolloutAllocator(lambda _: dict.fromkeys(range(4), 1.0))

    for ranks in permutations(range(4), 2):
        selections: Counter[tuple[int, ...]] = Counter()
        for ordering in permutations(range(4)):

            class EnumeratedRng(Random):
                def __init__(self, ranked: Any, selected_ranks: Any) -> None:
                    super().__init__(0)
                    self.ordering = ranked
                    self.remaining_ranks = list(range(4))
                    self.draw = iter(selected_ranks)

                def shuffle(self, x: Any) -> None:
                    x[:] = self.ordering

                def choices(
                    self, population: Any, weights: Any = None, **kwargs: Any
                ) -> Any:
                    index = self.remaining_ranks.index(next(self.draw))
                    self.remaining_ranks.pop(index)
                    return [population[index]]

            rng = EnumeratedRng(ordering, ranks)
            selections[tuple(sorted(allocator(context, rng)))] += 1
        assert len(selections) == 6
        assert set(selections.values()) == {4}


def test_zipf_ties_reproduce_seed_and_advanced_rng_state() -> None:
    """Verify zipf ties reproduce seed and advanced rng state."""
    context = RolloutAllocationContext(None, tuple(range(7)), 2)
    allocator = ZipfRolloutAllocator(
        lambda _: {action: float(action // 3) for action in range(7)}
    )
    live = Random(31)
    same_seed = Random(31)
    assert allocator(context, live) == allocator(context, same_seed)
    assert live.getstate() == same_seed.getstate()
    restored = Random(999)
    restored.setstate(live.getstate())
    for _ in range(8):
        assert allocator(context, live) == allocator(context, restored)
        assert live.getstate() == restored.getstate()


@pytest.mark.parametrize(
    "scores", [{0: float("nan"), 1: 2}, {0: 1}, {0: 1, 1: 2, 2: 3}]
)
def test_bad_zipf_scores_are_rejected(scores: Any) -> None:
    """Verify bad zipf scores are rejected."""
    with pytest.raises(ValueError, match="scores"):
        ZipfRolloutAllocator(lambda _: scores)(
            RolloutAllocationContext(None, (0, 1), 2), Random(0)
        )


@pytest.mark.parametrize("selected", [(0, 0), (999,), (0, 1, 2), [0], None])
def test_invalid_allocator_never_runs_continuations(selected: Any) -> None:
    """Verify invalid allocator never runs continuations."""
    root, tree, executor, opened = _case()
    executor.rollout_allocator = lambda context, rng: selected
    with pytest.raises((TypeError, ValueError)):
        executor.expand(
            tree=tree, opening_instructions=_instructions(root, [0, 1, 2, 3])
        )
    assert opened == [(0, action) for action in range(4)]
    assert root.all_branches_generated
    assert executor.last_report is None


@pytest.mark.parametrize("budget_limit", [0, 1, 3, 4, 5, 6])
def test_budget_limits_initials_and_continuations(budget_limit: int) -> None:
    """Verify budget limits initials and continuations."""
    root, tree, executor, _ = _case()
    budget = OpeningExpansionBudget(budget_limit)
    executor.expand(
        tree=tree, opening_instructions=_instructions(root, [0, 1, 2, 3]), budget=budget
    )
    report = executor.last_report
    event = report.allocation_reports[0]
    assert report.initial_edge_count == min(4, budget_limit)
    assert report.extra_edge_count == max(0, budget_limit - 4)
    assert report.total_edge_count == budget_limit
    assert budget.remaining_branch_openings == 0
    assert event.initial_budget_exhausted == (budget_limit < 4)
    assert root.all_branches_generated == (budget_limit >= 4)
    assert report.stop_reason_counts == {
        reason.value: sum(path.stop_reason == reason for path in report.path_reports)
        for reason in RolloutStopReason
    }
    assert sum(report.stop_reason_counts.values()) == report.path_count
    for path in report.path_reports:
        assert path.continuation_executed == (path.extra_edge_count == 1)
        expected = (
            RolloutStopReason.MAX_EXTRA_STEPS
            if path.extra_edge_count
            else RolloutStopReason.BRANCH_BUDGET_EXHAUSTED
        )
        assert path.stop_reason == expected


def test_initial_budget_interruption_without_allocated_paths_is_separate() -> None:
    """Verify initial budget interruption without allocated paths is separate."""
    root, tree, executor, _ = _case(count=0)
    other = _Node(id=99, state=_State("other"), tree_depth=0)
    executor.dynamics.legal_by_tag["other"] = [0]
    batch = _instructions(root, [0, 1, 2, 3])
    batch.merge(_instructions(other, [0]))
    executor.expand(
        tree=tree, opening_instructions=batch, budget=OpeningExpansionBudget(1)
    )
    report = executor.last_report
    assert report.initial_edge_count == 1
    assert report.path_count == 0 and report.path_reports == ()
    assert sum(report.stop_reason_counts.values()) == 0
    assert [event.candidate_actions for event in report.allocation_reports] == [
        (0,),
        (),
    ]
    assert [event.requested_initial_count for event in report.allocation_reports] == [
        4,
        1,
    ]
    assert all(event.initial_budget_exhausted for event in report.allocation_reports)


@pytest.mark.parametrize("budget_limit", [0, 1, 2])
def test_legacy_initial_budget_stop_accounting_is_preserved(budget_limit: int) -> None:
    """Verify legacy initial budget stop accounting is preserved."""
    root, tree, selective, _ = _case(2)
    legacy = replace(selective, allocation_config=None)
    legacy.expand(
        tree=tree,
        opening_instructions=_instructions(root, [0, 1]),
        budget=OpeningExpansionBudget(budget_limit),
    )
    report = legacy.last_report
    path_budget_stops = sum(
        path.stop_reason == RolloutStopReason.BRANCH_BUDGET_EXHAUSTED
        for path in report.path_reports
    )
    assert report.stop_reason_counts[RolloutStopReason.BRANCH_BUDGET_EXHAUSTED] == (
        path_budget_stops + 1
    )
    assert sum(report.stop_reason_counts.values()) == report.path_count + 1
    assert report.allocation_reports == ()


def test_execution_order_is_reproducible_and_not_allocator_rank_order() -> None:
    """Verify execution order is reproducible and not allocator rank order."""
    first_actions = set()
    for seed in range(12):
        signatures = []
        for _ in range(2):
            root, tree, executor, _ = _case(2, seed=seed)
            executor.rollout_allocator = lambda context, rng: (0, 1)
            executor.expand(
                tree=tree,
                opening_instructions=_instructions(root, [0, 1]),
                budget=OpeningExpansionBudget(3),
            )
            signatures.append(executor.last_report)
        assert signatures[0] == signatures[1]
        first_actions.add(signatures[0].allocation_reports[0].selected_actions[0])
    assert first_actions == {0, 1}


@pytest.mark.parametrize("steps", [0, 1, None])
def test_terminal_initial_is_a_completed_zero_step_outcome(steps: int | None) -> None:
    """Verify terminal initial is a completed zero step outcome."""
    root, tree, executor, _ = _case(
        1,
        steps=steps,
        node_factory=_NodeFactory(terminal_tags={"root:0"}, exact_tags={"root:0"}),
    )
    executor.expand(
        tree=tree,
        opening_instructions=_instructions(root, [0]),
        budget=OpeningExpansionBudget(1),
    )
    (path,) = executor.last_report.path_reports
    assert path.stop_reason == RolloutStopReason.TERMINAL
    assert path.end_is_terminal and path.end_is_exact
    assert path.start_node_id == path.end_node_id
    assert path.continuation_executed is False
    assert path.extra_edge_count == path.traversal_count == 0


def test_terminal_at_exact_depth_limit_is_reported() -> None:
    """Verify terminal at exact depth limit is reported."""
    root, tree, executor, _ = _case(
        1, node_factory=_NodeFactory(terminal_tags={"root:0:0"})
    )
    executor.expand(tree=tree, opening_instructions=_instructions(root, [0]))
    assert (
        executor.last_report.path_reports[0].stop_reason == RolloutStopReason.TERMINAL
    )


def test_distinct_actions_to_one_child_keep_separate_identity() -> None:
    """Verify distinct actions to one child keep separate identity."""
    root, tree, executor, _ = _case(2)
    original_step = executor.dynamics.step
    executor.dynamics.step = lambda state, action, **kwargs: original_step(
        state, 0, **kwargs
    )
    executor.expand(tree=tree, opening_instructions=_instructions(root, [0, 1]))
    paths = executor.last_report.path_reports
    assert root.branches_children[0] is root.branches_children[1]
    assert {path.initial_action for path in paths} == {0, 1}
    assert len({path.start_node_id for path in paths}) == 1
    assert {path.stop_reason for path in paths} == {
        RolloutStopReason.EXISTING_NODE,
        RolloutStopReason.MAX_EXTRA_STEPS,
    }


def test_second_continuation_observes_first_continuations_graph() -> None:
    """Verify second continuation observes first continuations graph."""
    root, tree, executor, _ = _case(
        2, selector=FirstLegalPreferOpenableActionSelector()
    )
    original_step = executor.dynamics.step
    executor.dynamics.step = lambda state, action, **kwargs: original_step(
        state, 0, **kwargs
    )
    executor.stop_on_existing_node = False
    executor.expand(tree=tree, opening_instructions=_instructions(root, [0, 1]))
    report = executor.last_report
    assert report.initial_edge_count == 2
    assert report.extra_edge_count == report.traversal_count == 1
    assert len({path.end_node_id for path in report.path_reports}) == 1
    assert all(path.continuation_executed for path in report.path_reports)
    edges = [edge for path in report.path_reports for edge in path.continuation_edges]
    assert [edge.materialized for edge in edges] == [True, False]
    assert edges[0].parent_node_id == edges[1].parent_node_id
    assert edges[0].child_node_id == edges[1].child_node_id


def test_collision_during_continuation_preserves_stop_semantics() -> None:
    """Verify collision during continuation preserves stop semantics."""
    root, tree, executor, _ = _case(2, steps=2)
    executor.dynamics.step = lambda state, action, **kwargs: SimpleNamespace(
        next_state=_State(f"root:{action}" if state.tag == "root" else "shared"),
        modifications=None,
    )
    executor.dynamics.legal_by_tag["shared"] = []
    executor.expand(tree=tree, opening_instructions=_instructions(root, [0, 1]))
    paths = executor.last_report.path_reports
    assert {path.stop_reason for path in paths} == {
        RolloutStopReason.NO_LEGAL_ACTIONS,
        RolloutStopReason.EXISTING_NODE,
    }
    assert len({path.end_node_id for path in paths}) == 1


def test_multiple_parents_have_distinct_events() -> None:
    """Verify multiple parents have distinct events."""
    root, tree, executor, opened = _case(2, count=1)
    other = _Node(id=99, state=_State("other"), tree_depth=0)
    executor.dynamics.legal_by_tag.update({"other": [0], "other:0": [0]})
    batch = _instructions(root, [0, 1])
    batch.merge(_instructions(other, [0]))
    executor.expand(tree=tree, opening_instructions=batch)
    assert opened[:3] == [(0, 0), (0, 1), (99, 0)]
    assert len(executor.last_report.allocation_reports) == 2
    assert {
        (p.parent_node_id, p.allocation_index)
        for p in executor.last_report.path_reports
    } == {("0", 0), ("99", 1)}


def test_previously_opened_actions_are_not_reopened() -> None:
    """Verify previously opened actions are not reopened."""
    root, tree, executor, _ = _case(2)
    root.branches_children[0] = _Node(id=99, state=_State("old"), tree_depth=1)
    executor.expand(tree=tree, opening_instructions=_instructions(root, [1]))
    assert executor.last_report.allocation_reports[0].candidate_actions == (1,)
    assert root.all_branches_generated
    before = tree.branch_count
    with pytest.raises(ValueError, match="already has child"):
        executor.expand(tree=tree, opening_instructions=_instructions(root, [0]))
    assert tree.branch_count == before


def test_legacy_order_and_rng_do_not_allocate() -> None:
    """Verify legacy order and rng do not allocate."""
    root, tree, selective, opened = _case(2)
    legacy = RolloutOpeningExpansionExecutor(
        selective.branch_opening_service,
        selective.dynamics,
        selective.rollout_action_selector,
        1,
    )
    legacy.expand(tree=tree, opening_instructions=_instructions(root, [0, 1]))
    assert opened == [(0, 0), (1, 0), (0, 1), (3, 0)]
    assert legacy.allocation_random_generator is None
    assert legacy.last_report.allocation_reports == ()
    assert all(path.initial_action is None for path in legacy.last_report.path_reports)


@pytest.mark.parametrize("count", [-1, True, 1.5])
def test_invalid_allocation_count(count: Any) -> None:
    """Verify invalid allocation count."""
    with pytest.raises(ValueError, match="nonnegative integer"):
        RolloutAllocationConfig(count=count)


def test_native_limiter_keeps_only_requested_candidates() -> None:
    """Verify native limiter keeps only requested candidates."""
    from anemone.progress_monitor.progress_monitor import TreeBranchLimit

    root, tree, executor, _ = _case(4)
    batch = _instructions(root, [0, 1, 2, 3])
    batch = TreeBranchLimit(tree_branch_limit=2).respectful_opening_instructions(
        opening_instructions=batch, tree=tree
    )
    executor.expand(
        tree=tree, opening_instructions=batch, budget=OpeningExpansionBudget(2)
    )
    report = executor.last_report
    assert report.initial_edge_count == 2
    assert len(report.allocation_reports[0].candidate_actions) == 2
    assert not root.all_branches_generated
    assert len(root.non_opened_branches) == 2


def test_all_parent_allocations_are_validated_before_any_continuation() -> None:
    """Verify all parent allocations are validated before any continuation."""
    root, tree, executor, opened = _case(2)
    other = _Node(id=99, state=_State("other"), tree_depth=0)
    executor.dynamics.legal_by_tag["other"] = [0]
    batch = _instructions(root, [0, 1])
    batch.merge(_instructions(other, [0]))
    executor.rollout_allocator = lambda context, rng: (
        (0,) if context.parent_node.id == 0 else (999,)
    )
    with pytest.raises(ValueError, match="unknown"):
        executor.expand(tree=tree, opening_instructions=batch)
    assert opened == [(0, 0), (0, 1), (99, 0)]


def test_duplicate_initial_requests_fail_before_opening() -> None:
    """Verify duplicate initial requests fail before opening."""
    root, tree, executor, opened = _case(1)
    batch = _instructions(root, [0])
    batch[(999, 0)] = batch[(0, 0)]
    with pytest.raises(ValueError, match="duplicate initial opening"):
        executor.expand(tree=tree, opening_instructions=batch)
    assert opened == [] and tree.branch_count == 0
