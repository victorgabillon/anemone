"""Opening executor that materializes deterministic rollout continuations."""
# pylint: disable=duplicate-code

from dataclasses import dataclass, field, replace
from random import Random
from typing import TYPE_CHECKING, Any

from anemone import nodes as node
from anemone import trees
from anemone.nodes.opening_status import (
    legal_branch_keys,
    opened_branch_keys,
    sync_opening_status,
)
from anemone.tree_manager.opening_expansion_budget import reserve_branch_opening
from anemone.tree_manager.tree_expander import TreeExpansion, TreeExpansions

from .action_selector import RolloutDecisionContext
from .allocation import (
    RolloutAllocationConfig,
    RolloutAllocationContext,
    allocate_rollout_actions,
    uniform_rollout_allocation,
)
from .node_status import (
    exact_value_status,
    inverse_optional_bool,
    no_legal_actions_but_not_terminal,
    non_opened_branch_count,
    report_terminal_status,
    rollout_node_depth,
    rollout_node_id,
    rollout_stop_terminal_status,
)
from .report import (
    RolloutAllocationReport,
    RolloutEdgeReport,
    RolloutExpansionReport,
    RolloutExpansionReportBuilder,
    RolloutHorizonObservation,
    RolloutPathReport,
    RolloutStopReason,
)

if TYPE_CHECKING:
    from valanga import BranchKey

    from anemone.dynamics import SearchDynamics
    from anemone.node_selector.opening_instructions import (
        OpeningInstruction,
        OpeningInstructions,
    )
    from anemone.tree_manager.branch_opening_service import BranchOpeningService
    from anemone.tree_manager.opening_expansion_budget import OpeningExpansionBudget

    from .action_selector import RolloutActionSelector
    from .allocation import RolloutAllocator


class InvalidRolloutActionError(ValueError):
    """Raised when a rollout action selector returns an invalid action."""


def _invalid_rollout_action_error(
    *,
    action: BranchKey,
    current_node: node.ITreeNode[Any],
    context: RolloutDecisionContext[Any],
) -> InvalidRolloutActionError:
    return InvalidRolloutActionError(
        f"Invalid rollout action {action!r} from node {current_node.id}: "
        f"legal_actions={context.legal_actions!r}, "
        f"opened_actions={context.opened_actions!r}, "
        f"openable_actions={context.openable_actions!r}"
    )


@dataclass(frozen=True, slots=True)
class _RolloutPathOutcome[NodeT: node.ITreeNode[Any] = node.ITreeNode[Any]]:
    """Internal result for one rollout path after the initial opening."""

    stop_reason: RolloutStopReason
    end_node: NodeT
    extra_edge_count: int = 0
    traversal_count: int = 0
    end_created_node: bool | None = None
    end_legal_action_count: int | None = None
    end_openable_action_count: int | None = None
    end_opened_action_count: int | None = None
    resource_stop_reason: str | None = None


@dataclass(frozen=True, slots=True)
class _RolloutContextCounts:
    """Cheap action-count diagnostics from one rollout decision context."""

    legal_action_count: int
    openable_action_count: int
    opened_action_count: int


@dataclass(slots=True)
class RolloutOpeningExpansionExecutor[
    NodeT: node.ITreeNode[Any] = node.ITreeNode[Any],
]:
    """Execute opening instructions and deterministic materialized continuations."""

    branch_opening_service: BranchOpeningService[NodeT]
    dynamics: SearchDynamics[Any, Any]
    rollout_action_selector: RolloutActionSelector[NodeT]
    max_extra_steps: int | None
    stop_on_existing_node: bool = True
    last_report: RolloutExpansionReport | None = field(default=None, init=False)
    allocation_config: RolloutAllocationConfig | None = None
    rollout_allocator: RolloutAllocator[NodeT] = uniform_rollout_allocation
    allocation_random_generator: Random | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        """Reject invalid rollout configuration."""
        if self.max_extra_steps is not None and self.max_extra_steps < 0:
            msg = "max_extra_steps must be non-negative"
            raise ValueError(msg)
        if self.allocation_config is not None:
            self.allocation_random_generator = Random(
                self.allocation_config.random_seed
            )

    def expand(
        self,
        *,
        tree: trees.Tree[NodeT],
        opening_instructions: OpeningInstructions[NodeT],
        budget: OpeningExpansionBudget | None = None,
    ) -> TreeExpansions[NodeT]:
        """Expand instructions, then materialize deterministic rollout edges."""
        tree_expansions: TreeExpansions[NodeT] = TreeExpansions()
        touched_parent_nodes_by_id: dict[int, NodeT] = {}
        report_builder = RolloutExpansionReportBuilder()

        if budget is not None and budget.require_complete_initial_batch:
            if self.allocation_config is None:
                message = "Complete initial admission requires selective allocation"
                raise ValueError(message)
            budget.admit_initial_batch(len(opening_instructions))

        initial_by_parent: dict[int, list[TreeExpansion[NodeT]]] = {}
        requested_by_parent: dict[int, tuple[NodeT, int]] = {}
        if self.allocation_config is not None:
            self.last_report = None
            # Validate stale/duplicate requests before spending budget or mutating.
            seen: set[tuple[int, BranchKey]] = set()
            for instruction in opening_instructions.values():
                parent = instruction.node_to_open
                key = (parent.id, instruction.branch)
                if key in seen:
                    message = f"duplicate initial opening: {key!r}"
                    raise ValueError(message)
                seen.add(key)
                self.branch_opening_service.tree_manager.assert_branch_not_opened(
                    parent_node=parent, branch=instruction.branch
                )
                _, count = requested_by_parent.get(parent.id, (parent, 0))
                requested_by_parent[parent.id] = (parent, count + 1)
                initial_by_parent.setdefault(parent.id, [])

        opening_instruction: OpeningInstruction[NodeT]
        for opening_instruction in opening_instructions.values():
            if not reserve_branch_opening(budget):
                if self.allocation_config is None:
                    report_builder.record_stop(
                        RolloutStopReason.BRANCH_BUDGET_EXHAUSTED
                    )
                break
            parent_node = opening_instruction.node_to_open
            initial_expansion = self.branch_opening_service.open_branch(
                tree=tree,
                parent_node=parent_node,
                branch=opening_instruction.branch,
                tree_expansions=tree_expansions,
            )
            if budget is not None:
                budget.record_node_creation(
                    created=initial_expansion.creation_child_node
                )
            touched_parent_nodes_by_id[parent_node.id] = parent_node
            report_builder.record_initial_edge(
                created_node=initial_expansion.creation_child_node
            )

            if self.allocation_config is not None:
                initial_by_parent[parent_node.id].append(initial_expansion)
                continue
            self._continue_and_report(
                tree=tree,
                initial_expansion=initial_expansion,
                tree_expansions=tree_expansions,
                touched_parent_nodes_by_id=touched_parent_nodes_by_id,
                report_builder=report_builder,
                budget=budget,
            )

        allocations: tuple[RolloutAllocationReport, ...] = ()
        if self.allocation_config is not None:
            # Allocation sees complete structural bookkeeping, never a premature
            # direct-evaluator pass. All parents are allocated before continuing.
            for parent_node in touched_parent_nodes_by_id.values():
                sync_opening_status(node=parent_node, dynamics=self.dynamics)
            allocations = self._allocate_and_continue(
                tree=tree,
                initial_by_parent=initial_by_parent,
                requested_by_parent=requested_by_parent,
                tree_expansions=tree_expansions,
                touched_parent_nodes_by_id=touched_parent_nodes_by_id,
                report_builder=report_builder,
                budget=budget,
            )
            report_builder.path_count = len(report_builder.path_reports)

        for parent_node in touched_parent_nodes_by_id.values():
            sync_opening_status(node=parent_node, dynamics=self.dynamics)

        self.last_report = report_builder.build()
        if self.allocation_config is not None:
            self.last_report = replace(self.last_report, allocation_reports=allocations)
        return tree_expansions

    def _allocate_and_continue(
        self,
        *,
        tree: trees.Tree[NodeT],
        initial_by_parent: dict[int, list[TreeExpansion[NodeT]]],
        requested_by_parent: dict[int, tuple[NodeT, int]],
        tree_expansions: TreeExpansions[NodeT],
        touched_parent_nodes_by_id: dict[int, NodeT],
        report_builder: RolloutExpansionReportBuilder,
        budget: OpeningExpansionBudget | None,
    ) -> tuple[RolloutAllocationReport, ...]:
        """Allocate per parent, validate all selections, then execute each once."""
        assert self.allocation_config is not None
        assert self.allocation_random_generator is not None
        allocations: list[RolloutAllocationReport] = []
        pending: list[tuple[int, TreeExpansion[NodeT]]] = []
        for parent_id, (parent, requested_count) in requested_by_parent.items():
            by_action: dict[BranchKey, TreeExpansion[NodeT]] = {}
            for expansion in initial_by_parent[parent_id]:
                assert expansion.branch_key is not None
                by_action[expansion.branch_key] = expansion
            context = RolloutAllocationContext(
                parent_node=parent,
                candidate_actions=tuple(by_action),
                count=self.allocation_config.count,
            )
            selected = allocate_rollout_actions(
                self.rollout_allocator, context, self.allocation_random_generator
            )
            allocation_index = len(allocations)
            allocations.append(
                RolloutAllocationReport(
                    parent_node_id=rollout_node_id(parent),
                    candidate_actions=context.candidate_actions,
                    selected_actions=selected,
                    requested_initial_count=requested_count,
                    initial_budget_exhausted=len(by_action) < requested_count,
                )
            )
            pending.extend((allocation_index, by_action[action]) for action in selected)
        # One fixed selector object serves the whole batch. Its owner is responsible
        # for keeping any externally trained policy snapshot fixed during this call.
        for allocation_index, expansion in pending:
            self._continue_and_report(
                tree=tree,
                initial_expansion=expansion,
                tree_expansions=tree_expansions,
                touched_parent_nodes_by_id=touched_parent_nodes_by_id,
                report_builder=report_builder,
                budget=budget,
                allocation_index=allocation_index,
            )
        return tuple(allocations)

    def _continue_and_report(
        self,
        *,
        tree: trees.Tree[NodeT],
        initial_expansion: TreeExpansion[NodeT],
        tree_expansions: TreeExpansions[NodeT],
        touched_parent_nodes_by_id: dict[int, NodeT],
        report_builder: RolloutExpansionReportBuilder,
        budget: OpeningExpansionBudget | None,
        allocation_index: int | None = None,
    ) -> None:
        """Share continuation execution and outcome capture between strategies."""
        continuation_edges: list[RolloutEdgeReport] | None = (
            []
            if allocation_index is not None
            and (budget is None or budget.retain_continuation_edges)
            else None
        )
        horizon_observations: list[RolloutHorizonObservation] = []
        created_before = report_builder.created_node_count
        outcome = self._rollout_from_node(
            tree=tree,
            start_node=initial_expansion.child_node,
            start_created_node=initial_expansion.creation_child_node,
            tree_expansions=tree_expansions,
            touched_parent_nodes_by_id=touched_parent_nodes_by_id,
            report_builder=report_builder,
            budget=budget,
            continuation_edges=continuation_edges,
            horizon_observations=horizon_observations,
        )
        report_builder.record_stop(outcome.stop_reason)
        report = _rollout_path_report(
            tree=tree,
            start_node=initial_expansion.child_node,
            end_node=outcome.end_node,
            extra_edge_count=outcome.extra_edge_count,
            traversal_count=outcome.traversal_count,
            stop_reason=outcome.stop_reason,
            end_created_node=outcome.end_created_node,
            end_legal_action_count=outcome.end_legal_action_count,
            end_openable_action_count=outcome.end_openable_action_count,
            end_opened_action_count=outcome.end_opened_action_count,
        )
        report = replace(
            report,
            created_node_count=report_builder.created_node_count
            - created_before
            + int(initial_expansion.creation_child_node),
            resource_stop_reason=outcome.resource_stop_reason,
            k64_observation=horizon_observations[0] if horizon_observations else None,
        )
        if allocation_index is not None:
            assert initial_expansion.parent_node is not None
            report = replace(
                report,
                parent_node_id=rollout_node_id(initial_expansion.parent_node),
                initial_action=initial_expansion.branch_key,
                allocation_index=allocation_index,
                continuation_edges=tuple(continuation_edges or ()),
                continuation_executed=outcome.extra_edge_count + outcome.traversal_count
                > 0,
            )
        report_builder.record_path(report)

    def _rollout_from_node(
        self,
        *,
        tree: trees.Tree[NodeT],
        start_node: NodeT,
        start_created_node: bool,
        tree_expansions: TreeExpansions[NodeT],
        touched_parent_nodes_by_id: dict[int, NodeT],
        report_builder: RolloutExpansionReportBuilder,
        budget: OpeningExpansionBudget | None,
        continuation_edges: list[RolloutEdgeReport] | None,
        horizon_observations: list[RolloutHorizonObservation],
    ) -> _RolloutPathOutcome[NodeT]:
        """Materialize rollout continuation edges after one initial expansion."""
        current_node = start_node
        extra_edge_count = 0
        traversal_count = 0

        if self.allocation_config is not None and report_terminal_status(current_node):
            return _RolloutPathOutcome(
                stop_reason=RolloutStopReason.TERMINAL,
                end_node=current_node,
                end_created_node=start_created_node,
            )

        if self.max_extra_steps == 0:
            return _RolloutPathOutcome(
                stop_reason=RolloutStopReason.MAX_EXTRA_STEPS,
                end_node=current_node,
                end_created_node=start_created_node,
            )

        if self.stop_on_existing_node and not start_created_node:
            return _RolloutPathOutcome(
                stop_reason=RolloutStopReason.EXISTING_NODE,
                end_node=current_node,
                end_created_node=False,
            )

        rollout_step_index = 0
        end_created_node = start_created_node

        while self._has_remaining_rollout_decision_budget(rollout_step_index):
            if (
                report_terminal_status(current_node)
                if self.allocation_config is not None
                else _is_terminal_node(current_node)
            ):
                return _RolloutPathOutcome(
                    stop_reason=RolloutStopReason.TERMINAL,
                    end_node=current_node,
                    extra_edge_count=extra_edge_count,
                    traversal_count=traversal_count,
                    end_created_node=end_created_node,
                )

            resource_reason = (
                budget.continuation_stop_reason() if budget is not None else None
            )
            if resource_reason is not None:
                return _RolloutPathOutcome(
                    stop_reason=RolloutStopReason.RESOURCE_INTERRUPTED,
                    resource_stop_reason=resource_reason,
                    end_node=current_node,
                    extra_edge_count=extra_edge_count,
                    traversal_count=traversal_count,
                    end_created_node=end_created_node,
                )

            context = self._decision_context(
                current_node=current_node,
                rollout_step_index=rollout_step_index,
            )
            context_counts = _rollout_context_counts(context)
            if not context.legal_actions:
                return _RolloutPathOutcome(
                    stop_reason=RolloutStopReason.NO_LEGAL_ACTIONS,
                    end_node=current_node,
                    extra_edge_count=extra_edge_count,
                    traversal_count=traversal_count,
                    end_created_node=end_created_node,
                    end_legal_action_count=context_counts.legal_action_count,
                    end_openable_action_count=context_counts.openable_action_count,
                    end_opened_action_count=context_counts.opened_action_count,
                )

            action = self._choose_rollout_action(context)
            if action is None:
                return _RolloutPathOutcome(
                    stop_reason=RolloutStopReason.ACTION_SELECTOR_STOP,
                    end_node=current_node,
                    extra_edge_count=extra_edge_count,
                    traversal_count=traversal_count,
                    end_created_node=end_created_node,
                    end_legal_action_count=context_counts.legal_action_count,
                    end_openable_action_count=context_counts.openable_action_count,
                    end_opened_action_count=context_counts.opened_action_count,
                )

            if action in context.openable_actions:
                if not reserve_branch_opening(budget):
                    return _RolloutPathOutcome(
                        stop_reason=RolloutStopReason.BRANCH_BUDGET_EXHAUSTED,
                        end_node=current_node,
                        extra_edge_count=extra_edge_count,
                        traversal_count=traversal_count,
                        end_created_node=end_created_node,
                        end_legal_action_count=context_counts.legal_action_count,
                        end_openable_action_count=context_counts.openable_action_count,
                        end_opened_action_count=context_counts.opened_action_count,
                    )

                rollout_expansion = self.branch_opening_service.open_branch(
                    tree=tree,
                    parent_node=current_node,
                    branch=action,
                    tree_expansions=tree_expansions,
                )
                if budget is not None:
                    budget.record_node_creation(
                        created=rollout_expansion.creation_child_node
                    )
                touched_parent_nodes_by_id[current_node.id] = current_node
                report_builder.record_extra_edge(
                    rollout_depth=rollout_step_index + 1,
                    created_node=rollout_expansion.creation_child_node,
                )
                extra_edge_count += 1
                if (
                    budget is not None
                    and budget.observe_k64
                    and rollout_step_index == 63
                ):
                    horizon_observations.append(
                        _horizon_observation(tree, rollout_expansion.child_node)
                    )
                if continuation_edges is not None:
                    continuation_edges.append(
                        RolloutEdgeReport(
                            parent_node_id=rollout_node_id(current_node),
                            action=action,
                            child_node_id=rollout_node_id(rollout_expansion.child_node),
                            materialized=True,
                            created_node=rollout_expansion.creation_child_node,
                        )
                    )

                if (
                    self.stop_on_existing_node
                    and not rollout_expansion.creation_child_node
                ):
                    return _RolloutPathOutcome(
                        stop_reason=RolloutStopReason.EXISTING_NODE,
                        end_node=rollout_expansion.child_node,
                        extra_edge_count=extra_edge_count,
                        traversal_count=traversal_count,
                        end_created_node=rollout_expansion.creation_child_node,
                    )

                current_node = rollout_expansion.child_node
                end_created_node = rollout_expansion.creation_child_node
                rollout_step_index += 1
                continue

            if action in context.opened_actions:
                child_node = current_node.child_for_branch(action)
                if child_node is None:
                    raise _invalid_rollout_action_error(
                        action=action,
                        current_node=current_node,
                        context=context,
                    )
                if continuation_edges is not None:
                    continuation_edges.append(
                        RolloutEdgeReport(
                            parent_node_id=rollout_node_id(current_node),
                            action=action,
                            child_node_id=rollout_node_id(child_node),
                            materialized=False,
                            created_node=False,
                        )
                    )
                report_builder.record_traversal()
                traversal_count += 1
                if (
                    budget is not None
                    and budget.observe_k64
                    and rollout_step_index == 63
                ):
                    horizon_observations.append(_horizon_observation(tree, child_node))
                current_node = child_node
                end_created_node = False
                rollout_step_index += 1
                continue

            raise _invalid_rollout_action_error(
                action=action,
                current_node=current_node,
                context=context,
            )

        return _RolloutPathOutcome(
            stop_reason=(
                RolloutStopReason.TERMINAL
                if self.allocation_config is not None
                and report_terminal_status(current_node)
                else RolloutStopReason.MAX_EXTRA_STEPS
            ),
            end_node=current_node,
            extra_edge_count=extra_edge_count,
            traversal_count=traversal_count,
            end_created_node=end_created_node,
        )

    def _has_remaining_rollout_decision_budget(
        self,
        rollout_step_index: int,
    ) -> bool:
        """Return whether another rollout continuation decision may run."""
        return self.max_extra_steps is None or rollout_step_index < self.max_extra_steps

    def _decision_context(
        self,
        *,
        current_node: NodeT,
        rollout_step_index: int,
    ) -> RolloutDecisionContext[NodeT]:
        """Build a traversal-aware action-selection context."""
        legal_actions = tuple(
            legal_branch_keys(node=current_node, dynamics=self.dynamics)
        )
        opened_action_set = opened_branch_keys(current_node)
        opened_actions = tuple(
            action for action in legal_actions if action in opened_action_set
        )
        openable_actions = tuple(
            action for action in legal_actions if action not in opened_action_set
        )
        return RolloutDecisionContext(
            current_node=current_node,
            legal_actions=legal_actions,
            opened_actions=opened_actions,
            openable_actions=openable_actions,
            rollout_step_index=rollout_step_index,
        )

    def _choose_rollout_action(
        self,
        context: RolloutDecisionContext[NodeT],
    ) -> BranchKey | None:
        """Delegate action choice to the configured rollout action selector."""
        return self.rollout_action_selector.choose_action(context)


def _is_terminal_node(node_to_check: node.ITreeNode[Any]) -> bool:
    """Return whether the pre-existing rollout stop API marks the node terminal."""
    terminal = rollout_stop_terminal_status(node_to_check)
    return bool(terminal) if terminal is not None else False


def _horizon_observation(
    tree: trees.Tree[Any], node_to_observe: node.ITreeNode[Any]
) -> RolloutHorizonObservation:
    """Capture scalar K64 status without evaluating or changing the trajectory."""
    return RolloutHorizonObservation(
        node_id=rollout_node_id(node_to_observe),
        depth=rollout_node_depth(tree=tree, node_to_check=node_to_observe),
        is_terminal=report_terminal_status(node_to_observe),
    )


def _rollout_context_counts(
    context: RolloutDecisionContext[Any],
) -> _RolloutContextCounts:
    """Return count-only diagnostics from a rollout decision context."""
    return _RolloutContextCounts(
        legal_action_count=len(context.legal_actions),
        openable_action_count=len(context.openable_actions),
        opened_action_count=len(context.opened_actions),
    )


def _rollout_path_report(
    *,
    tree: trees.Tree[Any],
    start_node: Any,
    end_node: Any,
    extra_edge_count: int,
    traversal_count: int,
    stop_reason: RolloutStopReason,
    end_created_node: bool | None,
    end_legal_action_count: int | None,
    end_openable_action_count: int | None,
    end_opened_action_count: int | None,
) -> RolloutPathReport:
    """Build a stable public report for one rollout path."""
    initial_edge_count = 1
    total_edge_count = initial_edge_count + extra_edge_count
    end_is_terminal = report_terminal_status(end_node)
    return RolloutPathReport(
        start_node_id=rollout_node_id(start_node),
        start_depth=rollout_node_depth(tree=tree, node_to_check=start_node),
        end_node_id=rollout_node_id(end_node),
        end_depth=rollout_node_depth(tree=tree, node_to_check=end_node),
        initial_edge_count=initial_edge_count,
        extra_edge_count=extra_edge_count,
        traversal_count=traversal_count,
        total_edge_count=total_edge_count,
        stop_reason=stop_reason.value,
        end_is_terminal=end_is_terminal,
        end_is_exact=exact_value_status(end_node),
        end_legal_action_count=end_legal_action_count,
        end_openable_action_count=end_openable_action_count,
        end_opened_action_count=end_opened_action_count,
        end_non_opened_branch_count=non_opened_branch_count(end_node),
        end_was_existing_node=inverse_optional_bool(end_created_node),
        end_was_created_node=end_created_node,
        no_legal_actions_but_not_terminal=no_legal_actions_but_not_terminal(
            stop_reason=stop_reason,
            end_is_terminal=end_is_terminal,
        ),
    )


__all__ = [
    "InvalidRolloutActionError",
    "RolloutOpeningExpansionExecutor",
]
