"""Allocate distinct initial actions without evaluating their children."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from itertools import groupby
from math import isfinite
from random import Random
from typing import Any, Protocol, cast

from valanga import BranchKey

from anemone.node_selector.notations_and_statics import zipf_sample_without_replacement
from anemone.nodes.itree_node import ITreeNode


@dataclass(frozen=True, slots=True)
class RolloutAllocationConfig:
    """Opt into opening the whole batch before allocating continuations."""

    count: int = 1
    random_seed: int | None = None

    def __post_init__(self) -> None:
        """Reject ambiguous or negative continuation counts."""
        # Untyped configuration can supply a value outside the annotated int type.
        if (
            isinstance(self.count, bool)
            or not isinstance(cast("object", self.count), int)
            or self.count < 0
        ):
            message = "allocation count must be a nonnegative integer"
            raise ValueError(message)


@dataclass(frozen=True, slots=True)
class RolloutAllocationContext[NodeT: ITreeNode[Any] = ITreeNode[Any]]:
    """Transient parent access and ordered candidates from actual initial openings.

    The parent is borrowed for this call only. Callers must not mutate the graph
    or rely on direct evaluations of the newly opened children.
    """

    parent_node: NodeT
    candidate_actions: tuple[BranchKey, ...]
    count: int


class RolloutAllocator[NodeT: ITreeNode[Any] = ITreeNode[Any]](Protocol):
    """Choose at most ``count`` distinct candidate actions, using the supplied RNG."""

    def __call__(
        self, context: RolloutAllocationContext[NodeT], random_generator: Random, /
    ) -> tuple[BranchKey, ...]:
        """Return a subset; execution order is randomized separately."""
        ...


def uniform_rollout_allocation[NodeT: ITreeNode[Any]](
    context: RolloutAllocationContext[NodeT], random_generator: Random
) -> tuple[BranchKey, ...]:
    """Sample distinct actions uniformly, saturating at the candidate count."""
    return tuple(
        random_generator.sample(
            context.candidate_actions,
            min(context.count, len(context.candidate_actions)),
        )
    )


@dataclass(frozen=True, slots=True)
class ZipfRolloutAllocator[NodeT: ITreeNode[Any] = ITreeNode[Any]]:
    """Sample fixed rank weights 1/rank without replacement.

    One score call per parent permits batched inference outside Anemone. Larger
    scores rank first; equal-score groups are shuffled with the supplied RNG,
    without comparing branch keys. Distinct scores consume no ranking RNG draws.
    Scores must cover exactly the candidates and must be finite.
    """

    action_scores: Callable[
        [RolloutAllocationContext[NodeT]], Mapping[BranchKey, float]
    ]

    def __call__(
        self, context: RolloutAllocationContext[NodeT], random_generator: Random
    ) -> tuple[BranchKey, ...]:
        """Rank once and sample using original ranks throughout the draw."""
        if not context.candidate_actions or context.count == 0:
            return ()
        scores = self.action_scores(context)
        if set(scores) != set(context.candidate_actions) or not all(
            isfinite(score) for score in scores.values()
        ):
            message = "Zipf scores must be finite and cover exactly the candidates"
            raise ValueError(message)
        ordered = sorted(context.candidate_actions, key=lambda action: -scores[action])
        ranked: list[BranchKey] = []
        for _, group in groupby(ordered, key=scores.__getitem__):
            tied = list(group)
            if len(tied) > 1:
                random_generator.shuffle(tied)
            ranked.extend(tied)
        return tuple(
            zipf_sample_without_replacement(ranked, context.count, random_generator)
        )


def allocate_rollout_actions[NodeT: ITreeNode[Any]](
    allocator: RolloutAllocator[NodeT],
    context: RolloutAllocationContext[NodeT],
    random_generator: Random,
) -> tuple[BranchKey, ...]:
    """Validate the entire allocation before any continuation, then shuffle it."""
    selected = allocator(context, random_generator)
    # Untyped callbacks can violate the protocol's declared return type.
    if not isinstance(cast("object", selected), tuple):
        message = "rollout allocator must return a tuple of actions"
        raise TypeError(message)
    if len(selected) > context.count:
        message = "rollout allocator exceeded the allocation count"
        raise ValueError(message)
    seen: set[BranchKey] = set()
    for action in selected:
        if action not in context.candidate_actions or action in seen:
            message = f"duplicate or unknown allocated action: {action!r}"
            raise ValueError(message)
        seen.add(action)
    execution_order = list(selected)
    random_generator.shuffle(execution_order)
    return tuple(execution_order)
