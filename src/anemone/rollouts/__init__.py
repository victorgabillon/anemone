"""Deterministic materialized rollout expansion tools."""
# pylint: disable=duplicate-code

from .action_selector import (
    FirstLegalPreferOpenableActionSelector,
    FirstOpenableActionSelector,
    NoRolloutActionSelector,
    RandomLegalPreferOpenableActionSelector,
    RandomOpenableActionSelector,
    RolloutActionSelector,
    RolloutDecisionContext,
)
from .allocation import (
    RolloutAllocationConfig,
    RolloutAllocationContext,
    RolloutAllocator,
    ZipfRolloutAllocator,
    uniform_rollout_allocation,
)
from .executor import InvalidRolloutActionError, RolloutOpeningExpansionExecutor
from .report import (
    RolloutAllocationReport,
    RolloutEdgeReport,
    RolloutExpansionReport,
    RolloutHorizonObservation,
    RolloutPathReport,
    RolloutStopReason,
)

__all__ = [
    "FirstLegalPreferOpenableActionSelector",
    "FirstOpenableActionSelector",
    "InvalidRolloutActionError",
    "NoRolloutActionSelector",
    "RandomLegalPreferOpenableActionSelector",
    "RandomOpenableActionSelector",
    "RolloutActionSelector",
    "RolloutAllocationConfig",
    "RolloutAllocationContext",
    "RolloutAllocationReport",
    "RolloutAllocator",
    "RolloutDecisionContext",
    "RolloutEdgeReport",
    "RolloutExpansionReport",
    "RolloutHorizonObservation",
    "RolloutOpeningExpansionExecutor",
    "RolloutPathReport",
    "RolloutStopReason",
    "ZipfRolloutAllocator",
    "uniform_rollout_allocation",
]
