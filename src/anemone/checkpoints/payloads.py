"""Typed payloads for Anemone search-runtime checkpoints."""

# pylint: disable=duplicate-code

from dataclasses import dataclass, field
from typing import Literal, TypedDict

from ._protocols import CheckpointStateSummary

CHECKPOINT_FORMAT_VERSION = 3


def _empty_linoo_candidate_payloads() -> list[LinooCandidateCheckpointPayload]:
    """Return an empty typed list of serialized Linoo candidates."""
    return []


def _empty_linoo_depth_stats_payloads() -> list[LinooDepthStatsCheckpointPayload]:
    """Return an empty typed list of serialized Linoo depth stats."""
    return []


def _empty_linoo_node_state_payloads() -> list[LinooNodeStateCheckpointPayload]:
    """Return an empty typed list of serialized Linoo node states."""
    return []


def _empty_linoo_candidates_by_depth_payloads() -> list[
    LinooCandidatesByDepthCheckpointPayload
]:
    """Return an empty typed list of serialized Linoo candidate buckets."""
    return []


class EnumAtomPayload(TypedDict):
    """Explicit tagged payload that preserves Enum members across checkpoints."""

    type: Literal["enum"]
    module: str
    qualname: str
    name: str


class TupleAtomPayload(TypedDict):
    """Explicit tagged payload that preserves tuple atoms across checkpoints."""

    type: Literal["tuple"]
    items: list[CheckpointAtomPayload]


type CheckpointAtomPayload = (
    bool | int | float | str | EnumAtomPayload | TupleAtomPayload | None
)


def _empty_checkpoint_atoms() -> list[CheckpointAtomPayload]:
    """Return a typed empty checkpoint-atom list."""
    return []


@dataclass(frozen=True, slots=True)
class SerializedOverEventPayload:
    """Serialized terminal-outcome metadata carried by a ``Value``."""

    outcome: str
    termination: CheckpointAtomPayload = None
    winner: CheckpointAtomPayload = None


@dataclass(frozen=True, slots=True)
class SerializedValuePayload:
    """Serialized checkpoint form of a ``valanga.evaluations.Value``."""

    score: float
    certainty: str
    over_event: SerializedOverEventPayload | None = None
    line: list[CheckpointAtomPayload] | None = None


@dataclass(frozen=True, slots=True)
class BranchOrderingCheckpointPayload:
    """Serialized branch-ordering cache entry for one child branch."""

    branch_key: CheckpointAtomPayload
    primary_score: float
    tactical_tiebreak: int
    stable_tiebreak_id: int


def _empty_branch_ordering_payloads() -> list[BranchOrderingCheckpointPayload]:
    """Return a typed empty branch-ordering payload list."""
    return []


@dataclass(slots=True)
class DecisionOrderingCheckpointPayload:
    """Serialized decision-ordering cache for one node."""

    branch_ordering: list[BranchOrderingCheckpointPayload] = field(
        default_factory=_empty_branch_ordering_payloads
    )


@dataclass(slots=True)
class PrincipalVariationCheckpointPayload:
    """Serialized principal-variation state for one node."""

    best_branch_sequence: list[CheckpointAtomPayload] = field(
        default_factory=_empty_checkpoint_atoms
    )
    pv_version: int = 0
    cached_best_child_version: int | None = None


@dataclass(slots=True)
class BranchFrontierCheckpointPayload:
    """Serialized branch-frontier membership for one node."""

    frontier_branches: list[CheckpointAtomPayload] = field(
        default_factory=_empty_checkpoint_atoms
    )


@dataclass(slots=True)
class BackupRuntimeCheckpointPayload:
    """Serialized conservative backup-runtime cache for one node."""

    best_branch: CheckpointAtomPayload | None = None
    second_best_branch: CheckpointAtomPayload | None = None
    exact_child_count: int = 0
    selected_child_pv_version: int | None = None
    is_initialized: bool = False


@dataclass(slots=True)
class NodeEvaluationCheckpointPayload:
    """Serialized value/evaluation runtime attached to one node."""

    direct_value: SerializedValuePayload | None = None
    direct_evaluation_version: int | None = None
    backed_up_value: SerializedValuePayload | None = None
    decision_ordering: DecisionOrderingCheckpointPayload | None = None
    principal_variation: PrincipalVariationCheckpointPayload | None = None
    branch_frontier: BranchFrontierCheckpointPayload | None = None
    backup_runtime: BackupRuntimeCheckpointPayload | None = None


@dataclass(slots=True)
class ExplorationIndexCheckpointPayload:
    """Serialized placeholder for exploration-index runtime state."""

    kind: str | None = None
    payload: object | None = None


@dataclass(frozen=True, slots=True)
class AnchorCheckpointStatePayload:
    """Checkpoint state payload holding one full anchor snapshot reference."""

    anchor_ref: object
    state_summary: CheckpointStateSummary | None = None


@dataclass(frozen=True, slots=True)
class DeltaCheckpointStatePayload:
    """Checkpoint state payload holding one child delta from its parent."""

    state_parent_node_id: int
    state_parent_branch: CheckpointAtomPayload | None
    delta_ref: object
    state_summary: CheckpointStateSummary | None = None


type CheckpointNodeStatePayload = (
    AnchorCheckpointStatePayload | DeltaCheckpointStatePayload
)


@dataclass(frozen=True, slots=True)
class LinkedChildCheckpointPayload:
    """Serialized parent-child edge keyed by one checkpoint atom payload."""

    branch_key: CheckpointAtomPayload
    child_node_id: int


def _empty_linked_children() -> list[LinkedChildCheckpointPayload]:
    """Return a typed empty linked-child payload list."""
    return []


@dataclass(slots=True)
class AlgorithmNodeCheckpointPayload:
    """Serialized runtime/search payload for one algorithm node.

    ``state_payload`` is opaque checkpoint data supplied by the domain-side
    incremental checkpoint codec. Anemone records whether the node is an
    anchor snapshot or a delta from a codec-valid state parent edge, while the
    representative graph parent fields describe the first runtime parent and
    its stable first branch, independently of the codec parent. Outgoing links
    retain runtime iteration order; ``parent_node_order`` stores incoming order
    only for multi-parent nodes. The actual state payload remains domain-defined.
    """

    node_id: int
    parent_node_id: int | None
    branch_from_parent: CheckpointAtomPayload | None
    depth: int
    state_payload: CheckpointNodeStatePayload
    generated_all_branches: bool
    unopened_branches: list[CheckpointAtomPayload] = field(
        default_factory=_empty_checkpoint_atoms
    )
    linked_children: list[LinkedChildCheckpointPayload] = field(
        default_factory=_empty_linked_children
    )
    evaluation: NodeEvaluationCheckpointPayload | None = None
    exploration_index: ExplorationIndexCheckpointPayload | None = None
    parent_node_order: list[int] | None = None


def _empty_algorithm_node_payloads() -> list[AlgorithmNodeCheckpointPayload]:
    """Return a typed empty algorithm-node payload list."""
    return []


@dataclass(slots=True)
class TreeCheckpointPayload:
    """Serialized structural/search payload for one tree."""

    root_node_id: int
    nodes: list[AlgorithmNodeCheckpointPayload] = field(
        default_factory=_empty_algorithm_node_payloads
    )


@dataclass(slots=True)
class TreeExpansionCheckpointPayload:
    """Serialized selector-visible record for one recent tree expansion."""

    child_node_id: int
    parent_node_id: int | None
    branch_key: CheckpointAtomPayload | None
    creation_child_node: bool


def _empty_tree_expansion_payloads() -> list[TreeExpansionCheckpointPayload]:
    """Return a typed empty tree-expansion payload list."""
    return []


@dataclass(slots=True)
class TreeExpansionsCheckpointPayload:
    """Serialized selector-visible expansion records from the latest iteration."""

    expansions_with_node_creation: list[TreeExpansionCheckpointPayload] = field(
        default_factory=_empty_tree_expansion_payloads
    )
    expansions_without_node_creation: list[TreeExpansionCheckpointPayload] = field(
        default_factory=_empty_tree_expansion_payloads
    )


@dataclass(slots=True)
class LinooDepthStatsCheckpointPayload:
    """Serialized Linoo depth-accounting bucket."""

    depth: int
    total_nodes: int
    opened_count: int
    frontier_count: int
    terminal_count: int
    exact_count: int
    uncached_terminal_candidates: int
    non_openable_count: int


@dataclass(slots=True)
class LinooNodeStateCheckpointPayload:
    """Serialized Linoo classification for one live tree node."""

    node_id: int
    depth: int
    status: str


@dataclass(slots=True)
class LinooCandidateCheckpointPayload:
    """Serialized Linoo candidate heap entry without live node pointers."""

    node_id: int
    depth: int
    priority: float
    version: int


@dataclass(slots=True)
class LinooCandidatesByDepthCheckpointPayload:
    """Serialized Linoo candidate heap entries for one frontier depth."""

    depth: int
    candidates: list[LinooCandidateCheckpointPayload] = field(
        default_factory=_empty_linoo_candidate_payloads
    )


@dataclass(slots=True)
class LinooSelectorCheckpointPayload:
    """Linoo runtime cache and persistent depth-selection count.

    Legacy payloads omit the additive counter and resume from zero. Their
    unpublished alternating parity cannot be reconstructed from other fields.
    """

    type: Literal["linoo"] = "linoo"
    version: int = 1
    depth_stats: list[LinooDepthStatsCheckpointPayload] = field(
        default_factory=_empty_linoo_depth_stats_payloads
    )
    node_states: list[LinooNodeStateCheckpointPayload] = field(
        default_factory=_empty_linoo_node_state_payloads
    )
    candidates_by_depth: list[LinooCandidatesByDepthCheckpointPayload] = field(
        default_factory=_empty_linoo_candidates_by_depth_payloads
    )
    last_selected_node_id: int | None = None
    selection_step_count: int = 0

    def __post_init__(self) -> None:
        """Reject counters that cannot represent completed depth selections."""
        _validate_linoo_selection_step_count(self.selection_step_count)


def _validate_linoo_selection_step_count(value: object) -> None:
    """Validate an optional field supplied by untyped checkpoint decoders."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        message = "selection_step_count must be a nonnegative integer"
        raise ValueError(message)


type SelectorCheckpointPayload = LinooSelectorCheckpointPayload


@dataclass(slots=True)
class SearchRuntimeCheckpointPayload:
    """Top-level runtime checkpoint payload for a search session."""

    evaluator_version: int
    tree: TreeCheckpointPayload
    format_version: int = CHECKPOINT_FORMAT_VERSION
    rng_state: object | None = None
    latest_tree_expansions: TreeExpansionsCheckpointPayload | None = None
    selector_state: SelectorCheckpointPayload | None = None
    rollout_rng_state: object | None = None
    allocation_rng_state: object | None = None


__all__ = [
    "CHECKPOINT_FORMAT_VERSION",
    "AlgorithmNodeCheckpointPayload",
    "AnchorCheckpointStatePayload",
    "BackupRuntimeCheckpointPayload",
    "BranchFrontierCheckpointPayload",
    "BranchOrderingCheckpointPayload",
    "CheckpointAtomPayload",
    "CheckpointNodeStatePayload",
    "CheckpointStateSummary",
    "DecisionOrderingCheckpointPayload",
    "DeltaCheckpointStatePayload",
    "EnumAtomPayload",
    "ExplorationIndexCheckpointPayload",
    "LinkedChildCheckpointPayload",
    "LinooCandidateCheckpointPayload",
    "LinooCandidatesByDepthCheckpointPayload",
    "LinooDepthStatsCheckpointPayload",
    "LinooNodeStateCheckpointPayload",
    "LinooSelectorCheckpointPayload",
    "NodeEvaluationCheckpointPayload",
    "PrincipalVariationCheckpointPayload",
    "SearchRuntimeCheckpointPayload",
    "SelectorCheckpointPayload",
    "SerializedOverEventPayload",
    "SerializedValuePayload",
    "TreeCheckpointPayload",
    "TreeExpansionCheckpointPayload",
    "TreeExpansionsCheckpointPayload",
    "TupleAtomPayload",
]
