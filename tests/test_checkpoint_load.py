"""Tests for restoring live search runtimes from checkpoint payloads."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from random import Random
from typing import Any, Self, cast

import pytest
import valanga
from valanga import (
    BranchKey,
    Color,
    Outcome,
    OverEvent,
    State,
    StateModifications,
    StateTag,
)
from valanga.evaluations import Certainty

import anemone.checkpoints.build as checkpoint_build_module
from anemone import SearchArgs, create_search, create_search_with_tree_eval_factory
from anemone.checkpoints import (
    AlgorithmNodeCheckpointPayload,
    AnchorCheckpointStatePayload,
    DeltaCheckpointStatePayload,
    SearchRuntimeCheckpointPayload,
    TreeCheckpointPayload,
    build_search_checkpoint_payload,
    load_search_from_checkpoint_payload,
)
from anemone.checkpoints.build import (
    _delta_reuse_matches_parent,
)
from anemone.checkpoints.load import _checkpoint_summary_tag, _create_state_resolver
from anemone.checkpoints.state_handles import (
    CheckpointBackedStateHandle,
    CheckpointStateResolver,
    DenseCheckpointPayloadStore,
    DictCheckpointPayloadStore,
    checkpoint_payload_for_reuse_or_none,
    payload_for_node_id_or_none,
)
from anemone.checkpoints.value_serialization import (
    serialize_checkpoint_atom,
    serialize_value,
)
from anemone.indices.node_indices.index_types import IndexComputationType
from anemone.node_evaluation.common import canonical_value
from anemone.node_evaluation.tree.single_agent.factory import NodeMaxEvaluationFactory
from anemone.node_selector.composed.args import ComposedNodeSelectorArgs
from anemone.node_selector.linoo import LinooArgs
from anemone.node_selector.node_selector_types import NodeSelectorType
from anemone.node_selector.opening_instructions import OpeningType
from anemone.node_selector.priority_check.noop_args import NoPriorityCheckArgs
from anemone.node_selector.uniform.uniform import UniformArgs
from anemone.progress_monitor.progress_monitor import (
    StoppingCriterionTypes,
    TreeBranchLimitArgs,
)
from anemone.recommender_rule.recommender_rule import SoftmaxRule
from anemone.utils.logger import anemone_logger, checkpoint_logger
from tests.fake_yaml_game import (
    FakeYamlDynamics,
    FakeYamlState,
    MasterStateValueEvaluatorFromYaml,
)


class _ConcreteFakeYamlState(FakeYamlState):
    """Concrete test state satisfying the abstract ``State`` surface."""

    def pprint(self) -> str:
        """Return a small human-readable representation for test diagnostics."""
        return str(self.node_id)


@dataclass(frozen=True, slots=True)
class _FakeCheckpointStateSummary:
    """Small typed summary object used by fake incremental codecs."""

    tag: int
    node_id: int


@dataclass(frozen=True, slots=True)
class _FakeCheckpointStateSummaryWithStateTag:
    """Summary variant storing the tag under ``state_tag``."""

    state_tag: int
    node_id: int


class _FakeIncrementalStateCheckpointCodec:
    """Tiny incremental checkpoint codec used by restore tests."""

    def __init__(self, children_by_id: dict[int, list[int]]) -> None:
        """Store the domain graph needed to rebuild fake states."""
        self._children_by_id = children_by_id
        self.dumped_anchor_node_ids: list[int] = []
        self.dumped_delta_items: list[tuple[int, int, object | None]] = []
        self.dumped_summary_node_ids: list[int] = []
        self.loaded_anchor_node_ids: list[int] = []
        self.applied_delta_items: list[tuple[int, int, object | None]] = []

    def dump_anchor_ref(self, state: FakeYamlState) -> object:
        """Return an opaque anchor snapshot produced outside Anemone."""
        self.dumped_anchor_node_ids.append(state.node_id)
        return {
            "kind": "anchor",
            "node_id": state.node_id,
            "turn": state.turn.name,
        }

    def dump_delta_from_parent(
        self,
        *,
        parent_state: FakeYamlState,
        child_state: FakeYamlState,
        branch_from_parent: object | None = None,
    ) -> object:
        """Return an opaque delta from one parent state to its child."""
        self.dumped_delta_items.append(
            (parent_state.node_id, child_state.node_id, branch_from_parent)
        )
        return {
            "kind": "delta",
            "parent_node_id": parent_state.node_id,
            "child_node_id": child_state.node_id,
            "branch_from_parent": branch_from_parent,
            "turn": child_state.turn.name,
        }

    def load_anchor_ref(self, anchor_ref: object) -> _ConcreteFakeYamlState:
        """Rebuild a fake domain state from one external anchor reference."""
        data = cast("dict[str, object]", anchor_ref)
        node_id = cast("int", data["node_id"])
        self.loaded_anchor_node_ids.append(node_id)
        return _ConcreteFakeYamlState(
            node_id=node_id,
            children_by_id=self._children_by_id,
            turn=Color[cast("str", data["turn"])],
        )

    def load_child_from_delta(
        self,
        *,
        parent_state: FakeYamlState,
        delta_ref: object,
        branch_from_parent: object | None = None,
    ) -> _ConcreteFakeYamlState:
        """Rebuild one child state by applying a delta to its parent state."""
        data = cast("dict[str, object]", delta_ref)
        parent_node_id = cast("int", data["parent_node_id"])
        child_node_id = cast("int", data["child_node_id"])
        assert parent_state.node_id == parent_node_id
        assert data["branch_from_parent"] == branch_from_parent
        self.applied_delta_items.append(
            (parent_node_id, child_node_id, branch_from_parent)
        )
        return _ConcreteFakeYamlState(
            node_id=child_node_id,
            children_by_id=self._children_by_id,
            turn=Color[cast("str", data["turn"])],
        )

    def dump_state_summary(self, state: FakeYamlState) -> _FakeCheckpointStateSummary:
        """Return lightweight checkpoint metadata for one fake state."""
        self.dumped_summary_node_ids.append(state.node_id)
        return _FakeCheckpointStateSummary(tag=state.tag, node_id=state.node_id)

    def reset_counters(self) -> None:
        """Reset all call counters without changing codec behavior."""
        self.dumped_anchor_node_ids.clear()
        self.dumped_delta_items.clear()
        self.dumped_summary_node_ids.clear()
        self.loaded_anchor_node_ids.clear()
        self.applied_delta_items.clear()


class _SelectiveDeltaCheckpointCodec(_FakeIncrementalStateCheckpointCodec):
    """Fake codec that can reject delta export for selected parent-child pairs."""

    def __init__(
        self,
        children_by_id: dict[int, list[int]],
        invalid_pairs: set[tuple[int, int]],
    ) -> None:
        """Initialize the codec with its domain graph and rejected pairs."""
        super().__init__(children_by_id)
        self.invalid_pairs = invalid_pairs

    def dump_delta_from_parent(
        self,
        *,
        parent_state: FakeYamlState,
        child_state: FakeYamlState,
        branch_from_parent: object | None = None,
    ) -> object:
        """Reject configured parent-child pairs and delegate all others."""
        if (parent_state.node_id, child_state.node_id) in self.invalid_pairs:
            error_message = "delta rejected for this state parent"
            raise ValueError(error_message)
        return super().dump_delta_from_parent(
            parent_state=parent_state,
            child_state=child_state,
            branch_from_parent=branch_from_parent,
        )


class _CountingStateValueEvaluator(MasterStateValueEvaluatorFromYaml):
    """Fake evaluator that records whether restore triggered evaluation."""

    def __init__(self, value_by_id: dict[int, float]) -> None:
        """Initialize the evaluator with a call counter."""
        super().__init__(value_by_id)
        self.evaluated_items_count = 0

    def evaluate_batch_items(self, items: Any) -> Any:
        """Count evaluated batch items before delegating to the fake evaluator."""
        self.evaluated_items_count += len(items)
        return super().evaluate_batch_items(items)


@dataclass(slots=True)
class _FakeStateRepresentation:
    """Minimal evaluator-side representation used for restore-contract tests."""

    node_id: int

    def get_evaluator_input(self, state: FakeYamlState) -> tuple[int, int]:
        """Return a tiny deterministic payload for optional evaluator callers."""
        return (self.node_id, state.node_id)


class _TrackingRepresentationFactory:
    """Record which nodes build evaluator-side representations."""

    def __init__(self) -> None:
        """Initialize the representation creation log."""
        self.created_for_node_ids: list[int] = []

    def create_from_transition(
        self,
        state: FakeYamlState,
        previous_state_representation: _FakeStateRepresentation | None,
        modifications: StateModifications | None,
    ) -> _FakeStateRepresentation:
        """Record one representation creation and return a tiny test object."""
        del previous_state_representation, modifications
        self.created_for_node_ids.append(state.node_id)
        return _FakeStateRepresentation(node_id=state.node_id)


_CHILDREN_BY_ID = {
    0: [1, 2],
    1: [3],
    2: [4],
    3: [],
    4: [],
}

_DAG_CHILDREN_BY_ID = {
    0: [1, 2],
    1: [3],
    2: [3],
    3: [],
}

type _TupleBranch = tuple[int, int, int, int]

_TUPLE_BRANCH_CHILDREN_BY_ID = {
    0: [((1, 2, 3, 4), 1), ((5, 6, 7, 8), 2)],
    1: [],
    2: [],
}


class _TupleBranchKeyGenerator:
    """Simple branch-key generator that yields tuple branch labels in order."""

    sort_branch_keys: bool = False

    def __init__(self, keys: list[_TupleBranch]) -> None:
        """Store the tuple branch keys exposed by one test state."""
        self._keys = keys
        self._index = 0

    @property
    def all_generated_keys(self) -> list[_TupleBranch]:
        """Return the full ordered key list for checkpoint consumers."""
        return list(self._keys)

    def __iter__(self) -> Self:
        """Reset iteration state before yielding branch keys."""
        self._index = 0
        return self

    def __next__(self) -> _TupleBranch:
        """Yield the next tuple branch key."""
        if self._index >= len(self._keys):
            raise StopIteration
        key = self._keys[self._index]
        self._index += 1
        return key

    def more_than_one(self) -> bool:
        """Report whether this generator exposes multiple keys."""
        return len(self._keys) > 1

    def get_all(self) -> list[_TupleBranch]:
        """Return all tuple branch keys without advancing iteration state."""
        return list(self._keys)

    def copy_with_reset(self) -> _TupleBranchKeyGenerator:
        """Return an equivalent generator rewound to the first key."""
        return _TupleBranchKeyGenerator(list(self._keys))


@dataclass(slots=True)
class _TupleBranchState(State):
    """Small test state whose outgoing branches are tuple labels."""

    node_id: int
    children_by_id: dict[int, list[tuple[_TupleBranch, int]]]
    turn: Color = Color.WHITE

    @property
    def tag(self) -> StateTag:
        """Return the stable integer state tag used by the evaluator."""
        return int(self.node_id)

    @property
    def branch_keys(self) -> _TupleBranchKeyGenerator:
        """Expose tuple branch labels in their configured order."""
        return _TupleBranchKeyGenerator(
            [branch for branch, _ in self.children_by_id.get(self.node_id, [])]
        )

    def branch_name_from_key(self, key: BranchKey) -> str:
        """Return a readable tuple-branch edge label for diagnostics."""
        return f"{self.node_id}->{key!r}"

    def is_game_over(self) -> bool:
        """Report whether this state has any outgoing tuple branches left."""
        return len(self.children_by_id.get(self.node_id, [])) == 0

    def copy(self, stack: bool, deep_copy_legal_moves: bool = True) -> Self:
        """Return a shallow copy compatible with the Valanga state contract."""
        del stack, deep_copy_legal_moves
        return _TupleBranchState(
            node_id=self.node_id,
            children_by_id=self.children_by_id,
            turn=self.turn,
        )

    def step(self, branch_key: BranchKey) -> StateModifications | None:
        """Mutate in place by following one tuple-labeled edge."""
        self.node_id = self._child_id_from_branch(branch_key)
        self.turn = Color.BLACK if self.turn == Color.WHITE else Color.WHITE
        return None

    def _child_id_from_branch(self, branch_key: BranchKey) -> int:
        """Resolve a tuple branch label to its configured child node id."""
        if not isinstance(branch_key, tuple):
            error_message = f"branch_key must be a tuple label, got {type(branch_key)}: {branch_key!r}"
            raise TypeError(error_message)

        for candidate_branch, child_id in self.children_by_id.get(self.node_id, []):
            if candidate_branch == branch_key:
                return child_id

        error_message = f"Invalid tuple branch {branch_key!r} for node {self.node_id}."
        raise ValueError(error_message)


class _TupleBranchDynamics:
    """Minimal search dynamics for tuple-branch checkpoint tests."""

    __anemone_search_dynamics__ = True

    def legal_actions(self, state: _TupleBranchState) -> _TupleBranchKeyGenerator:
        """Return the tuple branch keys currently available from this state."""
        return state.branch_keys

    def step(
        self, state: _TupleBranchState, action: BranchKey, *, depth: int
    ) -> valanga.Transition[_TupleBranchState]:
        """Return the next state reached by one tuple branch label."""
        del depth
        child_id = state._child_id_from_branch(action)
        next_turn = Color.BLACK if state.turn == Color.WHITE else Color.WHITE
        next_state = _TupleBranchState(
            node_id=child_id,
            children_by_id=state.children_by_id,
            turn=next_turn,
        )
        return valanga.Transition(
            next_state=next_state,
            modifications=None,
            is_over=next_state.is_game_over(),
            over_event=None,
            info={},
        )

    def action_name(self, state: _TupleBranchState, action: BranchKey) -> str:
        """Return a stable string form for one tuple branch label."""
        return state.branch_name_from_key(action)

    def action_from_name(self, state: _TupleBranchState, name: str) -> BranchKey:
        """Resolve a tuple branch label from its diagnostic string form."""
        del state
        for branch, _child_id in _TUPLE_BRANCH_CHILDREN_BY_ID[0]:
            if repr(branch) == name or f"0->{branch!r}" == name:
                return branch
        error_message = f"Unknown tuple branch name {name!r}."
        raise ValueError(error_message)


class _TupleBranchStateCheckpointCodec:
    """Incremental checkpoint codec for the tuple-branch fake domain."""

    def dump_anchor_ref(self, state: _TupleBranchState) -> object:
        """Return an opaque anchor snapshot produced outside Anemone."""
        return {
            "kind": "anchor",
            "node_id": state.node_id,
            "turn": state.turn.name,
        }

    def dump_delta_from_parent(
        self,
        *,
        parent_state: _TupleBranchState,
        child_state: _TupleBranchState,
        branch_from_parent: object | None = None,
    ) -> object:
        """Return an opaque delta from a tuple-branch parent to its child."""
        return {
            "kind": "delta",
            "parent_node_id": parent_state.node_id,
            "child_node_id": child_state.node_id,
            "branch_from_parent": branch_from_parent,
            "turn": child_state.turn.name,
        }

    def load_anchor_ref(self, anchor_ref: object) -> _TupleBranchState:
        """Rebuild a tuple-branch state from one external anchor reference."""
        data = cast("dict[str, object]", anchor_ref)
        return _TupleBranchState(
            node_id=cast("int", data["node_id"]),
            children_by_id=_TUPLE_BRANCH_CHILDREN_BY_ID,
            turn=Color[cast("str", data["turn"])],
        )

    def load_child_from_delta(
        self,
        *,
        parent_state: _TupleBranchState,
        delta_ref: object,
        branch_from_parent: object | None = None,
    ) -> _TupleBranchState:
        """Rebuild a tuple-branch child state from a parent state plus delta."""
        del parent_state
        data = cast("dict[str, object]", delta_ref)
        assert data["branch_from_parent"] == branch_from_parent
        return _TupleBranchState(
            node_id=cast("int", data["child_node_id"]),
            children_by_id=_TUPLE_BRANCH_CHILDREN_BY_ID,
            turn=Color[cast("str", data["turn"])],
        )


def _values_for(children_by_id: dict[int, list[int]]) -> dict[int, float]:
    """Return deterministic values for every fake graph node."""
    return {node_id: float(node_id) for node_id in children_by_id}


def _build_args(
    *,
    index_computation: IndexComputationType | None = None,
) -> SearchArgs:
    """Return a deterministic search configuration for restore tests."""
    return SearchArgs(
        node_selector=ComposedNodeSelectorArgs(
            type=NodeSelectorType.COMPOSED,
            priority=NoPriorityCheckArgs(type=NodeSelectorType.PRIORITY_NOOP),
            base=UniformArgs(type=NodeSelectorType.UNIFORM),
        ),
        opening_type=OpeningType.ALL_CHILDREN,
        stopping_criterion=TreeBranchLimitArgs(
            type=StoppingCriterionTypes.TREE_BRANCH_LIMIT,
            tree_branch_limit=10,
        ),
        recommender_rule=SoftmaxRule(type="softmax", temperature=1.0),
        index_computation=index_computation,
    )


def _build_linoo_args() -> SearchArgs:
    """Return a single-agent Linoo configuration for selector checkpoint tests."""
    return SearchArgs(
        node_selector=ComposedNodeSelectorArgs(
            type=NodeSelectorType.COMPOSED,
            priority=NoPriorityCheckArgs(type=NodeSelectorType.PRIORITY_NOOP),
            base=LinooArgs(type=NodeSelectorType.LINOO),
        ),
        opening_type=OpeningType.ALL_CHILDREN,
        stopping_criterion=TreeBranchLimitArgs(
            type=StoppingCriterionTypes.TREE_BRANCH_LIMIT,
            tree_branch_limit=10,
        ),
        recommender_rule=SoftmaxRule(type="softmax", temperature=1.0),
    )


def _build_runtime(
    *,
    children_by_id: dict[int, list[int]] = _CHILDREN_BY_ID,
    index_computation: IndexComputationType | None = None,
) -> Any:
    """Build one small real search runtime over the fake YAML domain."""
    starting_state = _ConcreteFakeYamlState(
        node_id=0,
        children_by_id=children_by_id,
        turn=Color.WHITE,
    )
    return create_search(
        state_type=_ConcreteFakeYamlState,
        dynamics=FakeYamlDynamics(),
        starting_state=starting_state,
        args=_build_args(index_computation=index_computation),
        random_generator=Random(0),
        master_state_value_evaluator=MasterStateValueEvaluatorFromYaml(
            _values_for(children_by_id)
        ),
        state_representation_factory=None,
    )


def _build_linoo_runtime() -> Any:
    """Build one small real single-agent runtime using Linoo."""
    starting_state = _ConcreteFakeYamlState(
        node_id=0,
        children_by_id=_CHILDREN_BY_ID,
        turn=Color.WHITE,
    )
    return create_search_with_tree_eval_factory(
        state_type=_ConcreteFakeYamlState,
        dynamics=FakeYamlDynamics(),
        starting_state=starting_state,
        args=_build_linoo_args(),
        random_generator=Random(0),
        master_state_evaluator=MasterStateValueEvaluatorFromYaml(
            _values_for(_CHILDREN_BY_ID)
        ),
        state_representation_factory=None,
        node_tree_evaluation_factory=NodeMaxEvaluationFactory(),
    )


def _roundtrip_runtime(
    runtime: Any,
    *,
    children_by_id: dict[int, list[int]] = _CHILDREN_BY_ID,
    index_computation: IndexComputationType | None = None,
) -> Any:
    """Export and restore one runtime using the fake incremental codec."""
    codec = _FakeIncrementalStateCheckpointCodec(children_by_id)
    payload = build_search_checkpoint_payload(runtime, state_codec=codec)
    return load_search_from_checkpoint_payload(
        payload,
        state_codec=codec,
        dynamics=FakeYamlDynamics(),
        args=_build_args(index_computation=index_computation),
        state_type=_ConcreteFakeYamlState,
        master_state_value_evaluator=MasterStateValueEvaluatorFromYaml(
            _values_for(children_by_id)
        ),
        random_generator=Random(0),
        state_representation_factory=None,
    )


def _load_runtime_from_payload(
    payload: SearchRuntimeCheckpointPayload,
    *,
    state_codec: _FakeIncrementalStateCheckpointCodec,
    children_by_id: dict[int, list[int]] = _CHILDREN_BY_ID,
    index_computation: IndexComputationType | None = None,
) -> Any:
    """Restore one fake runtime from an existing checkpoint payload."""
    return load_search_from_checkpoint_payload(
        payload,
        state_codec=state_codec,
        dynamics=FakeYamlDynamics(),
        args=_build_args(index_computation=index_computation),
        state_type=_ConcreteFakeYamlState,
        master_state_value_evaluator=MasterStateValueEvaluatorFromYaml(
            _values_for(children_by_id)
        ),
        random_generator=Random(0),
        state_representation_factory=None,
    )


def _build_tuple_branch_runtime() -> Any:
    """Build a small search runtime whose live branch labels are tuples."""
    starting_state = _TupleBranchState(
        node_id=0,
        children_by_id=_TUPLE_BRANCH_CHILDREN_BY_ID,
        turn=Color.WHITE,
    )
    return create_search(
        state_type=_TupleBranchState,
        dynamics=_TupleBranchDynamics(),
        starting_state=starting_state,
        args=_build_args(),
        random_generator=Random(0),
        master_state_value_evaluator=MasterStateValueEvaluatorFromYaml(
            _values_for(
                {
                    node_id: [child_id for _, child_id in children]
                    for node_id, children in _TUPLE_BRANCH_CHILDREN_BY_ID.items()
                }
            )
        ),
        state_representation_factory=None,
    )


def _roundtrip_tuple_branch_runtime(runtime: Any) -> Any:
    """Export and restore one runtime whose tree edges use tuple labels."""
    codec = _TupleBranchStateCheckpointCodec()
    payload = build_search_checkpoint_payload(runtime, state_codec=codec)
    return load_search_from_checkpoint_payload(
        payload,
        state_codec=codec,
        dynamics=_TupleBranchDynamics(),
        args=_build_args(),
        state_type=_TupleBranchState,
        master_state_value_evaluator=MasterStateValueEvaluatorFromYaml(
            _values_for(
                {
                    node_id: [child_id for _, child_id in children]
                    for node_id, children in _TUPLE_BRANCH_CHILDREN_BY_ID.items()
                }
            )
        ),
        random_generator=Random(0),
        state_representation_factory=None,
    )


def _runtime_nodes_by_id(runtime: Any) -> dict[int, Any]:
    """Return live runtime nodes keyed by node id."""
    return {
        node.id: node
        for tree_depth in runtime.tree.descendants.range()
        for node in runtime.tree.descendants[tree_depth].values()
    }


def _child_signature(node: Any) -> dict[object, int]:
    """Return a comparable child mapping for one live node."""
    return {
        serialize_checkpoint_atom(branch): child.id
        for branch, child in node.iter_child_links()
        if child is not None
    }


def _parent_signature(node: Any) -> dict[int, set[object]]:
    """Return a comparable parent-edge mapping for one live node."""
    return {
        parent.id: {serialize_checkpoint_atom(branch) for branch in branches}
        for parent, branches in node.parent_nodes.items()
    }


def _latest_expansion_signature(
    runtime: Any,
) -> list[tuple[int, int | None, object, bool]]:
    """Return comparable selector-visible latest expansion records."""
    return [
        (
            expansion.child_node.id,
            expansion.parent_node.id if expansion.parent_node is not None else None,
            serialize_checkpoint_atom(expansion.branch_key),
            expansion.creation_child_node,
        )
        for expansion in runtime.latest_tree_expansions
    ]


def _serialized_value(value: Any) -> object:
    """Return a comparable serialized value payload."""
    return serialize_value(value) if value is not None else None


def _payload_nodes_by_id(payload: Any) -> dict[int, Any]:
    """Return checkpoint node payloads keyed by node id."""
    return {node.node_id: node for node in payload.tree.nodes}


def _expected_applied_delta_items_for_node(
    *,
    payload: Any,
    node_id: int,
) -> list[tuple[int, int, object | None]]:
    """Return the expected domain-state delta chain for one payload node."""
    payload_nodes = _payload_nodes_by_id(payload)
    expected_items: list[tuple[int, int, object | None]] = []
    current_node_id = node_id
    while True:
        node_payload = payload_nodes[current_node_id]
        if isinstance(node_payload.state_payload, AnchorCheckpointStatePayload):
            break
        delta_ref = cast("dict[str, object]", node_payload.state_payload.delta_ref)
        expected_items.append(
            (
                cast("int", delta_ref["parent_node_id"]),
                cast("int", delta_ref["child_node_id"]),
                delta_ref["branch_from_parent"],
            )
        )
        current_node_id = node_payload.state_payload.state_parent_node_id
    expected_items.reverse()
    return expected_items


def _all_delta_items(payload: Any) -> set[tuple[int | None, int, object | None]]:
    """Return all persisted delta edges in domain-state id space."""
    return {
        (
            cast(
                "int",
                cast("dict[str, object]", node.state_payload.delta_ref)[
                    "parent_node_id"
                ],
            ),
            cast(
                "int",
                cast("dict[str, object]", node.state_payload.delta_ref)[
                    "child_node_id"
                ],
            ),
            cast("dict[str, object]", node.state_payload.delta_ref)[
                "branch_from_parent"
            ],
        )
        for node in payload.tree.nodes
        if isinstance(node.state_payload, DeltaCheckpointStatePayload)
    }


def _contains_subsequence(
    items: list[tuple[int, int, object | None]],
    expected: list[tuple[int, int, object | None]],
) -> bool:
    """Return whether ``expected`` appears in order within ``items``."""
    item_iter = iter(items)
    return all(any(item == candidate for item in item_iter) for candidate in expected)


def test_checkpoint_state_resolver_payload_lookup_does_not_resolve_state() -> None:
    """Payload lookup should read raw payloads without materializing states."""
    codec = _FakeIncrementalStateCheckpointCodec(_CHILDREN_BY_ID)
    payload = AnchorCheckpointStatePayload(
        anchor_ref=codec.dump_anchor_ref(
            _ConcreteFakeYamlState(
                node_id=1,
                children_by_id=_CHILDREN_BY_ID,
                turn=Color.WHITE,
            )
        ),
        state_summary=_FakeCheckpointStateSummary(tag=1, node_id=1),
    )
    resolver = CheckpointStateResolver(
        state_codec=codec,
        state_payloads_by_node_id={1: payload},
    )

    assert resolver.payload_for_node_id_or_none(1) is payload
    assert resolver.payload_for_node_id_or_none(999) is None
    assert payload_for_node_id_or_none(resolver, 1) is payload
    assert payload_for_node_id_or_none(resolver, 999) is None
    assert codec.loaded_anchor_node_ids == []
    assert codec.applied_delta_items == []


def test_checkpoint_state_resolver_materializes_states_lazily_and_caches() -> None:
    """Checkpoint-backed handles should resolve parent chains lazily and cache."""
    codec = _FakeIncrementalStateCheckpointCodec(_CHILDREN_BY_ID)
    state_payload_by_node_id = {
        0: AnchorCheckpointStatePayload(
            anchor_ref=codec.dump_anchor_ref(
                _ConcreteFakeYamlState(
                    node_id=0,
                    children_by_id=_CHILDREN_BY_ID,
                    turn=Color.WHITE,
                )
            ),
            state_summary=_FakeCheckpointStateSummary(tag=0, node_id=0),
        ),
        1: DeltaCheckpointStatePayload(
            state_parent_node_id=0,
            state_parent_branch=0,
            delta_ref=codec.dump_delta_from_parent(
                parent_state=_ConcreteFakeYamlState(
                    node_id=0,
                    children_by_id=_CHILDREN_BY_ID,
                    turn=Color.WHITE,
                ),
                child_state=_ConcreteFakeYamlState(
                    node_id=1,
                    children_by_id=_CHILDREN_BY_ID,
                    turn=Color.BLACK,
                ),
                branch_from_parent=0,
            ),
            state_summary=_FakeCheckpointStateSummary(tag=1, node_id=1),
        ),
        2: DeltaCheckpointStatePayload(
            state_parent_node_id=0,
            state_parent_branch=1,
            delta_ref=codec.dump_delta_from_parent(
                parent_state=_ConcreteFakeYamlState(
                    node_id=0,
                    children_by_id=_CHILDREN_BY_ID,
                    turn=Color.WHITE,
                ),
                child_state=_ConcreteFakeYamlState(
                    node_id=2,
                    children_by_id=_CHILDREN_BY_ID,
                    turn=Color.BLACK,
                ),
                branch_from_parent=1,
            ),
            state_summary=_FakeCheckpointStateSummary(tag=2, node_id=2),
        ),
    }
    resolver = CheckpointStateResolver(
        state_codec=codec,
        state_payloads_by_node_id=state_payload_by_node_id,
    )
    first_handle = CheckpointBackedStateHandle(resolver=resolver, node_id=1)
    same_node_handle = CheckpointBackedStateHandle(resolver=resolver, node_id=1)
    second_handle = CheckpointBackedStateHandle(resolver=resolver, node_id=2)

    assert codec.loaded_anchor_node_ids == []
    assert codec.applied_delta_items == []
    assert resolver.summary(1) == _FakeCheckpointStateSummary(tag=1, node_id=1)

    first_state = first_handle.get()

    assert first_state.node_id == 1
    assert codec.loaded_anchor_node_ids == [0]
    assert codec.applied_delta_items == [(0, 1, 0)]
    assert first_handle.get() is first_state
    assert same_node_handle.get() is first_state
    assert codec.loaded_anchor_node_ids == [0]
    assert codec.applied_delta_items == [(0, 1, 0)]

    second_state = second_handle.get()

    assert second_state.node_id == 2
    assert codec.loaded_anchor_node_ids == [0]
    assert codec.applied_delta_items == [(0, 1, 0), (0, 2, 1)]


def test_dense_checkpoint_payload_store_returns_payload_by_node_id() -> None:
    """Dense stores should expose payloads directly by zero-based node id."""
    payloads = [
        AnchorCheckpointStatePayload(anchor_ref={"anchor": 0}),
        DeltaCheckpointStatePayload(
            state_parent_node_id=0,
            state_parent_branch=1,
            delta_ref={"delta": 1},
        ),
    ]
    store = DenseCheckpointPayloadStore(payloads)

    assert len(store) == 2
    assert store[0] is payloads[0]
    assert store[1] is payloads[1]
    with pytest.raises(KeyError):
        _ = store[3]


def test_create_state_resolver_uses_dense_store_for_dense_zero_based_ids() -> None:
    """Restore should use a dense list-backed store for zero-based dense ids."""
    codec = _FakeIncrementalStateCheckpointCodec(_CHILDREN_BY_ID)
    payload = SearchRuntimeCheckpointPayload(
        evaluator_version=0,
        tree=TreeCheckpointPayload(
            root_node_id=0,
            nodes=[
                AlgorithmNodeCheckpointPayload(
                    node_id=0,
                    parent_node_id=None,
                    branch_from_parent=None,
                    depth=0,
                    state_payload=AnchorCheckpointStatePayload(
                        anchor_ref={"anchor": 0}
                    ),
                    generated_all_branches=False,
                ),
                AlgorithmNodeCheckpointPayload(
                    node_id=1,
                    parent_node_id=0,
                    branch_from_parent=0,
                    depth=1,
                    state_payload=DeltaCheckpointStatePayload(
                        state_parent_node_id=0,
                        state_parent_branch=0,
                        delta_ref={"delta": 1},
                    ),
                    generated_all_branches=False,
                ),
            ],
        ),
        rng_state=None,
        latest_tree_expansions=None,
        selector_state=None,
    )

    resolver = _create_state_resolver(payload=payload, state_codec=codec)

    assert isinstance(resolver.state_payloads_by_node_id, DenseCheckpointPayloadStore)
    assert len(resolver.state_payloads_by_node_id) == 2


def test_create_state_resolver_falls_back_to_dict_store_for_sparse_ids() -> None:
    """Sparse checkpoint node ids should keep dict-backed payload lookup."""
    codec = _FakeIncrementalStateCheckpointCodec(_CHILDREN_BY_ID)
    payload = SearchRuntimeCheckpointPayload(
        evaluator_version=0,
        tree=TreeCheckpointPayload(
            root_node_id=1,
            nodes=[
                AlgorithmNodeCheckpointPayload(
                    node_id=1,
                    parent_node_id=None,
                    branch_from_parent=None,
                    depth=0,
                    state_payload=AnchorCheckpointStatePayload(
                        anchor_ref={"anchor": 1}
                    ),
                    generated_all_branches=False,
                ),
                AlgorithmNodeCheckpointPayload(
                    node_id=3,
                    parent_node_id=1,
                    branch_from_parent=0,
                    depth=1,
                    state_payload=DeltaCheckpointStatePayload(
                        state_parent_node_id=1,
                        state_parent_branch=0,
                        delta_ref={"delta": 3},
                    ),
                    generated_all_branches=False,
                ),
            ],
        ),
        rng_state=None,
        latest_tree_expansions=None,
        selector_state=None,
    )

    resolver = _create_state_resolver(payload=payload, state_codec=codec)

    assert isinstance(resolver.state_payloads_by_node_id, DictCheckpointPayloadStore)
    assert len(resolver.state_payloads_by_node_id) == 2


def test_checkpoint_restore_roundtrip_preserves_tree_identity() -> None:
    """Restored runtimes should keep root id, node count, and edge structure."""
    runtime = _build_runtime()
    runtime.step()
    runtime.step()

    restored = _roundtrip_runtime(runtime)

    original_nodes = _runtime_nodes_by_id(runtime)
    restored_nodes = _runtime_nodes_by_id(restored)
    assert restored.tree.root_node.id == runtime.tree.root_node.id
    assert restored.tree.nodes_count == runtime.tree.nodes_count
    assert set(restored_nodes) == set(original_nodes)
    for node_id, original_node in original_nodes.items():
        restored_node = restored_nodes[node_id]
        assert isinstance(
            restored_node.tree_node.state_handle, CheckpointBackedStateHandle
        )
        assert restored_node.tree_depth == original_node.tree_depth
        assert _child_signature(restored_node) == _child_signature(original_node)
        assert _parent_signature(restored_node) == _parent_signature(original_node)

    terminal_restored_nodes = [
        node for node in restored_nodes.values() if not node.state.branch_keys.get_all()
    ]
    assert terminal_restored_nodes
    assert all(
        node.tree_node.non_opened_branches_ is None for node in terminal_restored_nodes
    )
    assert isinstance(
        next(
            iter(restored_nodes.values())
        ).tree_node.state_handle.resolver.state_payloads_by_node_id,
        DenseCheckpointPayloadStore,
    )


def test_checkpoint_roundtrip_restores_compact_single_parent_storage() -> None:
    """Checkpoint restore should keep single-parent nodes out of dict storage."""
    runtime = _build_runtime(children_by_id=_DAG_CHILDREN_BY_ID)
    runtime.step()
    runtime.step()

    restored = _roundtrip_runtime(runtime, children_by_id=_DAG_CHILDREN_BY_ID)
    restored_nodes = _runtime_nodes_by_id(restored)

    single_parent_node = next(
        node for node in restored_nodes.values() if node.parent_count() == 1
    )

    assert not isinstance(single_parent_node.tree_node.parent_nodes_, dict)
    assert list(single_parent_node.iter_parent_items())


def test_checkpoint_restore_without_selector_state_keeps_linoo_backward_compatible() -> (
    None
):
    """Old-style payloads without selector state should still resume normally."""
    runtime = _build_linoo_runtime()
    runtime.step()
    runtime.step()
    codec = _FakeIncrementalStateCheckpointCodec(_CHILDREN_BY_ID)
    payload = build_search_checkpoint_payload(runtime, state_codec=codec)
    payload.selector_state = None

    restored = load_search_from_checkpoint_payload(
        payload,
        state_codec=codec,
        dynamics=FakeYamlDynamics(),
        args=_build_linoo_args(),
        state_type=_ConcreteFakeYamlState,
        master_state_value_evaluator=MasterStateValueEvaluatorFromYaml(
            _values_for(_CHILDREN_BY_ID)
        ),
        random_generator=Random(0),
        state_representation_factory=None,
        node_tree_evaluation_factory=NodeMaxEvaluationFactory(),
    )
    report = restored.step()

    assert report.selector_report is not None
    assert report.selector_report.state_rebuilt is True


def test_checkpoint_restore_linoo_selector_state_avoids_next_full_rebuild() -> None:
    """Valid Linoo selector state should resume as an incremental cache hit."""
    runtime = _build_linoo_runtime()
    first_report = runtime.step()
    assert first_report.selector_report is not None
    assert first_report.selector_report.state_rebuilt is True
    second_report = runtime.step()
    assert second_report.selector_report is not None
    assert second_report.selector_report.state_rebuilt is False
    codec = _FakeIncrementalStateCheckpointCodec(_CHILDREN_BY_ID)
    payload = build_search_checkpoint_payload(runtime, state_codec=codec)
    assert payload.selector_state is not None

    restored = load_search_from_checkpoint_payload(
        payload,
        state_codec=codec,
        dynamics=FakeYamlDynamics(),
        args=_build_linoo_args(),
        state_type=_ConcreteFakeYamlState,
        master_state_value_evaluator=MasterStateValueEvaluatorFromYaml(
            _values_for(_CHILDREN_BY_ID)
        ),
        random_generator=Random(0),
        state_representation_factory=None,
        node_tree_evaluation_factory=NodeMaxEvaluationFactory(),
    )
    report = restored.step()

    assert report.selector_report is not None
    assert report.selector_report.state_rebuilt is False


def test_checkpoint_restore_invalid_linoo_selector_state_falls_back_to_rebuild() -> (
    None
):
    """Invalid optional selector state should be discarded safely."""
    runtime = _build_linoo_runtime()
    runtime.step()
    runtime.step()
    codec = _FakeIncrementalStateCheckpointCodec(_CHILDREN_BY_ID)
    payload = build_search_checkpoint_payload(runtime, state_codec=codec)
    assert payload.selector_state is not None
    payload.selector_state.node_states[0].node_id = 999999

    restored = load_search_from_checkpoint_payload(
        payload,
        state_codec=codec,
        dynamics=FakeYamlDynamics(),
        args=_build_linoo_args(),
        state_type=_ConcreteFakeYamlState,
        master_state_value_evaluator=MasterStateValueEvaluatorFromYaml(
            _values_for(_CHILDREN_BY_ID)
        ),
        random_generator=Random(0),
        state_representation_factory=None,
        node_tree_evaluation_factory=NodeMaxEvaluationFactory(),
    )
    report = restored.step()

    assert report.selector_report is not None
    assert report.selector_report.state_rebuilt is True


def test_checkpoint_restore_linoo_selector_state_is_ignored_by_uniform_selector() -> (
    None
):
    """Selector state is optional optimization data for matching selectors only."""
    runtime = _build_linoo_runtime()
    runtime.step()
    runtime.step()
    codec = _FakeIncrementalStateCheckpointCodec(_CHILDREN_BY_ID)
    payload = build_search_checkpoint_payload(runtime, state_codec=codec)
    assert payload.selector_state is not None

    restored = load_search_from_checkpoint_payload(
        payload,
        state_codec=codec,
        dynamics=FakeYamlDynamics(),
        args=_build_args(),
        state_type=_ConcreteFakeYamlState,
        master_state_value_evaluator=MasterStateValueEvaluatorFromYaml(
            _values_for(_CHILDREN_BY_ID)
        ),
        random_generator=Random(0),
        state_representation_factory=None,
    )

    restored.step()


def test_checkpoint_restore_descendants_tags_match_restored_nodes() -> None:
    """Restored descendants keys should match each node's live tag and state tag."""
    runtime = _build_runtime()
    runtime.step()
    runtime.step()

    restored = _roundtrip_runtime(runtime)

    for tree_depth in restored.tree.descendants.range():
        for stored_tag, node in restored.tree.descendants[tree_depth].items():
            assert stored_tag == node.tag
            assert node.tag == node.state.tag
            assert node.tree_depth == tree_depth


def test_checkpoint_restore_keeps_state_loading_lazy_and_cached() -> None:
    """Restore should decode only the localized anchor-plus-delta chain needed."""
    runtime = _build_runtime()
    runtime.step()
    payload = build_search_checkpoint_payload(
        runtime,
        state_codec=_FakeIncrementalStateCheckpointCodec(_CHILDREN_BY_ID),
    )
    restore_codec = _FakeIncrementalStateCheckpointCodec(_CHILDREN_BY_ID)

    restored = load_search_from_checkpoint_payload(
        payload,
        state_codec=restore_codec,
        dynamics=FakeYamlDynamics(),
        args=_build_args(),
        state_type=_ConcreteFakeYamlState,
        master_state_value_evaluator=MasterStateValueEvaluatorFromYaml(
            _values_for(_CHILDREN_BY_ID)
        ),
        random_generator=Random(0),
        state_representation_factory=None,
    )

    restored_nodes = _runtime_nodes_by_id(restored)
    assert all(
        isinstance(node.tree_node.state_handle, CheckpointBackedStateHandle)
        for node in restored_nodes.values()
    )
    assert restore_codec.loaded_anchor_node_ids == []
    assert restore_codec.applied_delta_items == []

    child_node = next(
        node
        for node in restored_nodes.values()
        if node.id != restored.tree.root_node.id and node.tree_depth == 1
    )
    applied_before = list(restore_codec.applied_delta_items)
    child_state = child_node.state
    applied_after_first_access = list(restore_codec.applied_delta_items)

    assert child_state.node_id == child_node.state.node_id
    assert restore_codec.loaded_anchor_node_ids == [0]
    assert len(applied_after_first_access) == len(applied_before) + 1
    assert child_node.state is child_state
    assert restore_codec.loaded_anchor_node_ids == [0]
    assert restore_codec.applied_delta_items == applied_after_first_access

    sibling_node = next(
        node
        for node in restored_nodes.values()
        if node.id != restored.tree.root_node.id
        and node.tree_depth == 1
        and node.id != child_node.id
    )
    sibling_state = sibling_node.state

    assert sibling_state.node_id == sibling_node.state.node_id
    assert restore_codec.loaded_anchor_node_ids == [0]
    assert len(restore_codec.applied_delta_items) == len(applied_after_first_access) + 1
    assert set(restore_codec.applied_delta_items).issubset(_all_delta_items(payload))


def test_checkpoint_resave_after_load_reuses_all_state_payloads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Immediate resave after restore should reuse payloads without state decoding."""
    runtime = _build_runtime()
    runtime.step()
    runtime.step()
    export_codec = _FakeIncrementalStateCheckpointCodec(_CHILDREN_BY_ID)
    payload_a = build_search_checkpoint_payload(runtime, state_codec=export_codec)
    restore_codec = _FakeIncrementalStateCheckpointCodec(_CHILDREN_BY_ID)
    restored = _load_runtime_from_payload(payload_a, state_codec=restore_codec)
    restore_codec.reset_counters()
    resave_codec = _FakeIncrementalStateCheckpointCodec(_CHILDREN_BY_ID)
    info_messages: list[str] = []

    def _record_info(msg: object, *args: object) -> None:
        rendered = str(msg) % args if args else str(msg)
        info_messages.append(rendered)

    monkeypatch.setattr(anemone_logger, "info", _record_info)

    payload_b = build_search_checkpoint_payload(restored, state_codec=resave_codec)

    assert restore_codec.loaded_anchor_node_ids == []
    assert restore_codec.applied_delta_items == []
    assert resave_codec.dumped_anchor_node_ids == []
    assert resave_codec.dumped_delta_items == []
    assert resave_codec.dumped_summary_node_ids == []
    assert (
        _payload_nodes_by_id(payload_b).keys() == _payload_nodes_by_id(payload_a).keys()
    )
    for node_id, node_payload in _payload_nodes_by_id(payload_a).items():
        assert (
            _payload_nodes_by_id(payload_b)[node_id].state_payload
            == node_payload.state_payload
        )
    assert any(
        f"state_payloads_reused={len(payload_a.tree.nodes)}" in message
        for message in info_messages
    )

    _load_runtime_from_payload(
        payload_b,
        state_codec=_FakeIncrementalStateCheckpointCodec(_CHILDREN_BY_ID),
    )


def test_checkpoint_build_from_fresh_runtime_reports_no_state_payload_reuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fresh runtimes should still serialize state normally with zero reuse."""
    runtime = _build_runtime()
    runtime.step()
    runtime.step()
    info_messages: list[str] = []

    def _record_info(msg: object, *args: object) -> None:
        rendered = str(msg) % args if args else str(msg)
        info_messages.append(rendered)

    monkeypatch.setattr(anemone_logger, "info", _record_info)
    payload = build_search_checkpoint_payload(
        runtime,
        state_codec=_FakeIncrementalStateCheckpointCodec(_CHILDREN_BY_ID),
    )

    assert any("state_payloads_reused=0" in message for message in info_messages)
    _load_runtime_from_payload(
        payload,
        state_codec=_FakeIncrementalStateCheckpointCodec(_CHILDREN_BY_ID),
    )


def test_checkpoint_resave_after_growth_reuses_old_nodes_and_serializes_new_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resave after restore should reuse old payloads and serialize newly grown nodes."""
    runtime = _build_runtime()
    runtime.step()
    payload_a = build_search_checkpoint_payload(
        runtime,
        state_codec=_FakeIncrementalStateCheckpointCodec(_CHILDREN_BY_ID),
    )
    restored = _load_runtime_from_payload(
        payload_a,
        state_codec=_FakeIncrementalStateCheckpointCodec(_CHILDREN_BY_ID),
    )
    restored.step()
    resave_codec = _FakeIncrementalStateCheckpointCodec(_CHILDREN_BY_ID)
    info_messages: list[str] = []

    def _record_info(msg: object, *args: object) -> None:
        rendered = str(msg) % args if args else str(msg)
        info_messages.append(rendered)

    monkeypatch.setattr(anemone_logger, "info", _record_info)

    payload_b = build_search_checkpoint_payload(restored, state_codec=resave_codec)

    payload_a_nodes = _payload_nodes_by_id(payload_a)
    payload_b_nodes = _payload_nodes_by_id(payload_b)
    assert len(payload_b_nodes) > len(payload_a_nodes)
    for node_id, node_payload in payload_a_nodes.items():
        assert payload_b_nodes[node_id].state_payload == node_payload.state_payload
    assert resave_codec.dumped_anchor_node_ids or resave_codec.dumped_delta_items
    assert any("state_payloads_reused=3" in message for message in info_messages)

    _load_runtime_from_payload(
        payload_b,
        state_codec=_FakeIncrementalStateCheckpointCodec(_CHILDREN_BY_ID),
    )


def test_checkpoint_resave_after_load_reuses_dag_delta_payloads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resaving a restored DAG should reuse the shared child's stored delta."""
    runtime = _build_runtime(children_by_id=_DAG_CHILDREN_BY_ID)
    runtime.step()
    runtime.step()
    export_codec = _FakeIncrementalStateCheckpointCodec(_DAG_CHILDREN_BY_ID)
    payload_a = build_search_checkpoint_payload(runtime, state_codec=export_codec)
    restore_codec = _FakeIncrementalStateCheckpointCodec(_DAG_CHILDREN_BY_ID)
    restored = _load_runtime_from_payload(payload_a, state_codec=restore_codec)
    restore_codec.reset_counters()
    resave_codec = _FakeIncrementalStateCheckpointCodec(_DAG_CHILDREN_BY_ID)
    info_messages: list[str] = []

    def _record_info(msg: object, *args: object) -> None:
        rendered = str(msg) % args if args else str(msg)
        info_messages.append(rendered)

    monkeypatch.setattr(anemone_logger, "info", _record_info)

    payload_b = build_search_checkpoint_payload(restored, state_codec=resave_codec)

    assert restore_codec.loaded_anchor_node_ids == []
    assert restore_codec.applied_delta_items == []
    assert resave_codec.dumped_anchor_node_ids == []
    assert resave_codec.dumped_delta_items == []
    assert resave_codec.dumped_summary_node_ids == []
    for node_id, node_payload in _payload_nodes_by_id(payload_a).items():
        assert (
            _payload_nodes_by_id(payload_b)[node_id].state_payload
            == node_payload.state_payload
        )
    assert any(
        f"state_payloads_reused={len(payload_a.tree.nodes)}" in message
        for message in info_messages
    )
    assert any("state_payload_reuse_rejected=0" in message for message in info_messages)

    _load_runtime_from_payload(
        payload_b,
        state_codec=_FakeIncrementalStateCheckpointCodec(_DAG_CHILDREN_BY_ID),
    )


def test_representative_parent_prefers_reusable_delta_parent_after_restore() -> None:
    """Representative parent selection should prefer the stored reusable delta edge."""
    runtime = _build_runtime(children_by_id=_DAG_CHILDREN_BY_ID)
    runtime.step()
    runtime.step()
    payload = build_search_checkpoint_payload(
        runtime,
        state_codec=_FakeIncrementalStateCheckpointCodec(_DAG_CHILDREN_BY_ID),
    )
    restored = _load_runtime_from_payload(
        payload,
        state_codec=_FakeIncrementalStateCheckpointCodec(_DAG_CHILDREN_BY_ID),
        children_by_id=_DAG_CHILDREN_BY_ID,
    )
    shared_node = next(
        node
        for node in _runtime_nodes_by_id(restored).values()
        if node.state.node_id == 3 and len(node.parent_nodes) == 2
    )
    payload_for_reuse = checkpoint_payload_for_reuse_or_none(shared_node.state_handle)

    assert isinstance(payload_for_reuse, DeltaCheckpointStatePayload)

    context = checkpoint_build_module._CheckpointBuildContext(
        metrics=checkpoint_build_module._CheckpointBuildMetrics()
    )
    node_cache = checkpoint_build_module._build_node_checkpoint_cache(
        shared_node,
        context=context,
    )

    representative_parent, parent_node_id, _branch, branch_payload = (
        checkpoint_build_module._representative_parent_link(
            node_cache=node_cache,
            context=context,
        )
    )

    assert representative_parent is not None
    assert parent_node_id == payload_for_reuse.state_parent_node_id
    assert branch_payload == payload_for_reuse.state_parent_branch


def test_delta_payload_reuse_uses_live_codec_parent_independently() -> None:
    """A stored codec parent may differ from the graph representative, but must exist."""
    runtime = _build_runtime(children_by_id=_DAG_CHILDREN_BY_ID)
    runtime.step()
    runtime.step()
    payload = build_search_checkpoint_payload(
        runtime,
        state_codec=_FakeIncrementalStateCheckpointCodec(_DAG_CHILDREN_BY_ID),
    )
    restored = _load_runtime_from_payload(
        payload,
        state_codec=_FakeIncrementalStateCheckpointCodec(_DAG_CHILDREN_BY_ID),
        children_by_id=_DAG_CHILDREN_BY_ID,
    )
    shared_node = next(
        node
        for node in _runtime_nodes_by_id(restored).values()
        if len(node.parent_nodes) == 2
    )
    payload_for_reuse = checkpoint_payload_for_reuse_or_none(shared_node.state_handle)

    assert isinstance(payload_for_reuse, DeltaCheckpointStatePayload)

    matching_parent = next(
        parent
        for parent in shared_node.parent_nodes
        if parent.id == payload_for_reuse.state_parent_node_id
    )
    mismatched_parent = next(
        parent
        for parent in shared_node.parent_nodes
        if parent.id != payload_for_reuse.state_parent_node_id
    )

    context = checkpoint_build_module._CheckpointBuildContext(
        metrics=checkpoint_build_module._CheckpointBuildMetrics()
    )
    node_cache = checkpoint_build_module._build_node_checkpoint_cache(
        shared_node, context=context
    )
    node_cache.parent_branch_entries.sort(
        key=lambda entry: entry.parent_node.id != mismatched_parent.id
    )
    assert node_cache.parent_branch_entries[0].parent_node is mismatched_parent
    assert matching_parent.id == payload_for_reuse.state_parent_node_id
    assert _delta_reuse_matches_parent(node_cache=node_cache, payload=payload_for_reuse)
    node_cache.parent_branch_entries = [
        entry
        for entry in node_cache.parent_branch_entries
        if entry.parent_node is mismatched_parent
    ]
    assert not _delta_reuse_matches_parent(
        node_cache=node_cache, payload=payload_for_reuse
    )


def test_checkpoint_restore_logs_structured_phase_timings(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Restore should emit timed logs for the major restore phases."""
    runtime = _build_runtime()
    runtime.step()
    payload = build_search_checkpoint_payload(
        runtime,
        state_codec=_FakeIncrementalStateCheckpointCodec(_CHILDREN_BY_ID),
    )
    restore_codec = _FakeIncrementalStateCheckpointCodec(_CHILDREN_BY_ID)

    old_anemone_propagate = anemone_logger.propagate
    old_checkpoint_propagate = checkpoint_logger.propagate
    anemone_logger.propagate = True
    checkpoint_logger.propagate = True
    try:
        with caplog.at_level(logging.DEBUG, logger=checkpoint_logger.name):
            restored = load_search_from_checkpoint_payload(
                payload,
                state_codec=restore_codec,
                dynamics=FakeYamlDynamics(),
                args=_build_args(),
                state_type=_ConcreteFakeYamlState,
                master_state_value_evaluator=MasterStateValueEvaluatorFromYaml(
                    _values_for(_CHILDREN_BY_ID)
                ),
                random_generator=Random(0),
                state_representation_factory=None,
            )
    finally:
        anemone_logger.propagate = old_anemone_propagate
        checkpoint_logger.propagate = old_checkpoint_propagate

    checkpoint_restore_messages = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.DEBUG
        and "[checkpoint-restore]" in record.getMessage()
    ]
    expected_phases = {
        "assemble_runtime_dependencies",
        "validate_payload",
        "create_state_resolver",
        "create_state_handles",
        "create_nodes",
        "link_nodes",
        "restore_node_runtime_state",
        "build_tree",
        "build_tree.root_lookup",
        "build_tree.descendants_init",
        "build_tree.group_nodes_by_depth",
        "build_tree.populate_descendants",
        "build_tree.tree_construct",
        "create_runtime",
        "restore_runtime_state",
        "restore_tree_expansions",
        "restore_explicit_selector_state",
        "restore_selector_state",
    }

    for phase_name in expected_phases:
        assert any(
            f"phase={phase_name} status=start" in message
            for message in checkpoint_restore_messages
        )
        done_messages = [
            message
            for message in checkpoint_restore_messages
            if f"phase={phase_name} status=done" in message
        ]
        assert done_messages
        assert all("elapsed_s=" in message for message in done_messages)

    assert any(
        "phase=build_tree.populate_descendants_tags "
        "summary_tag_count=3 fallback_tag_count=0" in message
        for message in checkpoint_restore_messages
    )

    assert restored.tree.root_node.id == runtime.tree.root_node.id
    assert restored.tree.nodes_count == runtime.tree.nodes_count


def test_checkpoint_restore_logs_are_suppressed_from_normal_info_capture(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Normal app-level INFO capture should not include checkpoint restore internals."""
    runtime = _build_runtime()
    runtime.step()
    payload = build_search_checkpoint_payload(
        runtime,
        state_codec=_FakeIncrementalStateCheckpointCodec(_CHILDREN_BY_ID),
    )
    restore_codec = _FakeIncrementalStateCheckpointCodec(_CHILDREN_BY_ID)

    old_anemone_propagate = anemone_logger.propagate
    anemone_logger.propagate = True
    try:
        with caplog.at_level(logging.INFO, logger=anemone_logger.name):
            load_search_from_checkpoint_payload(
                payload,
                state_codec=restore_codec,
                dynamics=FakeYamlDynamics(),
                args=_build_args(),
                state_type=_ConcreteFakeYamlState,
                master_state_value_evaluator=MasterStateValueEvaluatorFromYaml(
                    _values_for(_CHILDREN_BY_ID)
                ),
                random_generator=Random(0),
                state_representation_factory=None,
            )
    finally:
        anemone_logger.propagate = old_anemone_propagate

    assert all(
        "[checkpoint-restore]" not in record.getMessage() for record in caplog.records
    )


@pytest.mark.parametrize(
    ("state_summary", "expected_tag"),
    [
        pytest.param(
            _FakeCheckpointStateSummary(tag=7, node_id=7), 7, id="dataclass-tag"
        ),
        pytest.param(
            _FakeCheckpointStateSummaryWithStateTag(state_tag=8, node_id=8),
            8,
            id="dataclass-state-tag",
        ),
        pytest.param({"tag": 9, "node_id": 9}, 9, id="mapping-tag"),
        pytest.param({"state_tag": 10, "node_id": 10}, 10, id="mapping-state-tag"),
        pytest.param((11, False), 11, id="tuple-tag"),
        pytest.param([12, True], 12, id="list-tag"),
    ],
)
def test_checkpoint_summary_tag_supports_expected_shapes(
    state_summary: object,
    expected_tag: object,
) -> None:
    """Checkpoint restore should extract tags from supported summary shapes."""
    assert _checkpoint_summary_tag(state_summary) == expected_tag


def test_checkpoint_summary_tag_returns_none_without_supported_tag_field() -> None:
    """Checkpoint restore should fall back only when summaries lack an explicit tag."""
    state_payload = AnchorCheckpointStatePayload(
        anchor_ref={"kind": "anchor", "node_id": 0},
        state_summary={"node_id": 0},
    )
    node_payload = AlgorithmNodeCheckpointPayload(
        node_id=0,
        parent_node_id=None,
        branch_from_parent=None,
        depth=0,
        state_payload=state_payload,
        generated_all_branches=False,
    )

    assert _checkpoint_summary_tag(node_payload.state_payload.state_summary) is None


def test_checkpoint_restore_reconstructs_grandchild_from_parent_delta_chain() -> None:
    """Restoring one deep node should resolve the node's actual ancestry chain."""
    runtime = _build_runtime()
    runtime.step()
    runtime.step()
    payload = build_search_checkpoint_payload(
        runtime,
        state_codec=_FakeIncrementalStateCheckpointCodec(_CHILDREN_BY_ID),
    )
    restore_codec = _FakeIncrementalStateCheckpointCodec(_CHILDREN_BY_ID)

    restored = load_search_from_checkpoint_payload(
        payload,
        state_codec=restore_codec,
        dynamics=FakeYamlDynamics(),
        args=_build_args(),
        state_type=_ConcreteFakeYamlState,
        master_state_value_evaluator=MasterStateValueEvaluatorFromYaml(
            _values_for(_CHILDREN_BY_ID)
        ),
        random_generator=Random(0),
        state_representation_factory=None,
    )

    restored_nodes = _runtime_nodes_by_id(restored)
    grandchild_node = next(
        node for node in restored_nodes.values() if node.tree_depth == 2
    )
    grandchild_state = grandchild_node.state
    expected_chain = _expected_applied_delta_items_for_node(
        payload=payload,
        node_id=grandchild_node.id,
    )

    assert grandchild_state.node_id == grandchild_node.state.node_id
    assert restore_codec.loaded_anchor_node_ids == [0]
    assert _contains_subsequence(restore_codec.applied_delta_items, expected_chain)


def test_checkpoint_restore_leaves_restored_state_representations_unbuilt() -> None:
    """Restore should leave checkpoint-backed nodes without eager representations."""
    runtime = _build_runtime()
    runtime.step()
    payload = build_search_checkpoint_payload(
        runtime,
        state_codec=_FakeIncrementalStateCheckpointCodec(_CHILDREN_BY_ID),
    )
    restore_codec = _FakeIncrementalStateCheckpointCodec(_CHILDREN_BY_ID)
    representation_factory = _TrackingRepresentationFactory()

    restored = load_search_from_checkpoint_payload(
        payload,
        state_codec=restore_codec,
        dynamics=FakeYamlDynamics(),
        args=_build_args(),
        state_type=_ConcreteFakeYamlState,
        master_state_value_evaluator=MasterStateValueEvaluatorFromYaml(
            _values_for(_CHILDREN_BY_ID)
        ),
        random_generator=Random(0),
        state_representation_factory=representation_factory,
    )

    restored_nodes = _runtime_nodes_by_id(restored)

    assert all(node.state_representation is None for node in restored_nodes.values())
    assert representation_factory.created_for_node_ids == []
    assert set(restore_codec.loaded_anchor_node_ids).issubset({0})
    assert restore_codec.applied_delta_items == []

    restored.step()

    assert representation_factory.created_for_node_ids


def test_checkpoint_restore_preserves_state_summaries_on_payloads_and_resolver() -> (
    None
):
    """Restore should preserve summary metadata for future checkpoint consumers."""
    runtime = _build_runtime()
    runtime.step()
    codec = _FakeIncrementalStateCheckpointCodec(_CHILDREN_BY_ID)
    payload = build_search_checkpoint_payload(runtime, state_codec=codec)
    restored = load_search_from_checkpoint_payload(
        payload,
        state_codec=_FakeIncrementalStateCheckpointCodec(_CHILDREN_BY_ID),
        dynamics=FakeYamlDynamics(),
        args=_build_args(),
        state_type=_ConcreteFakeYamlState,
        master_state_value_evaluator=MasterStateValueEvaluatorFromYaml(
            _values_for(_CHILDREN_BY_ID)
        ),
        random_generator=Random(0),
        state_representation_factory=None,
    )

    payload_nodes = {node.node_id: node for node in payload.tree.nodes}
    restored_nodes = _runtime_nodes_by_id(restored)
    child_node = next(
        node
        for node in restored_nodes.values()
        if node.id != restored.tree.root_node.id and node.tree_depth == 1
    )
    root_summary = payload_nodes[restored.tree.root_node.id].state_payload.state_summary
    child_summary = payload_nodes[child_node.id].state_payload.state_summary

    assert root_summary == _FakeCheckpointStateSummary(
        tag=0,
        node_id=0,
    )
    assert child_summary is not None
    assert child_summary.tag == child_node.state.node_id
    assert child_summary.node_id == child_node.state.node_id
    assert child_node.state_handle.resolver.summary(child_node.id) == child_summary


def test_checkpoint_restore_preserves_node_values() -> None:
    """Direct and backed-up values should be restored without recomputation."""
    runtime = _build_runtime()
    runtime.step()
    runtime.step()

    restored = _roundtrip_runtime(runtime)

    for node_id, original_node in _runtime_nodes_by_id(runtime).items():
        restored_node = _runtime_nodes_by_id(restored)[node_id]
        assert _serialized_value(restored_node.tree_evaluation.direct_value) == (
            _serialized_value(original_node.tree_evaluation.direct_value)
        )
        assert _serialized_value(restored_node.tree_evaluation.backed_up_value) == (
            _serialized_value(original_node.tree_evaluation.backed_up_value)
        )
        assert restored_node.tree_evaluation.direct_evaluation_version == (
            original_node.tree_evaluation.direct_evaluation_version
        )


def test_checkpoint_restore_preserves_terminal_direct_value() -> None:
    """Terminal direct values should remain selector-observable after restore."""
    runtime = _build_runtime()
    runtime.step()
    terminal_child = next(child for child in runtime.tree.root_node.iter_child_nodes())
    terminal_child.tree_evaluation.direct_value = canonical_value.make_terminal_value(
        score=1.0,
        over_event=OverEvent(
            outcome=Outcome.WIN,
            winner=terminal_child.state.turn,
            termination="checkpoint-terminal",
        ),
    )

    restored = _roundtrip_runtime(runtime)
    restored_child = _runtime_nodes_by_id(restored)[terminal_child.id]
    restored_direct_value = restored_child.tree_evaluation.direct_value

    assert restored_direct_value is not None
    assert restored_direct_value.certainty == Certainty.TERMINAL
    assert restored_direct_value.over_event == terminal_child.tree_evaluation.over_event
    assert restored_child.tree_evaluation.is_terminal() is True


def test_checkpoint_restored_runtime_can_continue_search() -> None:
    """A restored runtime should be functional enough for the next step."""
    runtime = _build_runtime()
    runtime.step()
    restored = _roundtrip_runtime(runtime)
    node_count_before = restored.tree.nodes_count

    restored.step()

    assert restored.tree.nodes_count > node_count_before


def test_checkpoint_restored_runtime_supports_reevaluation() -> None:
    """A restored runtime should still support evaluator hot-swap refreshes."""
    runtime = _build_runtime()
    runtime.step()
    restored = _roundtrip_runtime(runtime)
    root_children = [child for child in restored.tree.root_node.iter_child_nodes()]
    new_values = {node_id: float(node_id + 100) for node_id in _CHILDREN_BY_ID}

    restored.set_evaluator(MasterStateValueEvaluatorFromYaml(new_values))
    report = restored.reevaluate_nodes(root_children)

    assert report.evaluator_version == 1
    assert report.requested_count == len(root_children)
    assert report.reevaluated_count == len(root_children)
    assert report.changed_count == len(root_children)
    assert restored.tree.root_node.tree_evaluation.backed_up_value is not None


def test_checkpoint_restore_does_not_evaluate_checkpointed_nodes() -> None:
    """Loading should restore checkpointed values instead of recomputing them."""
    runtime = _build_runtime()
    runtime.step()
    codec = _FakeIncrementalStateCheckpointCodec(_CHILDREN_BY_ID)
    payload = build_search_checkpoint_payload(runtime, state_codec=codec)
    evaluator = _CountingStateValueEvaluator(_values_for(_CHILDREN_BY_ID))

    restored = load_search_from_checkpoint_payload(
        payload,
        state_codec=codec,
        dynamics=FakeYamlDynamics(),
        args=_build_args(),
        state_type=_ConcreteFakeYamlState,
        master_state_value_evaluator=evaluator,
        random_generator=Random(0),
        state_representation_factory=None,
    )

    assert evaluator.evaluated_items_count == 0
    assert set(codec.loaded_anchor_node_ids).issubset({0})
    assert codec.applied_delta_items == []
    restored.step()
    assert evaluator.evaluated_items_count > 0


def test_checkpoint_restore_preserves_evaluator_version() -> None:
    """Runtime and node-evaluator version counters should survive restore."""
    runtime = _build_runtime()
    runtime.step()
    runtime.evaluator_version = 7
    assert runtime.tree_manager.node_evaluator is not None
    runtime.tree_manager.node_evaluator.current_evaluator_version = 7

    restored = _roundtrip_runtime(runtime)

    assert restored.evaluator_version == 7
    assert restored.tree_manager.node_evaluator is not None
    assert restored.tree_manager.node_evaluator.current_evaluator_version == 7


def test_checkpoint_restore_preserves_dag_parent_edges() -> None:
    """Shared children should keep all incoming parent edges after restore."""
    runtime = _build_runtime(children_by_id=_DAG_CHILDREN_BY_ID)
    runtime.step()
    runtime.step()

    restored = _roundtrip_runtime(runtime, children_by_id=_DAG_CHILDREN_BY_ID)
    restored_nodes = _runtime_nodes_by_id(restored)
    shared_nodes = [
        node
        for node in restored_nodes.values()
        if node.state.node_id == 3 and node.tree_depth == 2
    ]

    assert len(shared_nodes) == 1
    shared_node = shared_nodes[0]
    assert {parent.state.node_id for parent in shared_node.parent_nodes} == {1, 2}
    assert {
        parent.state.node_id: {serialize_checkpoint_atom(branch) for branch in branches}
        for parent, branches in shared_node.parent_nodes.items()
    } == {1: {0}, 2: {0}}


def test_checkpoint_restore_uses_stored_state_parent_for_dag_deltas() -> None:
    """Restore should resolve deltas through the stored state parent, not the graph one."""
    runtime = _build_runtime(children_by_id=_DAG_CHILDREN_BY_ID)
    runtime.step()
    runtime.step()
    base_payload = build_search_checkpoint_payload(
        runtime,
        state_codec=_FakeIncrementalStateCheckpointCodec(_DAG_CHILDREN_BY_ID),
    )
    base_shared_payload = next(
        node
        for node in base_payload.tree.nodes
        if node.depth == 2
        and isinstance(node.state_payload, DeltaCheckpointStatePayload)
        and cast("dict[str, object]", node.state_payload.delta_ref)["child_node_id"]
        == 3
    )
    shared_node = next(
        node for node in runtime.tree.descendants[2].values() if node.state.node_id == 3
    )
    representative_parent_id = base_shared_payload.parent_node_id
    assert representative_parent_id is not None
    representative_parent_node = next(
        parent
        for parent in shared_node.parent_nodes
        if parent.id == representative_parent_id
    )
    representative_parent_state_id = representative_parent_node.state.node_id
    valid_parent_id = next(
        parent.id
        for parent in shared_node.parent_nodes
        if parent.id != representative_parent_id
    )
    valid_parent_node = next(
        parent for parent in shared_node.parent_nodes if parent.id == valid_parent_id
    )
    valid_parent_state_id = valid_parent_node.state.node_id
    build_codec = _SelectiveDeltaCheckpointCodec(
        _DAG_CHILDREN_BY_ID, {(representative_parent_state_id, 3)}
    )
    payload = build_search_checkpoint_payload(runtime, state_codec=build_codec)
    shared_payload = next(
        node
        for node in payload.tree.nodes
        if node.depth == 2
        and isinstance(node.state_payload, DeltaCheckpointStatePayload)
        and cast("dict[str, object]", node.state_payload.delta_ref)["child_node_id"]
        == 3
    )
    restore_codec = _FakeIncrementalStateCheckpointCodec(_DAG_CHILDREN_BY_ID)

    restored = load_search_from_checkpoint_payload(
        payload,
        state_codec=restore_codec,
        dynamics=FakeYamlDynamics(),
        args=_build_args(),
        state_type=_ConcreteFakeYamlState,
        master_state_value_evaluator=MasterStateValueEvaluatorFromYaml(
            _values_for(_DAG_CHILDREN_BY_ID)
        ),
        random_generator=Random(0),
        state_representation_factory=None,
    )
    restored_shared_node = next(
        node
        for node in _runtime_nodes_by_id(restored).values()
        if node.state.node_id == 3 and node.tree_depth == 2
    )

    assert shared_payload.parent_node_id == representative_parent_id
    assert shared_payload.state_payload.state_parent_node_id == valid_parent_id
    assert restored_shared_node.state.node_id == 3
    assert (valid_parent_state_id, 3, 0) in restore_codec.applied_delta_items


def test_checkpoint_restore_preserves_tuple_branch_labels() -> None:
    """Tuple branch labels should survive checkpoint build and restore unchanged."""
    runtime = _build_tuple_branch_runtime()
    runtime.step()

    restored = _roundtrip_tuple_branch_runtime(runtime)

    original_root = runtime.tree.root_node
    restored_root = restored.tree.root_node
    assert sorted(
        [
            (serialize_checkpoint_atom(branch), child.id)
            for branch, child in restored_root.iter_child_links()
            if child is not None
        ],
        key=lambda item: (repr(item[0]), item[1]),
    ) == sorted(
        [
            (serialize_checkpoint_atom(branch), child.id)
            for branch, child in original_root.iter_child_links()
            if child is not None
        ],
        key=lambda item: (repr(item[0]), item[1]),
    )
    assert {
        branch
        for branch, child in restored_root.iter_child_links()
        if child is not None
    } == {(1, 2, 3, 4), (5, 6, 7, 8)}


def test_checkpoint_restore_preserves_latest_expansions() -> None:
    """Selector-visible latest expansion records should be restored by node id."""
    runtime = _build_runtime()
    runtime.step()

    restored = _roundtrip_runtime(runtime)

    assert _latest_expansion_signature(restored) == _latest_expansion_signature(runtime)


def test_checkpoint_restore_preserves_exploration_index_data() -> None:
    """Exploration-index data should be rebuilt with checkpointed field values."""
    runtime = _build_runtime(index_computation=IndexComputationType.RECUR_ZIPF)
    runtime.step()

    restored = _roundtrip_runtime(
        runtime,
        index_computation=IndexComputationType.RECUR_ZIPF,
    )

    for node_id, original_node in _runtime_nodes_by_id(runtime).items():
        restored_node = _runtime_nodes_by_id(restored)[node_id]
        assert restored_node.exploration_index_data is not None
        assert original_node.exploration_index_data is not None
        assert type(restored_node.exploration_index_data) is type(
            original_node.exploration_index_data
        )
        assert restored_node.exploration_index_data.index == pytest.approx(
            original_node.exploration_index_data.index
        )
        assert (
            restored_node.exploration_index_data.zipf_factored_proba
            == pytest.approx(original_node.exploration_index_data.zipf_factored_proba)
        )
