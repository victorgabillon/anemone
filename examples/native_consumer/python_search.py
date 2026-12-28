"""Current Python search through existing phases, without diagnostic graph exports."""

import copy
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
from atomheart.games.morpion.canonical import _transform_move_rooted
from atomheart.games.morpion.dynamics import _ListBranchKeyGen, transform_action_rooted
from atomheart.games.morpion.state import Variant, initial_state
from chipiron.environments.morpion.players.evaluators.neural_networks.feature_schema import (
    morpion_feature_subset_from_name,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.state_to_tensor import (
    MorpionFeatureTensorConverter,
)
from chipiron.environments.morpion.types import MorpionDynamics as ChipDynamics
from chipiron.environments.morpion.types import MorpionState as ChipState
from valanga.evaluations import Certainty, Value

from anemone.checkpoints import (
    build_search_checkpoint_payload,
    load_search_from_checkpoint_payload,
)
from anemone.factory import create_search_with_tree_eval_factory
from anemone.node_evaluation.tree.single_agent.factory import NodeMaxEvaluationFactory
from anemone.rollouts import RandomLegalPreferOpenableActionSelector
from anemone.tree_manager import OpeningExpansionBudget
from examples.native_neural.geometry import state_from_geometry
from tests.controlled_search.morpion import (
    Codec,
    Dynamics,
    Evaluator,
    State,
    canonical,
    mapped_action,
)
from tests.controlled_search.runner import arguments, nodes
from tests.controlled_search.trace import DecisionTape
from tests.test_native_r4_policies import RecordingRandom

if TYPE_CHECKING:
    from atomheart.games.morpion.state import MorpionState

    from examples.native_consumer.inference import EvaluatorBank


class NativeState(State):
    """Use Atomheart's maintained reachable-state identity, not R8's geometry oracle."""

    @property
    def tag(self) -> int:
        """Return the game's maintained identity for this reachable state."""
        return self.board.tag


class MeasuredDynamics(Dynamics):
    """Time the real game operations, including the explicit matched action ordering."""

    def __init__(self) -> None:
        """Reuse actual game dynamics with the explicit compatibility ordering."""
        super().__init__(True)
        self.transition_s = self.legal_s = 0.0

    def legal_actions(self, state: State) -> _ListBranchKeyGen:
        """Order representatives in the canonical parent frame for matched work."""
        start = time.perf_counter()
        actions = self.inner.legal_actions(state.board).get_all()
        # Matched-work ordering uses existing game transforms, not the full
        # independent geometry oracle used by observe(). Reachable states only.
        images = [
            tuple(
                sorted(
                    _transform_move_rooted(move, i) for move in state.board.played_moves
                )
            )
            for i in range(8)
        ]
        best = min(images)
        maps = [i for i, image in enumerate(images) if image == best]
        result = _ListBranchKeyGen(
            sorted(
                actions,
                key=lambda action: min(
                    transform_action_rooted(action, i) for i in maps
                ),
            )
        )
        self.legal_s += time.perf_counter() - start
        return result

    def step(self, state: State, action: Any) -> Any:
        """Time the actual transition while preserving its physical state frame."""
        start = time.perf_counter()
        result = self.inner.step(state.board, action)
        result = replace(
            result, next_state=NativeState(result.next_state, result.is_over)
        )
        self.transition_s += time.perf_counter() - start
        return result


class NeuralEvaluator(Evaluator):
    """Same production feature recipe/model, with experimental batching external to search."""

    def __init__(
        self, bank: EvaluatorBank, converter: MorpionFeatureTensorConverter
    ) -> None:
        """Bind actual feature conversion and one explicit model identity."""
        super().__init__()
        self.bank, self.converter = bank, converter
        self.identity = bank.identity
        self.features_s = 0.0
        self.windows: list[int] = []

    def evaluate_batch_items(self, items: Any) -> list[Value]:
        """Convert ordered stored-frame states and return unproved direct estimates."""
        if self.bank.identity != self.identity:
            message = "evaluator identity changed without search replacement"
            raise ValueError(message)
        items = tuple(items)
        if not items:
            return []
        started = time.perf_counter()
        if self.bank.kind in {"transformer", "relational"}:
            rows = self.bank.prepare(
                [ChipState.from_atomheart_state(node.state.board) for node in items]
            )
        else:
            rows = np.empty((len(items), self.bank.width), dtype=np.float32)
            for i, node in enumerate(items):
                features = self.converter.state_to_feature_dict(
                    ChipState.from_atomheart_state(node.state.board)
                )
                rows[i] = [features[name] for name in self.bank.feature_names]
        self.features_s += time.perf_counter() - started
        self.windows.append(len(items))
        return [
            Value(score=float(score), certainty=Certainty.ESTIMATE)
            for score in self.bank.predict(rows)
        ]


class PythonSearch:
    """Own the ordinary Python runtime; expose only the operations measured by the example."""

    def __init__(
        self,
        config: dict[str, Any],
        bank: EvaluatorBank,
        draws: dict[str, list[dict[str, Any]]] | None = None,
    ) -> None:
        """Construct the existing search with actual game/model implementations."""
        self.bank = bank
        self.refresh_nodes: dict[int, Any] | None = None
        self.converter = (
            bank.converter
            if bank.kind in {"transformer", "relational"}
            else MorpionFeatureTensorConverter(
                ChipDynamics(),
                morpion_feature_subset_from_name(
                    "handcrafted_20_core" if bank.kind == "mlp20" else "handcrafted_41"
                ),
            )
        )
        self.evaluator = NeuralEvaluator(bank, self.converter)
        self.dynamics = MeasuredDynamics()
        self.streams = {
            name: DecisionTape(draws[name]) if draws else RecordingRandom(23 + i)
            for i, name in enumerate(("selection", "allocation", "continuation"))
        }
        root = config.get("root")
        board = (
            state_from_geometry(config["variant"], root["points"], root["lines"])
            if root
            else initial_state(Variant(config["variant"]))
        )
        self.runtime = create_search_with_tree_eval_factory(
            state_type=NativeState,
            dynamics=self.dynamics,
            starting_state=NativeState(
                board, self.dynamics.inner.is_terminal_state(board)
            ),
            args=arguments(),
            random_generator=self.streams["selection"],
            master_state_evaluator=self.evaluator,
            state_representation_factory=None,
            node_tree_evaluation_factory=NodeMaxEvaluationFactory(),
            rollout_action_selector=RandomLegalPreferOpenableActionSelector(
                self.streams["continuation"]
            ),
        )
        self.runtime.tree_manager.opening_expansion_executor.allocation_random_generator = self.streams[
            "allocation"
        ]
        self.select_s = self.expand_s = self.evaluate_s = self.backup_s = 0.0

    def advance(self) -> dict[str, Any]:
        """Advance one ordinary search decision and retain its phase measurements."""
        self._check_identity()
        report = self.runtime.step(
            expansion_budget=OpeningExpansionBudget(
                require_complete_initial_batch=True, retain_continuation_edges=False
            )
        )
        self.select_s += report.select_s
        self.expand_s += report.expand_s
        self.evaluate_s += report.evaluate_s
        self.backup_s += report.propagate_s
        selected = self.runtime.node_selector.latest_selection_report
        return dict(
            selected=[
                selected.selected_node_id,
                selected.selected_depth,
                selected.selected_node_rank,
            ],
            nodes=report.nodes_after,
            edges=report.branch_count,
        )

    def _check_identity(self) -> None:
        if self.bank.identity != self.evaluator.identity:
            message = "evaluator identity changed without search replacement"
            raise ValueError(message)

    def replace(self) -> None:
        """Increment the existing evaluator version and bind the selected model."""
        self.runtime.set_evaluator(self.evaluator)
        self.evaluator.identity = self.bank.identity

    def eligible(self) -> list[int]:
        """Capture current unproved candidates in deterministic creation order."""
        self.refresh_nodes = {
            node.id: node
            for node in nodes(self.runtime)
            if not node.all_branches_generated
            and not node.tree_evaluation.has_exact_value()
        }
        return list(self.refresh_nodes)

    def refresh(self, ids: list[int], limit: int) -> None:
        """Use existing direct evaluation and backup for a bounded captured population."""
        self._check_identity()
        if self.refresh_nodes is None:
            message = "stale graph population; call eligible again"
            raise ValueError(message)
        by_id = self.refresh_nodes
        self.runtime.reevaluate_nodes([by_id[i] for i in ids[:limit]])

    def observe(self) -> dict[str, Any]:
        """Export canonical graph evidence for comparisons outside measured work."""

        def value(v: Value | None) -> list[float | str] | None:
            return (
                None
                if v is None
                else [v.score, str(v.certainty).lower().split(".")[-1]]
            )

        result, edges = [], []
        for node in nodes(self.runtime):
            lines, points = canonical(node.state.board)[0]
            evaluation = node.tree_evaluation
            result.append(
                dict(
                    id=node.id,
                    depth=node.tree_depth,
                    points=[list(point) for point in points],
                    lines=[list(line) for line in lines],
                    direct=value(evaluation.direct_value),
                    tree=value(evaluation.tree_value),
                    effective=value(evaluation.get_value()),
                    complete=node.all_branches_generated or node.state.is_terminal,
                    terminal=node.state.is_terminal,
                    parents=[
                        parent.id
                        for parent, branches in node.iter_parent_items()
                        for _ in branches
                    ],
                )
            )
            maps = canonical(node.state.board)[1]
            edges.extend(
                [node.id, list(mapped_action(branch, maps)), child.id]
                for branch, child in node.iter_child_links()
                if child is not None
            )
        edges.sort()
        return dict(nodes=result, edges=edges)

    def metrics(self) -> dict[str, Any]:
        """Return native Python phase counters and observed evaluation window sizes."""
        return dict(
            select_s=self.select_s,
            expand_s=self.expand_s,
            evaluate_s=self.evaluate_s,
            backup_s=self.backup_s,
            features_s=self.evaluator.features_s,
            transition_s=self.dynamics.transition_s,
            legal_s=self.dynamics.legal_s,
            windows=self.evaluator.windows,
        )

    def snapshot(self) -> dict[str, Any]:
        """Use the existing graph codec and retain caller-owned logical RNG streams."""
        self._check_identity()
        return dict(
            contract=self.bank.identity,
            graph=build_search_checkpoint_payload(
                self.runtime, state_codec=NativeCodec()
            ),
            streams={
                name: dict(
                    events=copy.deepcopy(rng.events),
                    cursor=getattr(rng, "cursor", None),
                    state=rng.getstate(),
                )
                for name, rng in self.streams.items()
            },
        )

    def restore(self, snapshot: dict[str, Any]) -> None:
        """Cold-decode the graph; no prediction/feature cache is necessary."""
        if snapshot["contract"] != self.bank.identity:
            message = "snapshot model/numerical contract mismatch"
            raise ValueError(message)
        streams = {}
        for name in ("selection", "allocation", "continuation"):
            row = snapshot["streams"][name]
            rng = (
                DecisionTape(copy.deepcopy(row["events"]), row["cursor"])
                if row["cursor"] is not None
                else RecordingRandom(0)
            )
            rng.setstate(row["state"])
            if row["cursor"] is None:
                rng.events = copy.deepcopy(row["events"])
            streams[name] = rng
        evaluator = NeuralEvaluator(self.bank, self.converter)
        runtime = load_search_from_checkpoint_payload(
            copy.deepcopy(snapshot["graph"]),
            state_codec=NativeCodec(),
            dynamics=self.dynamics,
            args=arguments(),
            state_type=NativeState,
            master_state_value_evaluator=evaluator,
            node_tree_evaluation_factory=NodeMaxEvaluationFactory(),
            state_cache_capacity=0,
        )
        runtime.node_selector.base.random_generator = streams["selection"]
        executor = runtime.tree_manager.opening_expansion_executor
        executor.allocation_random_generator = streams["allocation"]
        executor.rollout_action_selector = RandomLegalPreferOpenableActionSelector(
            streams["continuation"]
        )
        self.runtime, self.evaluator, self.streams = runtime, evaluator, streams
        self.refresh_nodes = None


class NativeCodec(Codec):
    """Keep the consumer's reachable-state identity when using the existing codec."""

    def wrap(self, board: MorpionState) -> NativeState:
        """Restore the maintained identity and actual terminal state together."""
        return NativeState(board, self.dynamics.is_terminal_state(board))
