"""Save a tiny search to disk and verify exact continuation after restoration.

Save beside first_search.py; run with Python 3.14 and Anemone 0.9.0.
Only this example's temporary checkpoint directory is created and removed.
"""

from dataclasses import replace
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from first_search import GAME, build_search, configuration
from valanga import Color

from anemone.checkpoints import (
    build_search_checkpoint_payload,
    checkpoint_payload_to_jsonable,
    load_search_from_checkpoint_payload,
    load_sharded_search_checkpoint,
    write_sharded_search_checkpoint,
)
from anemone.debug.toy_scenarios.adapters import (
    ToyDynamics,
    ToyState,
    ToyStateValueEvaluator,
)
from anemone.node_evaluation.tree.single_agent.factory import NodeMaxEvaluationFactory
from anemone.node_selector.linoo.types import LinooArgs
from anemone.node_selector.node_selector_types import NodeSelectorType

if TYPE_CHECKING:
    from valanga import BranchKey


# begin-codec
class ToyCodec:
    """Encode IDs and legal actions for this fixed single-agent GAME only."""

    def dump_anchor_ref(self, state: ToyState) -> object:
        """Store the domain ID; GAME itself is supplied by the caller."""
        return state.node_id

    def load_anchor_ref(self, anchor_ref: object) -> ToyState:
        """Reconstruct a known position in the unchanged scenario."""
        if not isinstance(anchor_ref, str) or anchor_ref not in GAME.nodes:
            message = "Unknown toy position"
            raise ValueError(message)
        return ToyState(GAME, anchor_ref, turn=Color.WHITE)

    def dump_delta_from_parent(
        self,
        *,
        parent_state: ToyState,
        child_state: ToyState,
        branch_from_parent: BranchKey | None = None,
    ) -> object:
        """Store a verified parent-to-child action label."""
        children = GAME.nodes[parent_state.node_id].children
        if (
            not isinstance(branch_from_parent, str)
            or children.get(branch_from_parent) != child_state.node_id
        ):
            message = "Action does not connect these toy positions"
            raise ValueError(message)
        return branch_from_parent

    def load_child_from_delta(
        self,
        *,
        parent_state: ToyState,
        delta_ref: object,
        branch_from_parent: BranchKey | None = None,
    ) -> ToyState:
        """Replay a legal action through the existing public dynamics adapter."""
        if (
            not isinstance(delta_ref, str)
            or delta_ref not in GAME.nodes[parent_state.node_id].children
            or (branch_from_parent is not None and branch_from_parent != delta_ref)
        ):
            message = "Invalid toy transition"
            raise ValueError(message)
        return ToyDynamics(GAME).step(parent_state, delta_ref, depth=0).next_state


# end-codec


def require(condition: bool, message: str) -> None:
    """Fail verification even when Python runs with -O."""
    if not condition:
        raise RuntimeError(message)


def run(directory: Path) -> tuple[str, float]:
    """Compare saved fields and RNG state before and after identical continuation."""
    # begin-checkpoint
    base = configuration(6)
    args = replace(
        base,
        node_selector=replace(
            base.node_selector,
            base=LinooArgs(type=NodeSelectorType.LINOO),
        ),
    )
    live_rng = Random(0)
    live = build_search(args, live_rng)
    live.step()  # Open A and B; four terminal edges remain unexplored.
    codec = ToyCodec()
    saved = build_search_checkpoint_payload(live, state_codec=codec)
    write_sharded_search_checkpoint(saved, directory, encoding="jsonl")
    loaded = load_sharded_search_checkpoint(directory)
    restored_rng = Random(999)  # Deliberately different; restore replaces its state.
    restored = load_search_from_checkpoint_payload(
        loaded,
        state_codec=codec,
        dynamics=ToyDynamics(GAME),
        args=args,
        state_type=ToyState,
        master_state_value_evaluator=ToyStateValueEvaluator(GAME),
        random_generator=restored_rng,
        node_tree_evaluation_factory=NodeMaxEvaluationFactory(),
    )
    # end-checkpoint
    # begin-compare
    require(saved.rng_state is not None, "Checkpoint is missing RNG state")
    require(restored_rng.getstate() == live_rng.getstate(), "RNG differs on restore")
    require(
        checkpoint_payload_to_jsonable(saved)
        == checkpoint_payload_to_jsonable(
            build_search_checkpoint_payload(restored, state_codec=codec)
        ),
        "Restored fields differ from the saved checkpoint",
    )
    live_result = live.explore(live_rng)
    restored_result = restored.explore(restored_rng)
    require(
        checkpoint_payload_to_jsonable(
            build_search_checkpoint_payload(live, state_codec=codec)
        )
        == checkpoint_payload_to_jsonable(
            build_search_checkpoint_payload(restored, state_codec=codec)
        ),
        "Fields differ after continuation",
    )
    require(
        restored_rng.getstate() == live_rng.getstate(),
        "RNG differs after continuation",
    )
    require(
        restored_result.branch_recommendation == live_result.branch_recommendation,
        "Recommendations differ after continuation",
    )
    require(
        (restored.tree.nodes_count, restored.tree.branch_count) == (7, 6),
        "Unexpected graph size after continuation",
    )
    # end-compare
    recommendation = restored_result.branch_recommendation
    return recommendation.recommended_name, recommendation.evaluation.score


def main() -> None:
    """Use a fresh disposable directory, leaving no checkpoint in the checkout."""
    with TemporaryDirectory(prefix="anemone-tutorial-") as temporary:
        action, value = run(Path(temporary) / "checkpoint")
    print("restored fields and RNG match before and after continuation")
    print(f"continued: action={action}, root value={value:.1f}, nodes=7, edges=6")


if __name__ == "__main__":
    main()
