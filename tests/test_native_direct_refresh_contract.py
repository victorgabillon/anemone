"""Python consumer witnesses for native estimated-direct refresh policy.

These tiny graphs use maintained Anemone evaluation, propagation and recovery.
Chipiron is optional; its actual protection/blending functions define the
consumer contract without starting Bootstrap, loading models or running games.
"""

import importlib
from typing import TYPE_CHECKING, Any

import pytest
from valanga.evaluations import Certainty

from anemone import NodeValueUpdate
from anemone.checkpoints import (
    build_search_checkpoint_payload,
    load_checkpoint_json_payload,
    load_search_from_checkpoint_payload,
    write_checkpoint_json_payload,
)
from anemone.node_evaluation.tree.single_agent.factory import NodeMaxEvaluationFactory
from tests.fake_yaml_game import FakeYamlDynamics
from tests.scientific_refresh_helpers import Evaluator, runtime, snapshot
from tests.test_checkpoint_load import (
    _ConcreteFakeYamlState,
    _FakeIncrementalStateCheckpointCodec,
)
from tests.test_checkpoint_rollout_rng import _decode_json
from tests.test_refresh_scopes import _build_args

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(scope="module")
def consumer() -> tuple[Any, Any]:
    """Import the real consumer only in an explicitly compatible environment."""
    pytest.importorskip("chipiron")
    prefix = "chipiron.environments.morpion.bootstrap"
    return (
        importlib.import_module(f"{prefix}.runtime.reevaluation_patching"),
        importlib.import_module(f"{prefix}.pipeline_artifacts"),
    )


def model_patch(consumer: tuple[Any, Any], search: Any, score: float) -> Any:
    """Use the production row flags for an unproved active-model prediction."""
    _, artifacts = consumer
    return artifacts.MorpionReevaluationPatch(
        patch_id="direct-refresh-contract",
        created_at_utc="2026-12-28T00:00:00Z",
        evaluator_generation=1,
        evaluator_name="controlled-prediction",
        model_bundle_path="unused-controlled-prediction",
        rows=(
            artifacts.MorpionReevaluationPatchRow(
                node_id=str(search.tree.root_node.id),
                direct_value=score,
                is_exact=False,
                is_terminal=False,
                metadata={"source": "active_model_reevaluation"},
            ),
        ),
    )


@pytest.mark.parametrize("alpha", [1.0, 0.25])
@pytest.mark.parametrize("prediction", [-3.0, 9.0])
def test_complete_tree_refresh_preserves_proof_and_cold_slots(
    consumer: tuple[Any, Any], tmp_path: Path, alpha: float, prediction: float
) -> None:
    """A complete terminal-backed proof never certifies its model's direct slot."""
    graph, values = {0: [1], 1: []}, {0: 9.0, 1: 1.0}
    search = runtime(graph, values, steps=1)
    root = search.tree.root_node
    evaluation = root.tree_evaluation
    assert root.all_branches_generated
    assert evaluation.direct_value.score == 9.0
    assert evaluation.direct_value.certainty == Certainty.ESTIMATE
    proof = evaluation.tree_value
    assert proof.score == 1.0 and proof.certainty == Certainty.FORCED
    before = snapshot(search)
    patching, _ = consumer
    patch, skipped = patching.protect_exact_values_from_model_predictions(
        runtime=search, patch=model_patch(consumer, search, prediction)
    )
    assert not skipped and len(patch.rows) == 1
    result, _ = patching.apply_blended_reevaluation_patch(
        runtime=search,
        patch=patch,
        blend_alpha=alpha,
        blend_metrics=patching.ReevaluationBlendMetrics(),
    )
    assert result.applied_count == 1
    assert evaluation.direct_value.score == (1 - alpha) * 9.0 + alpha * prediction
    assert evaluation.direct_value.certainty == Certainty.ESTIMATE
    assert evaluation.tree_value == evaluation.effective_value == proof
    assert evaluation.effective_value_source.value == "tree_child"
    after = snapshot(search)
    assert after[root.id]["pv"] == before[root.id]["pv"]
    assert {k: v for k, v in after.items() if k != root.id} == {
        k: v for k, v in before.items() if k != root.id
    }

    codec = _FakeIncrementalStateCheckpointCodec(graph)
    path = tmp_path / "direct-refresh.json"
    write_checkpoint_json_payload(
        build_search_checkpoint_payload(search, state_codec=codec), path
    )
    restored = load_search_from_checkpoint_payload(
        _decode_json(load_checkpoint_json_payload(path)[0]),
        state_codec=_FakeIncrementalStateCheckpointCodec(graph),
        dynamics=FakeYamlDynamics(),
        args=_build_args(),
        state_type=_ConcreteFakeYamlState,
        master_state_value_evaluator=Evaluator(values),
        node_tree_evaluation_factory=NodeMaxEvaluationFactory(),
    )
    assert restored.tree.root_node is not root
    assert snapshot(restored) == after


@pytest.mark.parametrize("proof_slot", ["direct", "partial_tree"])
@pytest.mark.parametrize("direct_score", [0.0, 9.0])
def test_direct_and_partial_tree_certificates_refuse_model_refresh(
    consumer: tuple[Any, Any], proof_slot: str, direct_score: float
) -> None:
    """An API-supplied partial proof stays protected even if an estimate hides it."""
    search = runtime({0: [1], 1: []}, {0: 9.0, 1: 1.0})
    root = search.tree.root_node
    search.apply_node_value_updates(
        [
            NodeValueUpdate(
                str(root.id),
                direct_value=1.0,
                backed_up_value=1.0 if proof_slot == "partial_tree" else None,
                is_exact=True,
            )
        ],
        recompute_backups=False,
    )
    if proof_slot == "partial_tree":
        search.apply_node_value_updates(
            [NodeValueUpdate(str(root.id), direct_score, is_exact=False)],
            recompute_backups=False,
        )
        assert not root.all_branches_generated
        assert root.tree_evaluation.has_exact_value() is (direct_score < 1)
    before = snapshot(search)
    patching, _ = consumer
    patch, skipped = patching.protect_exact_values_from_model_predictions(
        runtime=search, patch=model_patch(consumer, search, -3.0)
    )
    assert skipped == (str(root.id),) and not patch.rows
    result, _ = patching.apply_blended_reevaluation_patch(
        runtime=search,
        patch=patch,
        blend_alpha=1.0,
        blend_metrics=patching.ReevaluationBlendMetrics(),
    )
    assert result.applied_count == 0
    assert snapshot(search) == before


def test_equal_score_refresh_advances_evaluator_provenance() -> None:
    """Accepted equal predictions update native provenance without changing proof.

    This covers Anemone's evaluator version, not Chipiron's separate EMA ledger.
    """
    values = {0: 9.0, 1: 1.0}
    search = runtime({0: [1], 1: []}, values, steps=1)
    root = search.tree.root_node
    before = snapshot(search)
    assert root.tree_evaluation.direct_evaluation_version == 0
    search.set_evaluator(Evaluator(values))
    report = search.reevaluate_nodes([root])
    assert report.reevaluated_count == 1 and report.changed_count == 0
    assert report.evaluator_version == 1
    assert root.tree_evaluation.direct_evaluation_version == 1
    assert snapshot(search) == before
