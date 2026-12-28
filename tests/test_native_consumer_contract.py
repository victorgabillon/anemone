"""Optional real-model contracts; ordinary Anemone needs neither Torch nor Chipiron."""

import importlib
import json
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture(scope="module")
def optional_models() -> tuple[Any, Any, Any]:
    """Load only in an explicitly compatible optional consumer environment."""
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    pytest.importorskip("chipiron")
    module = importlib.import_module("examples.native_consumer.inference")
    return np, torch, module.EvaluatorBank


@pytest.fixture(scope="module")
def frame_rows(optional_models: tuple[Any, Any, Any]) -> Any:
    """Use R12's asymmetric physical and canonical first-child fixture inputs."""
    np, _, _ = optional_models
    fixture = json.loads(
        (
            Path(__file__).parents[1] / "specs/fixtures/morpion-features-v1.json"
        ).read_text()
    )
    case = next(c for c in fixture["cases"] if c["name"] == "5T-first-representative")
    return np.asarray(
        [case["features"][0], case["features"][case["canonical_symmetry"]]],
        dtype=np.float32,
    )


def test_ordered_schema_frame_and_scalar_forward(
    optional_models: tuple[Any, Any, Any], frame_rows: Any
) -> None:
    """Actual 1D forwards preserve directional inputs, model identity and RNG."""
    np, torch, bank_type = optional_models
    before = torch.get_rng_state().clone()
    bank = bank_type("linear", mode="scalar")
    assert torch.equal(before, torch.get_rng_state())
    assert bank.contract["features"]["names"] == list(bank.feature_names)
    direction = bank.feature_names.index("legal_actions_dir_0")
    assert tuple(frame_rows[:, direction]) == (10, 12)
    scores = bank.predict(frame_rows)
    with torch.no_grad():
        expected = np.asarray(
            [bank._model(torch.from_numpy(row)).item() for row in frame_rows],
            dtype=np.float32,
        )
    np.testing.assert_array_equal(scores, expected)
    assert bank.metrics["batch_shapes"] == {"41": 2}
    assert torch.equal(before, torch.get_rng_state())


@pytest.mark.parametrize("kind", ["linear", "mlp20", "mlp41"])
def test_scalar_batch_and_partial_miss_numerical_observation(
    kind: str,
    optional_models: tuple[Any, Any, Any],
    frame_rows: Any,
    record_property: Any,
) -> None:
    """Observe shape-sensitive rounding without treating closeness as exact parity."""
    np, _, bank_type = optional_models
    scalar = bank_type(kind, mode="scalar")
    batched = bank_type(kind, mode="batch", chunk_size=8)
    full_names = bank_type("linear").feature_names
    indices = [full_names.index(name) for name in scalar.feature_names]
    rows = np.ascontiguousarray(np.tile(frame_rows[:, indices], (8, 1)))
    # Distinct bounded inputs make cache-miss compaction genuinely change row
    # position and batch shape; these are numerical probes, not game positions.
    rows += np.random.default_rng(23).normal(0, 0.1, rows.shape).astype(np.float32)
    expected, actual = scalar.predict(rows), batched.predict(rows)
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)
    missing = np.asarray([0, 3, 5, 6, 8, 10, 15])
    compacted = batched.predict(np.ascontiguousarray(rows[missing]))
    np.testing.assert_allclose(compacted, actual[missing], rtol=2e-6, atol=2e-6)
    record_property("scalar_batch_max_abs", float(np.max(np.abs(actual - expected))))
    record_property("scalar_batch_exact", bool(np.array_equal(actual, expected)))
    record_property(
        "scalar_batch_rank_equal",
        bool(
            np.array_equal(
                np.argsort(actual, kind="stable"), np.argsort(expected, kind="stable")
            )
        ),
    )
    record_property(
        "compaction_max_abs", float(np.max(np.abs(compacted - actual[missing])))
    )
    record_property(
        "compaction_exact", bool(np.array_equal(compacted, actual[missing]))
    )
    assert scalar.identity != batched.identity


def test_partial_cache_keeps_original_chunk_and_cold_values(
    optional_models: tuple[Any, Any, Any], frame_rows: Any
) -> None:
    """Three retained rows do not turn a four-row kernel into a one-row kernel."""
    np, _, bank_type = optional_models
    bank = bank_type(mode="batch", chunk_size=4, cache_capacity=3)
    rows = np.tile(frame_rows, (2, 1))
    expected = bank.predict(rows)
    bank.reset_metrics()
    np.testing.assert_array_equal(bank.predict(rows), expected)
    assert bank.metrics["hits"] == bank.metrics["recomputed_hits"] == 3
    assert bank.metrics["inferred"] == 4
    assert bank.metrics["batch_shapes"] == {"4x41": 1}
    cold = bank_type(mode="batch", chunk_size=4)
    assert cold.identity == bank.identity
    np.testing.assert_array_equal(cold.predict(rows), expected)
    # Changing a peer invalidates the entire context, including unchanged rows.
    rows[0, 0] += 1
    bank.reset_metrics()
    bank.predict(rows)
    assert bank.metrics["hits"] == 0


def test_model_replacement_and_changed_profile_refuse_identity_reuse(
    optional_models: tuple[Any, Any, Any], frame_rows: Any
) -> None:
    """Different contents miss; identical restored contents reuse; drift refuses."""
    np, torch, bank_type = optional_models
    bank = bank_type("linear", cache_capacity=8)
    original, identity = bank.predict(frame_rows), bank.identity
    bank.replace(100.0)
    assert bank.identity != identity
    assert not np.array_equal(bank.predict(frame_rows), original)
    bank.replace(0.0)
    assert bank.identity == identity
    bank.reset_metrics()
    np.testing.assert_array_equal(bank.predict(frame_rows), original)
    assert bank.metrics["hits"] == 2 and bank.metrics["inferred"] == 0
    old_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        with pytest.raises(ValueError, match="numerical profile changed"):
            bank.predict(frame_rows)
    finally:
        torch.set_default_dtype(old_dtype)
    with torch.no_grad():
        next(bank._model.parameters()).add_(1)
    with pytest.raises(ValueError, match="weights or evaluation mode changed"):
        bank.predict(frame_rows)


def test_close_real_predictions_can_reverse_a_decision(
    optional_models: tuple[Any, Any, Any], frame_rows: Any
) -> None:
    """A near-tied asymmetric real model exposes tolerance versus behavior."""
    np, torch, bank_type = optional_models
    bank = bank_type("linear")
    with torch.no_grad():
        bank._model.net.weight.zero_()
        bank._model.net.bias.fill_(1)
        bank._model.net.weight[0, bank.feature_names.index("legal_actions_dir_0")] = (
            2**-23
        )
    bank.replace(0.0)
    correct = bank.predict(frame_rows)
    wrong_frames = bank.predict(np.ascontiguousarray(frame_rows[::-1]))
    np.testing.assert_allclose(correct, wrong_frames, rtol=2e-6, atol=2e-6)
    assert np.argmax(correct) != np.argmax(wrong_frames)
    from tests.scientific_refresh_helpers import runtime

    # This is an actual backed-up principal variation, not just an array argmax.
    graph = {0: [1, 2], 1: [3], 2: [4], 3: [], 4: []}
    searches = [
        runtime(
            graph,
            {0: 0.0, 1: float(scores[0]), 2: float(scores[1]), 3: 0.0, 4: 0.0},
            steps=1,
        )
        for scores in (correct, wrong_frames)
    ]
    assert (
        searches[0].tree.root_node.tree_evaluation.best_branch_sequence
        != searches[1].tree.root_node.tree_evaluation.best_branch_sequence
    )


def test_input_validation_and_empty_request(
    optional_models: tuple[Any, Any, Any], frame_rows: Any
) -> None:
    """Refuse wrong width/dtype/order/nonfinite data before any model execution."""
    np, _, bank_type = optional_models
    bank = bank_type(mode="batch")
    nonfinite = frame_rows.copy()
    nonfinite[0, 0] = np.nan
    for rows in (
        frame_rows.tolist(),
        frame_rows.astype(np.float64),
        frame_rows[:, :-1],
        frame_rows[::-1],
        frame_rows[0],
        nonfinite,
        np.zeros((4097, 41), dtype=np.float32),
    ):
        with pytest.raises(ValueError):
            bank.predict(rows)
    empty = bank.predict(np.empty((0, 41), dtype=np.float32))
    assert empty.dtype == np.float32 and empty.shape == (0,)
    assert bank.metrics["inferred"] == 0


def test_python_cold_continuation_after_model_replacement(optional_models: Any) -> None:
    """The staged Python restore retains actual future decisions and propagated values."""
    _, _, bank_type = optional_models
    from examples.native_consumer.python_search import PythonSearch
    from tests.controlled_search.trace import first_difference

    bank = bank_type("linear", mode="batch")
    search = PythonSearch(dict(variant="5D"), bank)
    for _ in range(2):
        search.advance()
    bank.replace(100.0)
    search.replace()
    search.refresh(search.eligible()[:8], 8)
    snapshot = search.snapshot()
    expected = []
    for _ in range(2):
        selected = search.advance()
        expected.append((selected, search.observe()))
    cold_bank = bank_type("linear", mode="batch")
    cold_bank.replace(100.0)
    restored = PythonSearch(dict(variant="5D"), cold_bank)
    restored.restore(snapshot)
    for selected, graph in expected:
        assert restored.advance() == selected
        assert first_difference(graph, restored.observe()) is None
