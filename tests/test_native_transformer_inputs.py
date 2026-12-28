"""Optional real Transformer inputs; base Anemone requires no neural packages."""

import importlib
import json
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture(scope="module")
def optional_transformers() -> tuple[Any, Any, Any]:
    """Use only explicitly available, compatible neural dependencies."""
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    pytest.importorskip("chipiron")
    pytest.importorskip("coral")
    module = importlib.import_module("examples.native_consumer.transformer")
    return np, torch, module.TransformerBank


@pytest.fixture(scope="module")
def states(optional_transformers: Any) -> list[Any]:
    """Preserve asymmetric physical frames and include heterogeneous token counts."""
    from chipiron.environments.morpion.types import MorpionDynamics

    from examples.native_neural.geometry import state_from_geometry, transformed

    fixture = json.loads(
        (
            Path(__file__).parents[1] / "specs/fixtures/morpion-features-v1.json"
        ).read_text()
    )
    first = next(c for c in fixture["cases"] if c["name"] == "5T-first-representative")
    root = next(c for c in fixture["cases"] if c["name"] == "5T-0")
    raw = state_from_geometry("5T", first["points"], first["lines"])
    positions = [
        raw,
        transformed(raw, first["canonical_symmetry"]),
        state_from_geometry("5T", root["points"], root["lines"]),
    ]
    return [MorpionDynamics().wrap_atomheart_state(position) for position in positions]


@pytest.mark.parametrize("kind", ["transformer", "relational"])
def test_actual_inputs_scalar_batch_and_heterogeneous_padding(
    kind: str, optional_transformers: Any, states: list[Any], record_property: Any
) -> None:
    """Observe real rounding and ranks while checking schema, masking and RNG."""
    np, torch, bank_type = optional_transformers
    before = torch.get_rng_state().clone()
    scalar = bank_type(kind)
    batched = bank_type(kind, mode="batch", chunk_size=3)
    assert torch.equal(before, torch.get_rng_state())
    rows = scalar.prepare(states)
    assert len({len(row[0]) for row in rows}) > 1
    assert not torch.equal(rows[0][0], rows[1][0])
    for row, state in zip(rows, states, strict=True):
        expected = scalar.converter.state_to_model_input_tensors(state)
        assert all(torch.equal(a, b) for a, b in zip(row, expected, strict=True))
    assert scalar.contract["model"]["weights"] == batched.contract["model"]["weights"]
    expected, actual = scalar.predict(rows), batched.predict(rows)
    assert expected[0] != expected[1]
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)
    assert actual.dtype == np.float32 and actual.flags.owndata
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
    assert scalar.identity != batched.identity
    padded = []
    validity = scalar.feature_names.index("validity")
    for row in rows:
        tokens = torch.cat((row[0], torch.full((2, scalar.width), 123.0)))
        tokens[-2:, validity] = 0
        padded.append((tokens, *row[1:]))
    np.testing.assert_allclose(batched.predict(padded), actual, rtol=2e-5, atol=2e-6)
    assert scalar.metrics["features_s"] > 0
    assert scalar.metrics["inferred"] == 3
    assert torch.equal(before, torch.get_rng_state())


@pytest.mark.parametrize(
    ("config", "width", "suffix"),
    [
        ({}, 25, "tokens_v1"),
        ({"global_geometry_features": "normalization_extent"}, 26, "global_extent_v2"),
        ({"edge_token_mode": "drawn_and_prospective"}, 25, "prospective_edges_v2"),
        ({"latent_window_move_features": "promoted_only"}, 26, "promoted_windows_v2"),
        ({"latent_window_move_features": "promoted_and_blocked"}, 28, "windows_v3"),
        (
            {"latent_window_move_features": "promoted_and_blocked_corrected"},
            28,
            "corrected_v4",
        ),
    ],
)
def test_supported_representation_schemas(
    config: dict[str, str],
    width: int,
    suffix: str,
    optional_transformers: Any,
    states: list[Any],
) -> None:
    """Use the production mode selectors, including extended relational widths."""
    np, _, bank_type = optional_transformers
    bank = bank_type("relational", mode="batch", chunk_size=2, **config)
    rows = bank.prepare(states[:2])
    assert bank.width == width and bank.feature_names.index("validity") == 24
    assert bank.contract["features"]["schema"].endswith(suffix)
    assert all(row[0].shape[1] == width for row in rows)
    assert np.isfinite(bank.predict(rows)).all()


def test_relations_are_active_empty_or_rejected(
    optional_transformers: Any, states: list[Any]
) -> None:
    """Nonzero directed bias affects actual predictions; invalid edges refuse."""
    np, torch, bank_type = optional_transformers
    bank = bank_type("relational")
    row = bank.prepare(states[:1])[0]
    assert len(row[1]) > 0
    empty = (row[0], torch.empty((0, 3), dtype=torch.long))
    assert not np.array_equal(bank.predict([row]), bank.predict([empty]))
    bias = bank._model.net.relation_bias.weight
    assert torch.count_nonzero(bias[0]) == 0 and torch.count_nonzero(bias[1:]) > 0
    for relations in (
        torch.tensor([[len(row[0]), 0, 1]]),
        torch.tensor([[0, -1, 1]]),
        torch.tensor([[0, 0, 16]]),
        torch.tensor([[0, 0, -1]]),
        row[1].float(),
    ):
        with pytest.raises(ValueError):
            bank.predict([(row[0], relations)])
    padded = torch.cat((row[0], torch.zeros((1, bank.width))))
    with pytest.raises(ValueError):
        bank.predict([(padded, torch.tensor([[len(row[0]), 0, 1]]))])
    global_only = bank_type("relational", max_tokens=1)
    global_row = global_only.prepare(states[:1])
    assert global_row[0][1].shape == (0, 3)
    assert np.isfinite(global_only.predict(global_row)).all()


def test_replacement_identity_and_runtime_refusal(
    optional_transformers: Any, states: list[Any]
) -> None:
    """Weights, padding partition and numerical profile are explicit identities."""
    np, torch, bank_type = optional_transformers
    bank = bank_type("relational", mode="batch", chunk_size=2)
    rows = bank.prepare(states)
    original, identity = bank.predict(rows), bank.identity
    bank.replace(100.0)
    assert bank.identity != identity
    assert not np.array_equal(bank.predict(rows), original)
    bank.replace(-100.0)
    assert bank.identity != identity
    bank.replace(0.0)
    assert bank.identity == identity
    np.testing.assert_array_equal(bank.predict(rows), original)
    cold = bank_type("relational", mode="batch", chunk_size=2)
    assert cold.identity == identity
    np.testing.assert_array_equal(cold.predict(rows), original)
    assert bank_type("relational", mode="batch", chunk_size=3).identity != identity
    assert bank.contract["numerical"]["padding"] == "chunk_max_zero_tail"
    with (
        torch.autocast("cpu", dtype=torch.bfloat16),
        pytest.raises(ValueError, match="autocast"),
    ):
        bank.predict(rows)
    old_backend = torch.backends.mkldnn.enabled
    try:
        torch.backends.mkldnn.enabled = not old_backend
        with pytest.raises(ValueError, match="numerical profile changed"):
            bank.predict(rows)
    finally:
        torch.backends.mkldnn.enabled = old_backend
    with torch.no_grad():
        next(bank._model.parameters()).add_(1)
    with pytest.raises(ValueError, match="weights or evaluation mode"):
        bank.predict(rows)


def test_bounds_empty_and_invalid_config(optional_transformers: Any) -> None:
    """Enforce payload and dense-attention allowances before model execution."""
    np, torch, bank_type = optional_transformers
    for config in (
        {"cache_capacity": 1},
        {"chunk_size": 17},
        {"chunk_size": True},
        {"max_tokens": 1537},
        {"max_tokens": 0},
        {"kind": "other"},
        {
            "edge_token_mode": "drawn_and_prospective",
            "global_geometry_features": "normalization_extent",
        },
    ):
        with pytest.raises(ValueError):
            bank_type(**config)
    bank = bank_type("relational", mode="batch", chunk_size=16)
    empty = bank.predict([])
    assert empty.dtype == np.float32 and empty.shape == (0,)
    tokens = torch.zeros((1536, bank.width), dtype=torch.float32)
    tokens[:, 24] = 1
    row = (tokens, torch.empty((0, 3), dtype=torch.long))
    with pytest.raises(ValueError, match="attention"):
        bank.predict([row] * 16)
    with pytest.raises(ValueError, match="16 MiB"):
        bank.predict([row] * 110)
    with pytest.raises(ValueError, match="4096"):
        bank.prepare([None] * 4097)
    with pytest.raises(ValueError, match="exact schema"):
        bank.predict([(tokens.double(), row[1])])
    assert bank.metrics["inferred"] == 0
