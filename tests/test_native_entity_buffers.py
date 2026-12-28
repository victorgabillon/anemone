"""Exact optional native entity buffers through the actual Transformer models."""

import json
import os
import uuid
from typing import Any

import pytest


@pytest.mark.parametrize("variant", ["5T", "5D"])
@pytest.mark.parametrize("kind", ["transformer", "relational"])
def test_native_tensor_views_match_actual_converter(variant: str, kind: str) -> None:
    """Preserve row order, physical frames, truncation, masks and both numerical profiles."""
    path = os.environ.get("ANEMONE_NATIVE_EXTENSION")
    if not path:
        pytest.skip("explicit optional extension required")
    torch = pytest.importorskip("torch")
    pytest.importorskip("chipiron")
    from chipiron.environments.morpion.types import MorpionState

    from examples.native_consumer.native_search import Extension
    from examples.native_consumer.transformer import TransformerBank
    from examples.native_neural.geometry import state_from_geometry

    def owner(subset: str, bank: Any) -> Any:
        return Extension(path).module.MorpionSearch(
            json.dumps(
                dict(
                    variant=variant,
                    subset=subset,
                    contract=bank.identity,
                    session=uuid.uuid4().hex,
                    max_tokens=bank.max_tokens,
                )
            )
        )

    for mode in ("scalar", "batch"):
        bank = TransformerBank(kind, mode, max_tokens=120)
        geometry = owner("geometry", bank)
        buffers = owner(
            "entity25_relations" if kind == "relational" else "entity25", bank
        )
        retained = None
        for step in range(3):
            raw, packed = geometry.request(), buffers.request()
            assert raw["nodes"] == packed["nodes"]
            states = [
                MorpionState.from_atomheart_state(
                    state_from_geometry(row["variant"], row["points"], row["lines"])
                )
                for row in json.loads(raw["geometry"])
            ]
            expected, actual = bank.prepare(states), bank.from_native_buffers(packed)
            assert all(
                torch.equal(a, b)
                for erow, arow in zip(expected, actual, strict=True)
                for a, b in zip(erow, arow, strict=True)
            )
            before, after = bank.predict(expected), bank.predict(actual)
            assert (before == after).all()
            geometry.apply(raw["token"], before, raw["nodes"])
            buffers.apply(packed["token"], after, packed["nodes"])
            assert geometry.observe() == buffers.observe()
            if step == 0:
                geometry.configure("null")
                buffers.configure("null")
                retained = (actual[0][0], actual[0][0].clone())
            if step < 2:
                assert geometry.advance() == buffers.advance()
        saved = buffers.snapshot()
        buffers.restore(saved, bank.identity, "cold")
        assert geometry.advance() == buffers.advance()
        assert torch.equal(*retained)
        del geometry, buffers
        assert torch.equal(*retained)  # tensor owns its bytearray beyond graph lifetime
