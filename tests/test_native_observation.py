"""Bounded observations through the optional real PyO3 transport."""

import json
import os
from array import array

import pytest


@pytest.mark.parametrize("variant", ["5T", "5D"])
def test_native_observation_source_and_write_fences(variant: str) -> None:
    """Keep geometry optional and reject unsettled, stale and restored handles."""
    path = os.environ.get("ANEMONE_NATIVE_EXTENSION")
    if not path:
        pytest.skip("explicit optional extension required")
    from examples.native_consumer.native_search import Extension

    owner = Extension(path).module.MorpionSearch(
        json.dumps(
            dict(
                variant=variant,
                subset="geometry",
                contract="observation-test",
                session="observation-test",
                opening="all_children",
                refresh_policy="estimated_direct",
            )
        )
    )
    with pytest.raises(ValueError, match="settled"):
        owner.source()
    request = owner.request()
    owner.apply(request["token"], array("f", [1.0] * request["rows"]), request["nodes"])
    source = json.loads(owner.source())
    page = json.loads(owner.observation_page(source["epoch"], source["revision"], 0, 1))
    assert page["source"] == source
    assert page["next"] is None
    assert "state" not in page["nodes"][0]
    scalar = json.loads(
        owner.observation_nodes(
            source["epoch"], source["revision"], [0], include_edges=False
        )
    )["nodes"][0]
    assert scalar == {
        key: value
        for key, value in page["nodes"][0].items()
        if key not in {"incoming", "outgoing"}
    }
    full = json.loads(
        owner.observation_nodes(
            source["epoch"], source["revision"], [0], True, True, True
        )
    )
    assert full["nodes"][0]["physical_state"]["variant"] == variant
    assert full["nodes"][0]["pv"] == []
    owner.patch(source["epoch"], source["generation"], [0], array("d", [1.0]))
    with pytest.raises(ValueError, match="stale"):
        owner.observation_nodes(source["epoch"], source["revision"], [0])
    after = json.loads(owner.source())
    row = json.loads(owner.observation_nodes(after["epoch"], after["revision"], [0]))[
        "nodes"
    ][0]
    assert row["direct"] == page["nodes"][0]["direct"]
    assert row["prediction_revision"] == page["nodes"][0]["prediction_revision"] + 1
    saved = owner.snapshot()
    restored = type(owner).from_snapshot(
        saved, "observation-test", "observation-new-owner"
    )
    restored_source = json.loads(restored.source())
    assert restored_source["epoch"] != after["epoch"]
    assert json.loads(
        restored.observation_nodes(
            restored_source["epoch"], restored_source["revision"], [0]
        )
    )["nodes"] == [row]
    with pytest.raises(ValueError):
        type(owner).from_snapshot(saved, "wrong-model", "observation-wrong")
    owner.restore(saved, "observation-test", "observation-cold")
    with pytest.raises(ValueError, match="stale"):
        owner.observation_nodes(after["epoch"], after["revision"], [0])
    cold = json.loads(owner.source())
    assert cold["epoch"] != after["epoch"]
    assert json.loads(owner.observation_nodes(cold["epoch"], cold["revision"], [0]))[
        "nodes"
    ] == [row]
