"""Exercise the optional binary with only the Python standard library installed."""

import importlib.util
import json
import sys
from array import array
from pathlib import Path
from typing import Any


def load(path: Path) -> Any:
    """Import the explicit artifact; no package installer or source imports."""
    spec = importlib.util.spec_from_file_location("anemone_native_consumer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MorpionSearch


def run(path: Path) -> None:
    """Check owned buffers, atomic refusals, replacement and settled recovery."""
    native = load(path)
    config = dict(
        variant="5D", subset="handcrafted_41", contract="smoke", session="first"
    )
    search = native(json.dumps(config))
    first = search.request()
    saved = bytes(first["data"])
    before = search.observe()
    for token, scores in (
        ("foreign", array("f", [0])),
        (first["token"], array("f", [float("nan")])),
        (first["token"], array("f")),
        (first["token"], array("d", [0])),
    ):
        try:
            search.apply(token, scores)
        except ValueError, BufferError:
            pass
        else:
            message = "invalid response accepted"
            raise AssertionError(message)
        assert search.observe() == before
    search.replace("replacement")
    current = search.request()
    assert current["token"] != first["token"]
    search.apply(current["token"], array("f", [0]))
    search.configure("null")
    search.advance()
    request = search.request()
    search.apply(request["token"], array("f", [1] * request["rows"]))
    snapshot = search.snapshot()
    cold = native(json.dumps({**config, "session": "second"}))
    cold.restore(snapshot, "replacement", "restored")
    assert cold.observe() == search.observe()
    assert cold.eligible() != search.eligible()
    for owner in (search, cold):
        owner.advance()
        request = owner.request()
        owner.apply(request["token"], array("f", [2] * request["rows"]))
    assert cold.snapshot() == search.snapshot()
    del search, cold
    assert bytes(first["data"]) == saved
    assert "torch" not in sys.modules and "anemone" not in sys.modules
    print(
        "optional bridge: owned buffers, refusals, generation and cold continuation PASS"
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
