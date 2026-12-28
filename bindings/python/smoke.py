"""Exercise the optional binary with only the Python standard library installed."""

import gc
import importlib.util
import json
import sys
from array import array
from pathlib import Path
from typing import Any


def load(path: Path, class_name: str = "MorpionSearch") -> Any:
    """Import the explicit artifact; no package installer or source imports."""
    spec = importlib.util.spec_from_file_location("anemone_native_consumer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, class_name)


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
            search.apply(token, scores, first["nodes"])
        except ValueError, BufferError:
            pass
        else:
            message = "invalid response accepted"
            raise AssertionError(message)
        assert search.observe() == before
    search.replace("replacement")
    current = search.request()
    assert current["token"] != first["token"]
    search.apply(current["token"], array("f", [0]), current["nodes"])
    search.configure("null")
    search.advance()
    request = search.request()
    search.apply(request["token"], array("f", [1] * request["rows"]), request["nodes"])
    snapshot = search.snapshot()
    cold = native(json.dumps({**config, "session": "second"}))
    cold.restore(snapshot, "replacement", "restored")
    assert cold.observe() == search.observe()
    assert cold.eligible() != search.eligible()
    for owner in (search, cold):
        owner.advance()
        request = owner.request()
        owner.apply(
            request["token"], array("f", [2] * request["rows"]), request["nodes"]
        )
    assert cold.snapshot() == search.snapshot()
    del search, cold
    assert bytes(first["data"]) == saved
    assert "torch" not in sys.modules and "anemone" not in sys.modules
    print(
        "optional bridge: owned buffers, refusals, generation and cold continuation PASS"
    )


def integer(path: Path) -> None:
    """Check the optional step-aware owner without Python game or Torch imports."""
    native = load(path, "IntegerSearch")
    owner = native(4, 7, "integer-smoke")

    def settle(search: Any) -> None:
        request = search.request()
        if request is not None:
            search.apply(
                request["token"],
                array("d", [-float(state[1]) for state in request["states"]]),
                request["nodes"],
            )

    settle(owner)
    old_epoch = json.loads(owner.source())["epoch"]
    snapshot = owner.snapshot()
    cold = native.from_snapshot(snapshot, "integer-cold")
    assert json.loads(cold.source())["epoch"] != old_epoch
    try:
        cold.patch(old_epoch, 0, [0], array("d", [1]))
    except ValueError:
        pass
    else:
        message = "restored Integer owner accepted a stale epoch"
        raise AssertionError(message)
    assert cold.snapshot() == snapshot
    for _ in range(3):
        for search in (owner, cold):
            search.advance()
            settle(search)
        assert cold.snapshot() == owner.snapshot()
    rows = json.loads(cold.observe())["nodes"]
    assert [row["state"] for row in rows] == [
        [4, 7],
        [2, 8],
        [3, 8],
        [2, 9],
        [1, 9],
        [1, 10],
    ]
    assert rows[0]["effective"]["score"] == -9
    assert rows[1]["outgoing"][0]["child"] == rows[1]["outgoing"][1]["child"]
    assert cold.recommendation() == "half"
    assert "torch" not in sys.modules and "anemone" not in sys.modules
    print("optional Integer bridge: offsets, parallel edges and cold continuation PASS")


def retention(path: Path) -> None:
    """Record resident plateau after releasing repeated settled native owners."""
    native = load(path)
    resident = []
    for batch in range(4):
        for i in range(10):
            owner = native(
                json.dumps(
                    dict(
                        variant="5D",
                        subset="handcrafted_41",
                        contract="retention",
                        session=f"{batch}:{i}",
                    )
                )
            )
            for step in range(3):
                request = owner.request()
                owner.apply(
                    request["token"],
                    array("f", [1] * request["rows"]),
                    request["nodes"],
                )
                if step == 0:
                    owner.configure("null")
                if step < 2:
                    owner.advance()
            del request, owner
        gc.collect()
        rss = next(
            line
            for line in Path("/proc/self/status").read_text().splitlines()
            if line.startswith("VmRSS:")
        )
        resident.append(int(rss.split()[1]))
    print(
        json.dumps(dict(cycles=40, after_each_ten_kib=resident, retained_buffers=False))
    )


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "--retention":
        retention(Path(sys.argv[1]).resolve())
    else:
        run(Path(sys.argv[1]).resolve())
        integer(Path(sys.argv[1]).resolve())
