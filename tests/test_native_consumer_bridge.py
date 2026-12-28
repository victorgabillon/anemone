"""Optional extension boundary; explicitly select an offline built shared library."""

import copy
import json
import os
import uuid
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture(scope="module")
def optional_bridge() -> tuple[Any, Any, Any]:
    """Keep the normal Anemone installation independent of the consumer stack."""
    path = os.environ.get("ANEMONE_NATIVE_EXTENSION")
    if not path:
        pytest.skip("set ANEMONE_NATIVE_EXTENSION to the optional local cdylib")
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    pytest.importorskip("chipiron")
    from examples.native_consumer.inference import EvaluatorBank
    from examples.native_consumer.native_search import Extension

    return np, EvaluatorBank, Extension(Path(path)).module.MorpionSearch


def new(native: Any, bank: Any, root: Any = None) -> Any:
    """Give every foreign client a distinct namespace, including across processes."""
    return native(
        json.dumps(
            dict(
                variant="5T",
                subset="handcrafted_41",
                contract=bank.identity,
                session=uuid.uuid4().hex,
                root=root,
            )
        )
    )


def satisfy(np: Any, search: Any, bank: Any) -> Any:
    """Submit actual ordered predictions from the owned feature buffer."""
    r = search.request()
    if r is not None:
        rows = np.frombuffer(r["data"], dtype=np.float32).reshape(
            r["rows"], r["columns"]
        )
        search.apply(r["token"], bank.predict(rows), r["nodes"])
    return r


def test_owned_buffers_and_atomic_refusals(optional_bridge: Any) -> None:
    """Bad dtype/layout/size/value and stale/cross-session replies preserve retry."""
    np, bank_type, native = optional_bridge
    bank = bank_type()
    search = new(native, bank)
    r = search.request()
    values = np.zeros(r["rows"], dtype=np.float32)
    before = search.observe()
    for wrong in (
        values.astype(np.float64),
        values.reshape(-1, 1),
        np.empty(0, dtype=np.float32),
        np.full(len(values), np.nan, dtype=np.float32),
    ):
        with pytest.raises((ValueError, BufferError)):
            search.apply(r["token"], wrong, r["nodes"])
        assert search.observe() == before
    with pytest.raises(ValueError):
        search.snapshot()
    other = new(native, bank)
    other.request()
    with pytest.raises(ValueError):
        other.apply(r["token"], values, r["nodes"])
    search.replace(bank.identity)
    with pytest.raises(ValueError):
        search.apply(r["token"], values, r["nodes"])
    replacement = satisfy(np, search, bank)
    assert replacement["token"] != r["token"]
    saved = bytes(r["data"])
    search.configure("null")
    search.advance()
    pending = search.request()
    assert pending["rows"] > 1
    strided = np.zeros(pending["rows"] * 2, dtype=np.float32)[::2]
    with pytest.raises(ValueError):
        search.apply(pending["token"], strided, pending["nodes"])
    satisfy(np, search, bank)
    del search
    assert bytes(r["data"]) == saved  # storage survives graph mutation/destruction


def test_asymmetric_root_replacement_and_cold_continuation(
    optional_bridge: Any,
) -> None:
    """First physical root, fresh epochs and two later expansions survive restore."""
    np, bank_type, native = optional_bridge
    fixture = json.loads(
        (
            Path(__file__).parents[1] / "specs/fixtures/morpion-features-v1.json"
        ).read_text()
    )
    case = next(c for c in fixture["cases"] if c["name"] == "5T-first-representative")
    bank = bank_type("linear", mode="batch")
    search = new(native, bank, dict(points=case["points"], lines=case["lines"]))
    r = search.request()
    np.testing.assert_array_equal(
        np.frombuffer(r["data"], dtype=np.float32),
        np.asarray(case["features"][0], dtype=np.float32),
    )
    satisfy(np, search, bank)
    search.configure("null")
    search.advance()
    satisfy(np, search, bank)
    population = json.loads(search.eligible())
    bank.replace(100.0)
    search.replace(bank.identity)
    search.refresh(population["epoch"], population["nodes"][:8], 8)
    satisfy(np, search, bank)
    snapshot = search.snapshot()
    original = search.observe()
    for broken, identity in (
        (snapshot, "wrong-contract"),
        (b'{"version":1}', bank.identity),
        (b"bad", bank.identity),
    ):
        with pytest.raises(ValueError):
            search.restore(broken, identity, uuid.uuid4().hex)
        assert search.observe() == original
    restored = new(native, bank)
    cold_bank = bank_type("linear", mode="batch")
    cold_bank.replace(100.0)
    restored.restore(snapshot, cold_bank.identity, uuid.uuid4().hex)
    assert restored.observe() == original
    with pytest.raises(ValueError, match="epoch"):
        restored.refresh(population["epoch"], population["nodes"][:8], 8)
    for _ in range(2):
        assert restored.advance() == search.advance()
        satisfy(np, search, bank)
        satisfy(np, restored, cold_bank)
        assert restored.observe() == search.observe()
    assert restored.snapshot() == search.snapshot()


@pytest.mark.parametrize("backend", ["python", "native"])
def test_wrapper_generation_fence_and_restored_population(
    optional_bridge: Any, backend: str
) -> None:
    """Both consumer drivers reject replacement omissions and old recovery populations."""
    _, bank_type, _ = optional_bridge
    from examples.native_consumer.native_search import Extension, NativeSearch
    from examples.native_consumer.python_search import PythonSearch

    bank = bank_type("linear")
    peer = (
        Extension(Path(os.environ["ANEMONE_NATIVE_EXTENSION"]))
        if backend == "native"
        else None
    )
    try:
        search = (
            NativeSearch(dict(variant="5D"), bank, peer)
            if peer
            else PythonSearch(dict(variant="5D"), bank)
        )
        before = search.observe()
        bank.replace(100.0)
        with pytest.raises(ValueError, match="identity"):
            search.advance()
        assert search.observe() == before
        search.replace()
        search.advance()
        ids = search.eligible()[:4]
        snapshot = search.snapshot()
        if backend == "python":
            original_runtime = search.runtime
            broken = copy.deepcopy(snapshot)
            broken["streams"]["continuation"]["state"] = ()
            with pytest.raises((ValueError, IndexError)):
                search.restore(broken)
            assert search.runtime is original_runtime
        search.restore(snapshot)
        with pytest.raises(ValueError, match=r"epoch|population"):
            search.refresh(ids, 4)
        search.refresh(search.eligible()[:4], 4)
    finally:
        if peer:
            peer.close()


def test_terminal_bypasses_model(optional_bridge: Any) -> None:
    """A certified terminal root needs no external prediction, even after restore."""
    _, bank_type, native = optional_bridge
    fixture = json.loads(
        (
            Path(__file__).parents[1] / "specs/fixtures/morpion-features-v1.json"
        ).read_text()
    )
    case = next(
        c for c in fixture["cases"] if c["variant"] == "5T" and len(c["lines"]) == 68
    )
    bank = bank_type()
    search = new(native, bank, dict(points=case["points"], lines=case["lines"]))
    assert search.request() is None
    root = json.loads(search.observe())["nodes"][0]
    assert root["terminal"] and root["effective"] == [68.0, "terminal"]
    search.restore(search.snapshot(), bank.identity, uuid.uuid4().hex)
    assert search.request() is None
    assert bank.metrics["requested"] == 0


def test_labelled_replies_cancellation_and_retry(optional_bridge: Any) -> None:
    """Row labels refuse reorder/duplication; cancellation invalidates only the reply."""
    np, bank_type, native = optional_bridge
    bank = bank_type("linear")
    search = new(native, bank)
    satisfy(np, search, bank)
    search.configure("null")
    settled = search.snapshot()
    with pytest.raises(ValueError, match="InitialResourceRefused"):
        search.advance(stop_after=0)
    assert search.snapshot() == settled  # includes all three RNGs
    search.advance(stop_after=1)  # admitted initial work survives interruption
    request = search.request()
    assert request["rows"] > 1
    before = search.observe()
    values = np.zeros(request["rows"], dtype=np.float32)
    for nodes in (request["nodes"][::-1], [request["nodes"][0]] * request["rows"]):
        with pytest.raises(ValueError):
            search.apply(request["token"], values, nodes)
        assert search.observe() == before
    search.cancel_inference()
    with pytest.raises(ValueError):
        search.apply(request["token"], values, request["nodes"])
    with pytest.raises(ValueError):
        search.snapshot()
    retry = search.request()
    assert retry["token"] != request["token"]
    assert retry["nodes"] == request["nodes"]
    assert bytes(retry["data"]) == bytes(request["data"])
    search.apply(retry["token"], values, retry["nodes"])
    with pytest.raises(ValueError):
        search.apply(retry["token"], values, retry["nodes"])
    snapshot = search.snapshot()
    cold = new(native, bank)
    cold.restore(snapshot, bank.identity, uuid.uuid4().hex)
    for owner in (search, cold):
        owner.advance()
        satisfy(np, owner, bank)
    assert cold.snapshot() == search.snapshot()


def test_model_exception_keeps_pending_work_retryable(
    optional_bridge: Any, monkeypatch: Any
) -> None:
    """An inference exception never accepts partial predictions or consumes a new step."""
    _, bank_type, _ = optional_bridge
    from examples.native_consumer.native_search import Extension, NativeSearch

    bank = bank_type("linear")
    peer = Extension(Path(os.environ["ANEMONE_NATIVE_EXTENSION"]))
    control_peer = Extension(Path(os.environ["ANEMONE_NATIVE_EXTENSION"]))
    try:
        search = NativeSearch(dict(variant="5D"), bank, peer)
        control = NativeSearch(dict(variant="5D"), bank, control_peer)
        original = bank.predict

        def fail(_rows: Any) -> Any:
            message = "synthetic inference interruption"
            raise RuntimeError(message)

        monkeypatch.setattr(bank, "predict", fail)
        with pytest.raises(RuntimeError, match="synthetic inference"):
            search.advance()
        with pytest.raises(ValueError):
            search.snapshot()
        monkeypatch.setattr(bank, "predict", original)
        search.cancel_inference()
        search.evaluate()
        control.advance()
        assert search.observe() == control.observe()
        assert search.snapshot() == control.snapshot()
    finally:
        peer.close()
        control_peer.close()


def test_independent_threads_and_safe_owner_transfer(optional_bridge: Any) -> None:
    """Independent searches and serial owner transfer do not rely on thread-local drops."""
    from array import array
    from concurrent.futures import ThreadPoolExecutor

    _, _, native = optional_bridge
    config = dict(variant="5D", subset="handcrafted_41", contract="thread-test")

    def run(index: int) -> bytes:
        search = native(json.dumps(dict(config, session=str(index))))
        for step in range(3):
            request = search.request()
            search.apply(
                request["token"], array("f", [1] * request["rows"]), request["nodes"]
            )
            if step == 0:
                search.configure("null")
            if step < 2:
                search.advance()
        return search.snapshot()

    foreign = native(json.dumps(dict(config, session="main")))
    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = list(pool.map(run, [0, 1]))
        assert pool.submit(foreign.observe).result() == foreign.observe()
    assert a == b


def test_arbitrary_geometry_root_is_exported_in_supplied_frame(
    optional_bridge: Any,
) -> None:
    """Custom sparse starting geometry survives canonical storage and cold recovery."""
    from array import array

    _, _, native = optional_bridge
    root = dict(points=[[0, 0], [1, 0], [2, 0], [3, 0]], lines=[])
    config = dict(
        variant="5D",
        subset="geometry",
        contract="geometry",
        session="custom",
        root=root,
    )
    owner = native(json.dumps(config))
    first = owner.request()
    row = json.loads(first["geometry"])[0]
    assert row == dict(variant="5D", **root)
    owner.apply(first["token"], array("f", [0]), first["nodes"])
    owner.configure("null")
    snapshot = owner.snapshot()
    owner.restore(snapshot, "geometry", "fresh-custom")
    population = json.loads(owner.eligible())
    owner.refresh(population["epoch"], population["nodes"], 1)
    fresh = owner.request()
    with pytest.raises(ValueError):
        owner.apply(first["token"], array("f", [0]), first["nodes"])
    assert fresh["geometry"] == first["geometry"]
    owner.apply(fresh["token"], array("f", [0]), fresh["nodes"])
    owner.advance()
    pending = owner.request()
    if pending:
        owner.apply(
            pending["token"], array("f", [0] * pending["rows"]), pending["nodes"]
        )
    assert json.loads(owner.observe())["edges"]


@pytest.mark.parametrize("variant", ["5T", "5D"])
def test_accepted_f64_patch_and_all_child_boundary(
    optional_bridge: Any, variant: str
) -> None:
    """EMA is applied once in Python; direct binary64 scores survive the boundary."""
    np, bank_type, native = optional_bridge
    bank = bank_type("linear")
    owner = native(
        json.dumps(
            dict(
                variant=variant,
                subset="handcrafted_41",
                contract=bank.identity,
                session="patch",
                refresh_policy="estimated_direct",
                opening="all_children",
            )
        )
    )
    satisfy(np, owner, bank)
    owner.configure("null")
    result = json.loads(owner.advance())
    assert result["paths"] == []
    satisfy(np, owner, bank)
    population = json.loads(owner.eligible())
    ids = population["nodes"][:2]
    generation = json.loads(owner.metrics())["generation"]
    values = np.array([0.12345678912345678, -2.123456789123456], dtype=np.float64)
    owner.patch(population["epoch"], generation, ids, values)
    rows = {r["id"]: r for r in json.loads(owner.observe())["nodes"]}
    assert [rows[i]["direct"][0] for i in ids] == values.tolist()
    settled = owner.snapshot()
    for epoch, gen, nodes, scores in (
        ("stale", generation, ids, values),
        (population["epoch"], generation + 1, ids, values),
        (population["epoch"], generation, [ids[0], ids[0]], values),
        (population["epoch"], generation, ids, np.array([1.0, np.nan])),
        (population["epoch"], generation, ids, values.astype(np.float32)),
    ):
        with pytest.raises((ValueError, BufferError)):
            owner.patch(epoch, gen, nodes, scores)
        assert owner.snapshot() == settled
    owner.restore(settled, bank.identity, "cold")
    with pytest.raises(ValueError):
        owner.patch(population["epoch"], generation, ids, values)
    assert json.loads(owner.advance())["paths"] == []


def test_bounded_binary_envelope_and_legacy_reader(optional_bridge: Any) -> None:
    """Keep exact core validation and explicit ceilings while avoiding JSON byte arrays."""
    np, bank_type, native = optional_bridge
    bank = bank_type("linear")
    owner = new(native, bank)
    satisfy(np, owner, bank)
    owner.configure("null")
    owner.advance()
    satisfy(np, owner, bank)
    data = owner.snapshot()
    assert data[:8] == b"ANMCNS02"
    length = int.from_bytes(data[8:12], "little")
    metadata = json.loads(data[12 : 12 + length])
    graph = data[12 + length :]
    legacy = json.dumps(
        {**metadata, "version": 1, "graph": list(graph)}, separators=(",", ":")
    ).encode()
    assert len(data) < len(legacy) * 0.6
    cold = new(native, bank)
    cold.restore(legacy, bank.identity, "legacy")
    assert cold.observe() == owner.observe()
    assert cold.snapshot() == data
    wrong_meta = json.dumps({**metadata, "max_nodes": 9999}).encode()
    mismatched_capacity = (
        b"ANMCNS02" + len(wrong_meta).to_bytes(4, "little") + wrong_meta + graph
    )
    for corrupt in (
        mismatched_capacity,
        data[:10],
        b"ANMCNS02" + (16385).to_bytes(4, "little"),
        data[:-1],
        data + b"extra",
    ):
        with pytest.raises(ValueError):
            cold.restore(corrupt, bank.identity, "invalid")
        assert cold.snapshot() == data
    for limit in (0, -1, 100001, True):
        with pytest.raises(ValueError):
            native(
                json.dumps(
                    dict(
                        variant="5T",
                        subset="handcrafted_41",
                        contract=bank.identity,
                        session="limit",
                        max_nodes=limit,
                    )
                )
            )
    limited = native(
        json.dumps(
            dict(
                variant="5T",
                subset="handcrafted_41",
                contract=bank.identity,
                session="limit",
                max_nodes=1,
                opening="all_children",
            )
        )
    )
    satisfy(np, limited, bank)
    limited.configure("null")
    before = limited.snapshot()
    with pytest.raises(ValueError):
        limited.advance()
    assert limited.snapshot() == before
