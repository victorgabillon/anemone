"""One persistent native search peer; Python owns models and numerical policy."""

import importlib.util
import json
import selectors
import subprocess
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from examples.native_consumer.inference import EvaluatorBank


class Process:
    """Trusted local reference transport; one line/response per coarse operation."""

    def __init__(self, path: str | Path) -> None:
        """Start one owned native peer and bound its response wait."""
        self.process = subprocess.Popen(
            [str(Path(path).resolve())],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.selector = selectors.DefaultSelector()
        self.selector.register(self.process.stdout, selectors.EVENT_READ)
        self.boundary_s = 0.0

    def call(self, op: str, **args: Any) -> Any:
        """Exchange one bounded response; transport timing includes native work."""
        started = time.perf_counter()
        if isinstance(args.get("scores"), np.ndarray):
            args["scores"] = args["scores"].tolist()
        self.process.stdin.write(
            json.dumps(dict(op=op, **args), allow_nan=False, separators=(",", ":"))
            + "\n"
        )
        self.process.stdin.flush()
        if not self.selector.select(60):
            self.process.kill()
            message = "native response timeout"
            raise TimeoutError(message)
        line = self.process.stdout.readline(16 * 1024 * 1024 + 1)
        if not line.endswith("\n") or len(line) > 16 * 1024 * 1024:
            message = "oversized/incomplete native response"
            raise ValueError(message)
        result = json.loads(line)
        if op in {"request", "apply", "advance", "replace", "refresh"}:
            self.boundary_s += time.perf_counter() - started
        if "error" in result:
            raise ValueError(result["error"])
        return result["ok"]

    def close(self) -> None:
        """Release pipes and join the owned peer, reporting an unsuccessful exit."""
        self.selector.close()
        self.process.stdin.close()
        self.process.stdout.close()
        if self.process.wait(timeout=10):
            message = "native peer failed"
            raise RuntimeError(message)


class NativeSearch:
    """Keep the same driver for the process baseline and optional extension."""

    def __init__(
        self,
        config: dict[str, Any],
        bank: EvaluatorBank,
        transport: Process | Extension,
        draws: dict[str, list[dict[str, Any]]] | None = None,
    ) -> None:
        """Bind a fresh graph session and satisfy its initial evaluation request."""
        native_entities = config.get("native_entities", False)
        if native_entities and (
            bank.kind not in {"transformer", "relational"}
            or bank.contract["features"]["schema"] != "morpion_entity_tokens_v1"
        ):
            message = "native entity buffers require the default entity25 schema"
            raise ValueError(message)
        config = {**config, "max_tokens": getattr(bank, "max_tokens", 1536)}
        self.bank, self.transport = bank, transport
        self.identity = bank.identity
        self.windows: list[int] = []
        self.conversion_s = 0.0
        self.transport.call(
            "new",
            **config,
            session=uuid.uuid4().hex,
            contract=bank.identity,
            subset=(
                ("entity25_relations" if bank.kind == "relational" else "entity25")
                if native_entities
                else "geometry"
                if bank.kind in {"transformer", "relational"}
                else "handcrafted_20_core"
                if bank.kind == "mlp20"
                else "handcrafted_41"
            ),
        )
        self.evaluate()
        self.transport.call("configure", draws=draws)

    def _check_identity(self) -> None:
        if self.bank.identity != self.identity:
            message = "evaluator identity changed without search replacement"
            raise ValueError(message)

    def evaluate(self) -> None:
        """Apply one ordered owned feature buffer through the bound model recipe."""
        self._check_identity()
        request = self.transport.call("request")
        if request is None:
            return
        self.windows.append(request["rows"])
        started = time.perf_counter()
        if request.get("entity_offsets") is not None:
            rows = self.bank.from_native_buffers(request)
        elif request.get("geometry") is not None:
            from chipiron.environments.morpion.types import MorpionState

            from examples.native_neural.geometry import state_from_geometry

            geometry = request["geometry"]
            if isinstance(geometry, str):
                geometry = json.loads(geometry)
            states = [
                MorpionState.from_atomheart_state(
                    state_from_geometry(row["variant"], row["points"], row["lines"])
                )
                for row in geometry
            ]
            self.conversion_s += time.perf_counter() - started
            rows = self.bank.prepare(states)
        elif isinstance(request["data"], bytearray):
            rows = np.frombuffer(request["data"], dtype=np.float32).reshape(
                request["rows"], request["columns"]
            )
        else:
            rows = np.asarray(request["data"], dtype=np.float32).reshape(
                request["rows"], request["columns"]
            )
        if request.get("geometry") is None:
            self.conversion_s += time.perf_counter() - started
        scores = self.bank.predict(rows)
        self.transport.call(
            "apply", token=request["token"], scores=scores, nodes=request["nodes"]
        )

    def cancel_inference(self) -> None:
        """Reject the outstanding response; retry evaluation before advancing or saving."""
        self.transport.call("cancel_inference")

    def advance(self) -> dict[str, Any]:
        """Perform one native search decision and its dependent evaluations."""
        self._check_identity()
        report = self.transport.call("advance")
        self.evaluate()
        return report

    def replace(self) -> None:
        """Bind the bank's selected model as the next search evaluator generation."""
        self.transport.call("replace", contract=self.bank.identity)
        self.identity = self.bank.identity

    def eligible(self) -> list[int]:
        """Capture reevaluation candidates with their current public graph epoch."""
        population = self.transport.call("eligible")
        self.epoch = population["epoch"]
        return population["nodes"]

    def refresh(self, ids: list[int], limit: int) -> None:
        """Reevaluate a bounded population; the native owner rejects stale epochs."""
        self._check_identity()
        self.transport.call("refresh", epoch=self.epoch, nodes=ids, limit=limit)
        self.evaluate()

    def observe(self) -> dict[str, Any]:
        """Export canonical graph evidence for untimed comparisons."""
        result = self.transport.call("observe")
        result["edges"].sort()
        return result

    def metrics(self) -> dict[str, Any]:
        """Return phase counters; transport calls overlap native phase timings."""
        return dict(
            **self.transport.call("metrics"),
            windows=self.windows,
            transport_call_s=self.transport.boundary_s,
            array_conversion_s=self.conversion_s,
        )

    def snapshot(self) -> bytes | list[int]:
        """Capture a settled graph under the currently bound model contract."""
        self._check_identity()
        return self.transport.call("snapshot")

    def restore(self, snapshot: bytes | list[int]) -> None:
        """Restore with fresh session identity; retained foreign handles become stale."""
        self.transport.call(
            "restore",
            bytes=snapshot,
            contract=self.bank.identity,
            session=uuid.uuid4().hex,
        )
        self.identity = self.bank.identity


class Extension:
    """Load a locally built optional extension without installing any package."""

    def __init__(self, path: str | Path) -> None:
        """Load the explicit shared library and retain one native graph owner."""
        spec = importlib.util.spec_from_file_location("anemone_native_consumer", path)
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        self.search: Any = None
        self.boundary_s = 0.0

    def call(self, op: str, **args: Any) -> Any:
        """Invoke the same coarse operations as the process reference transport."""
        started = time.perf_counter()
        if op == "new":
            self.search = self.module.MorpionSearch(json.dumps(args))
            result = None
        elif op == "configure":
            result = self.search.configure(json.dumps(args["draws"]))
        else:
            result = getattr(self.search, op)(**args)
            if op in {"advance", "eligible", "observe", "metrics", "recommendation"}:
                result = json.loads(result)
        if op in {"request", "apply", "advance", "replace", "refresh"}:
            self.boundary_s += time.perf_counter() - started
        return result

    def close(self) -> None:
        """Drop this transport's native graph owner; returned feature buffers survive."""
        self.search = None
