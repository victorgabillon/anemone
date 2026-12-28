"""Optional CPU inference with explicit shapes and disposable bounded memoization.

This consumer recipe is separate from Chipiron's existing inference/EMA identity.
It returns denormalized model predictions, before depth scaling or backup. It never
updates EMA evidence. A cache miss in a batch recomputes its original whole chunk:
compacting misses would change the numerical context after eviction or recovery.
"""

import hashlib
import json
import platform
import time
from collections import OrderedDict
from dataclasses import asdict
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from chipiron.environments.morpion.players.evaluators.neural_networks.training.continuation import (
    weights_digest,
)
from chipiron.learning.torch_runtime import torch_execution_profile_info

from examples.native_neural.models import Models

if TYPE_CHECKING:
    from numpy.typing import NDArray


@cache
def cpu_identity() -> dict[str, Any]:
    """Record conservative local hardware/build identity, not portability proof."""
    fields = {
        "vendor_id",
        "cpu family",
        "model",
        "model name",
        "stepping",
        "microcode",
        "flags",
    }
    info = Path("/proc/cpuinfo")
    observed = (
        sorted(
            {
                line.strip()
                for line in info.read_text().splitlines()
                if line.split(":")[0].strip() in fields
            }
        )
        if info.exists()
        else []
    )
    return dict(
        machine=platform.machine(),
        capability=torch.backends.cpu.get_cpu_capability(),
        cpu_fields=observed,
        torch_build=torch.__config__.show(),
    )


def numerical_profile() -> dict[str, Any]:
    """Fence mutable backend flags in addition to Chipiron's execution profile."""
    return dict(
        runtime=torch_execution_profile_info().to_metadata(),
        mkldnn_enabled=torch.backends.mkldnn.enabled,
        cpu=cpu_identity(),
    )


class EvaluatorBank:
    """Own three supplied real models; bind one immutable inference recipe at a time.

    Construct after the caller establishes its process numerical settings. Models
    are private: replace() is the only supported mutation boundary. Cache capacity
    counts retained row entries, each retaining at most one bounded chunk key.
    """

    MAX_ROWS = 4096

    def __init__(
        self,
        kind: str = "mlp41",
        mode: str = "scalar",
        chunk_size: int = 16,
        cache_capacity: int = 0,
    ) -> None:
        """Reuse R13's real factory without consuming the caller's Torch RNG."""
        if kind not in {"linear", "mlp20", "mlp41"}:
            message = "Unsupported supplied model kind"
            raise ValueError(message)
        if mode not in {"scalar", "batch"}:
            message = "Inference mode must be scalar or batch"
            raise ValueError(message)
        if type(chunk_size) is not int or not 1 <= chunk_size <= self.MAX_ROWS:
            message = "Chunk size must be an integer in [1, 4096]"
            raise ValueError(message)
        if type(cache_capacity) is not int or not 0 <= cache_capacity <= self.MAX_ROWS:
            message = "Cache capacity must be an integer in [0, 4096]"
            raise ValueError(message)
        self.kind = kind
        self._mode, self._chunk_size = mode, chunk_size
        self._cache_capacity = cache_capacity
        self._cache_bytes = 0
        self._cache_byte_limit = 8 * 1024 * 1024
        with torch.random.fork_rng(devices=[]):
            self._models = Models(kind, batch_size=chunk_size)
        self.feature_names = tuple(self._models.converter.feature_names())
        self.width = len(self.feature_names)
        self._cache: OrderedDict[tuple[str, bytes, int], np.float32] = OrderedDict()
        self._profile = numerical_profile()
        self.reset_metrics()
        self.replace(0.0)

    @property
    def contract(self) -> dict[str, Any]:
        """Return independent JSON data suitable for a consumer recovery envelope."""
        return json.loads(self._contract_json)

    @property
    def identity(self) -> str:
        """Identify model contents and this explicit consumer numerical recipe."""
        return self._identity

    @property
    def offset(self) -> float:
        """Return the supplied model recipe label; this is not a score offset."""
        return self._offset

    @property
    def metrics(self) -> dict[str, Any]:
        """Return counters/timings; batch-shape counts have bounded cardinality."""
        return {**self._metrics, "batch_shapes": dict(self._metrics["batch_shapes"])}

    def reset_metrics(self) -> None:
        """Reset observations without changing models or retained predictions."""
        self._metrics: dict[str, Any] = dict(
            requested=0,
            inferred=0,
            hits=0,
            recomputed_hits=0,
            calls=0,
            batch_shapes={},
            validation_s=0.0,
            conversion_s=0.0,
            inference_s=0.0,
            cache_s=0.0,
            predict_s=0.0,
        )

    def _parameter_versions(self) -> tuple:
        return tuple(
            (name, id(value), value._version, str(value.dtype), str(value.device))
            for name, value in self._model.named_parameters()
        )

    def replace(self, offset: float) -> None:
        """Bind supplied weights; equal contents keep identity, unlike search tickets."""
        if isinstance(offset, bool) or offset not in self._models.models:
            message = "Unknown supplied generation; expected 0, 100 or -100"
            raise ValueError(message)
        if numerical_profile() != self._profile:
            message = "Torch numerical profile changed; create a separately bound bank"
            raise ValueError(message)
        model = self._models.models[offset]
        if any(layer.training for layer in model.modules()) or any(
            p.device.type != "cpu" or p.dtype != torch.float32
            for p in model.parameters()
        ):
            message = "Supplied models must remain CPU float32 and eval-only"
            raise ValueError(message)
        self._model, self._offset = model, float(offset)
        model_args = asdict(model.args)
        model_args.pop("feature_subset_name")
        contract = dict(
            schema="native-consumer-inference-v1",
            frame="first-discovery-v1",
            features=dict(
                schema="morpion_handcrafted_v1",
                names=self.feature_names,
                dtype="float32",
                layout="C",
            ),
            model=dict(weights=weights_digest(model), args=model_args),
            numerical=dict(
                runtime=self._profile,
                device="cpu",
                parameter_dtype="float32",
                forward="scalar_1d" if self._mode == "scalar" else "fixed_chunks_2d",
                chunk_size=1 if self._mode == "scalar" else self._chunk_size,
                partition="original_request_order",
                padding="none",
                cache_miss_policy="recompute_original_chunk",
            ),
            output="denormalized_float32_before_depth_scaling",
        )
        self._contract_json = json.dumps(
            contract, sort_keys=True, separators=(",", ":")
        )
        self._identity = hashlib.sha256(self._contract_json.encode()).hexdigest()
        self._versions = self._parameter_versions()

    def _validate(self, rows: NDArray[np.float32]) -> None:
        if not isinstance(rows, np.ndarray) or rows.dtype != np.dtype("float32"):
            message = "Inputs must be a native float32 NumPy array"
            raise ValueError(message)
        if (
            rows.ndim != 2
            or rows.shape[1] != self.width
            or len(rows) > self.MAX_ROWS
            or not rows.flags.c_contiguous
            or not np.isfinite(rows).all()
        ):
            message = "Inputs require finite C-contiguous rows, exact schema width and at most 4096 rows"
            raise ValueError(message)
        if numerical_profile() != self._profile:
            message = "Torch numerical profile changed after binding"
            raise ValueError(message)
        if torch.is_autocast_enabled("cpu"):
            message = "The bound float32 consumer does not permit CPU autocast"
            raise ValueError(message)
        if self._parameter_versions() != self._versions or any(
            layer.training for layer in self._model.modules()
        ):
            message = "Model weights or evaluation mode changed; replace before reuse"
            raise ValueError(message)

    def _infer(self, rows: NDArray[np.float32]) -> NDArray[np.float32]:
        started = time.perf_counter()
        # Borrow ordinary buffers for this synchronous call; copy read-only input
        # so Torch cannot expose an unsupported writable view of immutable memory.
        tensor = torch.from_numpy(rows if rows.flags.writeable else rows.copy())
        argument = tensor[0] if self._mode == "scalar" else tensor
        self._metrics["conversion_s"] += time.perf_counter() - started
        started = time.perf_counter()
        with torch.no_grad():
            scores = self._model(argument)
        self._metrics["inference_s"] += time.perf_counter() - started
        started = time.perf_counter()
        values = scores.detach().reshape(-1).numpy().copy()
        if (
            values.dtype != np.float32
            or len(values) != len(rows)
            or not np.isfinite(values).all()
        ):
            message = "Model returned invalid ordered float32 predictions"
            raise ValueError(message)
        self._metrics["conversion_s"] += time.perf_counter() - started
        self._metrics["inferred"] += len(rows)
        shape = "x".join(str(size) for size in argument.shape)
        shapes = self._metrics["batch_shapes"]
        shapes[shape] = shapes.get(shape, 0) + 1
        return values

    def _chunk(self, rows: NDArray[np.float32]) -> NDArray[np.float32]:
        if not self._cache_capacity:
            return self._infer(rows)
        started = time.perf_counter()
        payload = rows.tobytes()
        keys = [(self._identity, payload, index) for index in range(len(rows))]
        cached = [self._cache.get(key) for key in keys]
        hits = sum(value is not None for value in cached)
        self._metrics["hits"] += hits
        if hits == len(rows):
            for key in keys:
                self._cache.move_to_end(key)
            result = np.asarray(cached, dtype=np.float32)
            self._metrics["cache_s"] += time.perf_counter() - started
            return result
        self._metrics["cache_s"] += time.perf_counter() - started
        result = self._infer(rows)
        started = time.perf_counter()
        self._metrics["recomputed_hits"] += hits
        if any(
            old is not None and old.tobytes() != new.tobytes()
            for old, new in zip(cached, result, strict=True)
        ):
            message = (
                "Recomputed cached prediction changed in the same numerical context"
            )
            raise ValueError(message)
        for key, value in zip(keys, result, strict=True):
            if key not in self._cache:
                self._cache_bytes += len(payload) + 128
            self._cache[key] = value
            self._cache.move_to_end(key)
            while (
                len(self._cache) > self._cache_capacity
                or self._cache_bytes > self._cache_byte_limit
            ):
                removed, _ = self._cache.popitem(last=False)
                self._cache_bytes -= len(removed[1]) + 128
        self._metrics["cache_s"] += time.perf_counter() - started
        return result

    def predict(self, rows: NDArray[np.float32]) -> NDArray[np.float32]:
        """Return one ordered owned float32 score per row, with no search mutation."""
        started = time.perf_counter()
        self._validate(rows)
        self._metrics["validation_s"] += time.perf_counter() - started
        self._metrics["requested"] += len(rows)
        self._metrics["calls"] += 1
        result = np.empty(len(rows), dtype=np.float32)
        size = 1 if self._mode == "scalar" else self._chunk_size
        for start in range(0, len(rows), size):
            stop = min(start + size, len(rows))
            result[start:stop] = self._chunk(rows[start:stop])
        self._metrics["predict_s"] += time.perf_counter() - started
        return result
