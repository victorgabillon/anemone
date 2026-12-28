"""Optional real entity Transformers; Python owns conversion and bounded padding."""

import hashlib
import json
import time
from dataclasses import asdict
from itertools import pairwise
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from chipiron.environments.morpion.players.evaluators.neural_networks.entity_relations import (
    MORPION_ENTITY_RELATION_SCHEMA,
    MORPION_ENTITY_RELATION_TYPE_COUNT,
    MorpionRelationalEntityTokenConverter,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.entity_tokens import (
    MorpionEntityTokenConverter,
    morpion_entity_token_feature_names,
    morpion_entity_token_input_representation,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.model import (
    MorpionRegressorArgs,
    build_morpion_regressor,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.training.continuation import (
    weights_digest,
)

from examples.native_consumer.inference import numerical_profile

if TYPE_CHECKING:
    from chipiron.environments.morpion.types import MorpionState
    from numpy.typing import NDArray


def entity_tensor_rows(
    request: dict[str, Any], *, relational: bool
) -> list[tuple[torch.Tensor, ...]]:
    """Decode the owned default entity25 wire layout for existing Python models."""

    def view(data: Any, dtype: torch.dtype, width: int) -> torch.Tensor:
        if isinstance(data, bytearray):
            return (
                torch.frombuffer(data, dtype=dtype)
                if data
                else torch.empty(0, dtype=dtype)
            ).reshape(-1, width)
        return torch.tensor(data, dtype=dtype).reshape(-1, width)

    entities = view(request["data"], torch.float32, 25)
    relations = view(request["relations"], torch.long, 3)
    offsets, roffsets = request["entity_offsets"], request["relation_offsets"]
    if (
        len(offsets) != request["rows"] + 1
        or len(roffsets) != len(offsets)
        or offsets[0] != 0
        or roffsets[0] != 0
        or offsets[-1] != len(entities)
        or roffsets[-1] != len(relations)
        or any(a >= b for a, b in pairwise(offsets))
        or any(a > b for a, b in pairwise(roffsets))
    ):
        message = "malformed native row offsets"
        raise ValueError(message)
    return [
        (entities[a:b], relations[roffsets[i] : roffsets[i + 1]])
        if relational
        else (entities[a:b],)
        for i, (a, b) in enumerate(pairwise(offsets))
    ]


class TransformerBank:
    """Use actual Chipiron/Coral models with supplied weights and no prediction cache.

    Rows retain their original request order. Each fixed chunk pads to its longest
    entity/relation sequence; removing or moving a peer changes numerical context.
    Limits bound retained inputs and dense attention shapes, not total process RSS.
    """

    MAX_ROWS = 4096
    MAX_INPUT_BYTES = 16 * 1024 * 1024
    MAX_ATTENTION_BYTES = 64 * 1024 * 1024

    def __init__(
        self,
        kind: str = "transformer",
        mode: str = "scalar",
        chunk_size: int = 16,
        cache_capacity: int = 0,
        *,
        max_tokens: int = 1536,
        global_geometry_features: str = "none",
        edge_token_mode: str = "drawn_only",
        latent_window_move_features: str = "none",
        pooling: str = "value_token",
    ) -> None:
        """Bind a small, CPU-only test architecture without consuming caller RNG."""
        if kind not in {"transformer", "relational"} or mode not in {"scalar", "batch"}:
            message = "Expected transformer/relational and scalar/batch"
            raise ValueError(message)
        if type(chunk_size) is not int or not 1 <= chunk_size <= 16:
            message = "Transformer chunk size must be an integer in [1, 16]"
            raise ValueError(message)
        if type(cache_capacity) is not int or cache_capacity != 0:
            message = "Transformer prediction caching is not supported"
            raise ValueError(message)
        if type(max_tokens) is not int or not 1 <= max_tokens <= 1536:
            message = "Token capacity must be an integer in [1, 1536]"
            raise ValueError(message)
        self.kind, self._mode, self._chunk_size = kind, mode, chunk_size
        self.max_tokens = max_tokens
        representation = morpion_entity_token_input_representation(
            global_geometry_features, edge_token_mode, latent_window_move_features
        )
        self.feature_names = morpion_entity_token_feature_names(
            global_geometry_features, latent_window_move_features
        )
        self.width = len(self.feature_names)
        converter_type = (
            MorpionRelationalEntityTokenConverter
            if kind == "relational"
            else MorpionEntityTokenConverter
        )
        self.converter = converter_type(
            max_tokens=max_tokens,
            global_geometry_features=global_geometry_features,
            edge_token_mode=edge_token_mode,
            latent_window_move_features=latent_window_move_features,
        )
        relation_args = (
            dict(
                entity_relation_schema=MORPION_ENTITY_RELATION_SCHEMA,
                entity_relation_type_count=MORPION_ENTITY_RELATION_TYPE_COUNT,
                relation_bias_scale=0.25,
            )
            if kind == "relational"
            else {}
        )
        self.args = MorpionRegressorArgs(
            model_kind=(
                "relation_biased_entity_token_transformer_value_net"
                if kind == "relational"
                else "entity_token_transformer_value_net"
            ),
            entity_max_tokens=max_tokens,
            global_geometry_features=global_geometry_features,
            edge_token_mode=edge_token_mode,
            latent_window_move_features=latent_window_move_features,
            entity_input_feature_dim=self.width,
            entity_validity_feature_index=self.feature_names.index("validity"),
            entity_d_model=16,
            entity_n_head=2,
            # Entity relations affect the value token only in a subsequent layer.
            entity_n_layer=2,
            entity_dim_feedforward=32,
            entity_dropout_ratio=0.0,
            entity_pooling=pooling,
            **relation_args,
        )
        self._models = {}
        with torch.random.fork_rng(devices=[]):
            for offset, scale in ((0.0, 1.0), (100.0, 1.125), (-100.0, 0.875)):
                torch.manual_seed(1741)
                model = build_morpion_regressor(self.args).cpu().float().eval()
                with torch.no_grad():
                    for parameter in model.parameters():
                        parameter.mul_(scale)
                    if kind == "relational":
                        bias = model.net.relation_bias.weight
                        values = torch.arange(bias.numel(), dtype=torch.float32)
                        bias.copy_(((values % 11 - 5) * scale / 8).reshape(bias.shape))
                        bias[0].zero_()
                self._models[offset] = model
        self._profile = numerical_profile()
        self._representation = representation
        self.reset_metrics()
        self.replace(0.0)

    @property
    def identity(self) -> str:
        """Identify weights, input schema, frame and numerical execution recipe."""
        return self._identity

    @property
    def contract(self) -> dict[str, Any]:
        """Return independently owned JSON data for consumer recovery validation."""
        return json.loads(self._contract_json)

    @property
    def offset(self) -> float:
        """Return the supplied model generation label, not an additive score."""
        return self._offset

    @property
    def metrics(self) -> dict[str, Any]:
        """Return phase measurements without exposing mutable counters."""
        return {**self._metrics, "batch_shapes": dict(self._metrics["batch_shapes"])}

    def reset_metrics(self) -> None:
        """Reset observations without changing inference identity."""
        self._metrics: dict[str, Any] = dict(
            requested=0,
            inferred=0,
            hits=0,
            recomputed_hits=0,
            calls=0,
            batch_shapes={},
            validation_s=0.0,
            features_s=0.0,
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

    def _validate_runtime(self) -> None:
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

    def replace(self, offset: float) -> None:
        """Bind one supplied model; search separately advances evaluator tickets."""
        if isinstance(offset, bool) or offset not in self._models:
            message = "Unknown supplied generation; expected 0, 100 or -100"
            raise ValueError(message)
        if numerical_profile() != self._profile:
            message = "Torch numerical profile changed; create a separately bound bank"
            raise ValueError(message)
        model = self._models[offset]
        if any(layer.training for layer in model.modules()) or any(
            p.device.type != "cpu" or p.dtype != torch.float32
            for p in model.parameters()
        ):
            message = "Supplied models must remain CPU float32 and eval-only"
            raise ValueError(message)
        self._model, self._offset = model, float(offset)
        contract = dict(
            schema="native-consumer-entity-inference-v1",
            frame="first-discovery-v1",
            features=dict(
                schema=self._representation,
                names=self.feature_names,
                dtype="float32",
                layout="C",
                max_tokens=self.max_tokens,
            ),
            relations=(
                dict(
                    schema=MORPION_ENTITY_RELATION_SCHEMA,
                    dtype="int64",
                    order="source_destination_type",
                    padding_type=0,
                )
                if self.kind == "relational"
                else None
            ),
            model=dict(
                weights=weights_digest(model),
                args=asdict(model.args),
                supplied_recipe="seed1741-scaled-nonzero-relations-v1",
            ),
            numerical=dict(
                runtime=self._profile,
                device="cpu",
                parameter_dtype="float32",
                forward="scalar_2d" if self._mode == "scalar" else "fixed_chunks_3d",
                chunk_size=1 if self._mode == "scalar" else self._chunk_size,
                partition="original_request_order",
                padding="chunk_max_zero_tail",
                cache_miss_policy="no_cache",
            ),
            output="denormalized_float32_before_depth_scaling",
        )
        self._contract_json = json.dumps(
            contract, sort_keys=True, separators=(",", ":")
        )
        self._identity = hashlib.sha256(self._contract_json.encode()).hexdigest()
        self._versions = self._parameter_versions()

    def prepare(self, states: list[MorpionState]) -> list[tuple[torch.Tensor, ...]]:
        """Extract exact existing positional inputs, separately timing conversion."""
        self._validate_runtime()
        if not isinstance(states, list) or len(states) > self.MAX_ROWS:
            message = "Prepare requires a list of at most 4096 states"
            raise ValueError(message)
        started = time.perf_counter()
        prepared = []
        size = 0
        try:
            for state in states:
                row = self.converter.state_to_model_input_tensors(state)
                size += sum(t.numel() * t.element_size() for t in row)
                if size > self.MAX_INPUT_BYTES:
                    message = "Prepared entity inputs exceed the 16 MiB allowance"
                    raise ValueError(message)
                prepared.append(row)
        finally:
            self._metrics["features_s"] += time.perf_counter() - started
        return prepared

    def from_native_buffers(
        self, request: dict[str, Any]
    ) -> list[tuple[torch.Tensor, ...]]:
        """View owned native buffers without reconstructing game states or token objects."""
        if self._representation != "morpion_entity_tokens_v1":
            message = "native buffers require the default entity25 schema"
            raise ValueError(message)

        return entity_tensor_rows(request, relational=self.kind == "relational")

    def _validate(self, rows: list[tuple[torch.Tensor, ...]]) -> None:
        self._validate_runtime()
        if not isinstance(rows, list) or len(rows) > self.MAX_ROWS:
            message = "Inputs require a list of at most 4096 positional tensor tuples"
            raise ValueError(message)
        size = 0
        arity = 2 if self.kind == "relational" else 1
        for row in rows:
            if not isinstance(row, tuple) or len(row) != arity:
                message = "Incorrect positional input arity"
                raise ValueError(message)
            for index, tensor in enumerate(row):
                dtype, width = (
                    (torch.float32, self.width) if index == 0 else (torch.long, 3)
                )
                if (
                    not isinstance(tensor, torch.Tensor)
                    or tensor.ndim != 2
                    or tensor.shape[1] != width
                    or tensor.dtype != dtype
                    or tensor.device.type != "cpu"
                    or not tensor.is_contiguous()
                    or tensor.requires_grad
                    or not torch.isfinite(tensor).all()
                ):
                    message = "Inputs require finite contiguous CPU tensors in their exact schema"
                    raise ValueError(message)
                size += tensor.numel() * tensor.element_size()
            if not 1 <= len(row[0]) <= self.max_tokens:
                message = "Entity count exceeds the bound model capacity"
                raise ValueError(message)
        if size > self.MAX_INPUT_BYTES:
            message = "Prepared entity inputs exceed the 16 MiB allowance"
            raise ValueError(message)
        chunk_size = 1 if self._mode == "scalar" else self._chunk_size
        for start in range(0, len(rows), chunk_size):
            chunk = rows[start : start + chunk_size]
            sequence = max(len(row[0]) for row in chunk) + 1
            dense_bytes = len(chunk) * self.args.entity_n_head * sequence * sequence * 4
            if dense_bytes > self.MAX_ATTENTION_BYTES:
                message = "Padded dense attention exceeds the 64 MiB allowance"
                raise ValueError(message)

    def predict(self, rows: list[tuple[torch.Tensor, ...]]) -> NDArray[np.float32]:
        """Predict ordered rows without crossing dependent search decisions."""
        started = time.perf_counter()
        self._validate(rows)
        self._metrics["validation_s"] += time.perf_counter() - started
        self._metrics["requested"] += len(rows)
        self._metrics["calls"] += 1
        result = np.empty(len(rows), dtype=np.float32)
        chunk_size = 1 if self._mode == "scalar" else self._chunk_size
        for start in range(0, len(rows), chunk_size):
            chunk = rows[start : start + chunk_size]
            phase = time.perf_counter()
            inputs = (
                chunk[0]
                if self._mode == "scalar"
                else tuple(
                    torch.nn.utils.rnn.pad_sequence(list(tensors), batch_first=True)
                    for tensors in zip(*chunk, strict=True)
                )
            )
            self._metrics["conversion_s"] += time.perf_counter() - phase
            phase = time.perf_counter()
            with torch.no_grad():
                output = self._model(*inputs)
            self._metrics["inference_s"] += time.perf_counter() - phase
            phase = time.perf_counter()
            values = output.detach().reshape(-1).numpy()
            if (
                values.dtype != np.float32
                or len(values) != len(chunk)
                or not np.isfinite(values).all()
            ):
                message = "Model returned invalid ordered float32 predictions"
                raise ValueError(message)
            result[start : start + len(chunk)] = values
            self._metrics["conversion_s"] += time.perf_counter() - phase
            self._metrics["inferred"] += len(chunk)
            shape = ";".join(
                "x".join(str(n) for n in tensor.shape) for tensor in inputs
            )
            shapes = self._metrics["batch_shapes"]
            if shape not in shapes and len(shapes) >= 128:
                shape = "other"
            shapes[shape] = shapes.get(shape, 0) + 1
        self._metrics["predict_s"] += time.perf_counter() - started
        return result
