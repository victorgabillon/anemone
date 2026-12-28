"""Reuse real Chipiron regressors and converters; keep Torch outside native search."""

import time

import torch
from chipiron.environments.morpion.players.evaluators.neural_networks.feature_schema import (
    morpion_feature_subset_from_name,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.model import (
    MorpionRegressorArgs,
    build_morpion_regressor,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.state_to_tensor import (
    MorpionFeatureTensorConverter,
)
from chipiron.environments.morpion.types import MorpionDynamics, MorpionState
from valanga.evaluations import Certainty, Value

from tests.controlled_search.morpion import Evaluator, canonical


class Models:
    """Three deterministic small generations of the actual production model class."""

    def __init__(self, kind: str, batch_size: int = 16) -> None:
        """Build the canonical linear41/MLP20/MLP41 architecture on CPU."""
        self.kind, self.batch_size = kind, batch_size
        self.subset = "handcrafted_20_core" if kind == "mlp20" else "handcrafted_41"
        width = 20 if kind == "mlp20" else 41
        self.args = MorpionRegressorArgs(
            model_kind="linear" if kind == "linear" else "mlp",
            feature_subset_name=self.subset,
            hidden_sizes=None if kind == "linear" else (width, 10, 10),
        )
        self.models = {}
        for offset in (0.0, 100.0, -100.0):
            model = build_morpion_regressor(self.args).cpu().eval()
            scale = {0.0: 1, 100.0: 2, -100.0: 3}[offset]
            with torch.no_grad():
                for i, parameter in enumerate(model.parameters()):
                    # Supplied test weights, not a trained or promoted model.
                    values = ((torch.arange(parameter.numel()) + i) % 7 + 1).float()
                    parameter.copy_((values * scale / 4096).reshape(parameter.shape))
            self.models[offset] = model
        self.converter = MorpionFeatureTensorConverter(
            MorpionDynamics(), morpion_feature_subset_from_name(self.subset)
        )
        self.journal = []
        self.metrics = dict(
            features_s=0.0,
            conversion_s=0.0,
            inference_s=0.0,
            scalar_s=0.0,
            scalar_max_abs=0.0,
        )

    def predict(
        self, inputs: list, offset: float, *, scalar_probe: bool = False
    ) -> list[float]:
        """Actually execute contiguous multi-row inference, separately timing conversion."""
        start = time.perf_counter()
        tensor = torch.tensor(inputs, dtype=torch.float32)
        self.metrics["conversion_s"] += time.perf_counter() - start
        start = time.perf_counter()
        with torch.no_grad():
            output = torch.cat(
                [
                    self.models[offset](chunk).reshape(-1)
                    for chunk in tensor.split(self.batch_size)
                ]
            )
        self.metrics["inference_s"] += time.perf_counter() - start
        if scalar_probe:
            start = time.perf_counter()
            with torch.no_grad():
                scalar = torch.cat(
                    [self.models[offset](row).reshape(-1) for row in tensor]
                )
            self.metrics["scalar_s"] += time.perf_counter() - start
            self.metrics["scalar_max_abs"] = max(
                self.metrics["scalar_max_abs"], float((output - scalar).abs().max())
            )
            torch.testing.assert_close(output, scalar, rtol=2e-6, atol=2e-6)
        return output.tolist()

    def evaluator(self, offset: float = 0.0) -> Evaluator:
        """Construct an R8 evaluator through its existing batch protocol."""
        bank = self

        class NeuralEvaluator(Evaluator):
            def evaluate_batch_items(self, items: object) -> list[Value]:
                """Use actual stored Python frames and production feature extraction."""
                items = tuple(items)
                if not items:
                    return []
                rows = []
                start = time.perf_counter()
                for node in items:
                    board = node.state.board
                    chip = MorpionState.from_atomheart_state(board)
                    feature_dict = bank.converter.state_to_feature_dict(chip)
                    lines, points = canonical(board)[0]
                    rows.append(
                        dict(
                            key=[
                                node.tree_depth,
                                [list(x) for x in lines],
                                [list(x) for x in points],
                            ],
                            points=[list(x) for x in sorted(board.points)],
                            lines=[list(x) for x in sorted(board.played_moves)],
                            features=list(feature_dict.values()),
                            input=[
                                feature_dict[name]
                                for name in bank.converter.feature_names()
                            ],
                        )
                    )
                bank.metrics["features_s"] += time.perf_counter() - start
                scores = bank.predict(
                    [r["input"] for r in rows], self.offset, scalar_probe=True
                )
                self.requests.extend(
                    [r["key"], score] for r, score in zip(rows, scores, strict=True)
                )
                bank.journal.append(dict(offset=self.offset, rows=rows, scores=scores))
                return [
                    Value(score=score, certainty=Certainty.ESTIMATE) for score in scores
                ]

        return NeuralEvaluator(offset)
