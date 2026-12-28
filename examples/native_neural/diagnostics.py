"""Bounded CPU probes: genuine batches, real bundles, and Coral entity inference."""

import argparse
import json
import resource
import statistics
import tempfile
import time
from pathlib import Path

import torch
from chipiron.environments.morpion.players.evaluators.neural_evaluator import (
    load_morpion_evaluator_from_model_bundle,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.bundle import (
    save_morpion_model_bundle,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.entity_tokens import (
    MorpionEntityTokenConverter,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.model import (
    MorpionRegressorArgs,
    build_morpion_regressor,
)
from chipiron.environments.morpion.types import MorpionDynamics

from examples.native_neural.features import FIXTURE
from examples.native_neural.geometry import state_from_geometry, transformed
from examples.native_neural.models import Models


def main() -> None:
    """Use fresh supplied weights and temporary bundles; never open a scientific model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(23)
    fixture = json.loads(FIXTURE.read_text())
    case = next(c for c in fixture["cases"] if c["name"] == "5T-first-representative")
    raw = state_from_geometry("5T", case["points"], case["lines"])
    rotated = transformed(raw, case["canonical_symmetry"])
    dyn = MorpionDynamics()
    states = [dyn.wrap_atomheart_state(raw), dyn.wrap_atomheart_state(rotated)]
    terminal_case = next(c for c in fixture["cases"] if c["name"] == "5T-68")
    terminal = dyn.wrap_atomheart_state(
        state_from_geometry("5T", terminal_case["points"], terminal_case["lines"])
    )
    result = dict(torch=torch.__version__, threads=torch.get_num_threads(), models={})
    with tempfile.TemporaryDirectory(prefix="anemone-neural-test-") as temporary:
        for kind in ("linear", "mlp20", "mlp41"):
            bank = Models(kind)
            model = bank.models[0.0]
            inputs = torch.stack([bank.converter.state_to_tensor(s) for s in states])
            # Exactly 128 identical ordered rows for every batch-size comparison.
            tensor = inputs.repeat(64, 1)
            timings = {}
            with torch.no_grad():
                reference = torch.cat([model(row).reshape(-1) for row in tensor])
                for size in (1, 8, 32, 128):
                    samples = []
                    for _ in range(6):
                        started = time.perf_counter()
                        outputs = torch.cat(
                            [model(chunk).reshape(-1) for chunk in tensor.split(size)]
                        )
                        samples.append(time.perf_counter() - started)
                    torch.testing.assert_close(outputs, reference, rtol=2e-6, atol=2e-6)
                    timings[str(size)] = statistics.median(samples[1:])
            bundle = Path(temporary) / kind
            save_morpion_model_bundle(model, bundle, model_args=bank.args)
            loaded = load_morpion_evaluator_from_model_bundle(bundle)
            for name, weight in model.state_dict().items():
                assert torch.equal(weight, loaded.regressor.state_dict()[name])
            with torch.no_grad():
                expected = [float(model(row).reshape(-1)[0]) for row in inputs]
            assert [loaded.evaluate(s).score for s in states] == expected
            assert loaded.evaluate(terminal).score == 68.0
            result["models"][kind] = dict(
                batch_128_rows_median_s=timings,
                orientation_scores=expected,
                bundle_roundtrip=True,
                terminal_score=68.0,
            )
    converter = MorpionEntityTokenConverter()
    tokens = [converter.state_to_tensor(s) for s in states]
    assert not torch.equal(tokens[0], tokens[1])
    model = build_morpion_regressor(
        MorpionRegressorArgs(
            model_kind="entity_token_transformer_value_net",
            entity_d_model=16,
            entity_n_head=2,
            entity_n_layer=1,
            entity_dim_feedforward=32,
            entity_dropout_ratio=0.0,
        )
    ).eval()
    padded = torch.nn.utils.rnn.pad_sequence(tokens, batch_first=True)
    with torch.no_grad():
        scalar = torch.cat([model(t).reshape(-1) for t in tokens])
        batched = model(padded).reshape(-1)
    torch.testing.assert_close(scalar, batched, rtol=2e-5, atol=2e-6)
    result["transformer"] = dict(
        implementation=f"{type(model.net).__module__}.{type(model.net).__name__}",
        shapes=[list(t.shape) for t in tokens],
        scores=scalar.tolist(),
        batch_max_abs=float((scalar - batched).abs().max()),
        scope="two actual Coral entity-token predictions, not a Transformer search or native token encoder",
    )
    result["python_peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(result, indent=2))
    if args.output:
        with args.output.open("x") as output:
            json.dump(result, output, indent=2)


if __name__ == "__main__":
    main()
