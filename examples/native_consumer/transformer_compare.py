"""Bounded real Transformer search comparison; geometry stays in existing Python converters."""

import argparse
import gc
import hashlib
import json
import logging
import os
import subprocess
import time
from functools import partial
from pathlib import Path
from typing import Any, ClassVar

import torch
from chipiron.learning.torch_runtime import torch_execution_profile

from examples.native_consumer.benchmark import run_one, same
from examples.native_consumer.transformer import TransformerBank


class RecordingBank(TransformerBank):
    """Untimed exact input/prediction evidence, separate from performance runs."""

    records: ClassVar[list] = []

    def predict(self, rows: list) -> Any:
        """Hash complete ordered positional tensors, including relation order."""
        inputs = [
            [
                (
                    str(t.dtype),
                    list(t.shape),
                    hashlib.sha256(t.numpy().tobytes()).hexdigest(),
                )
                for t in row
            ]
            for row in rows
        ]
        output = super().predict(rows)
        self.records.append(dict(inputs=inputs, outputs=output.tobytes().hex()))
        return output


def main() -> None:
    """Compare each numerical profile, keeping scalar/batch observations separate."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--extension",
        type=Path,
        default=Path("bindings/python/target/release/libanemone_native_consumer.so"),
    )
    parser.add_argument("--variant", choices=["5T", "5D"], default="5T")
    parser.add_argument(
        "--model", choices=["transformer", "relational"], default="transformer"
    )
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.steps <= 3 or not 1 <= args.repeat <= 3:
        parser.error("bounded comparison needs 1..3 steps/repeats")
    logging.disable(logging.INFO)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    observations, rows, trajectories = {}, [], {}
    with torch_execution_profile("strict_math"):
        for mode in ("scalar", "batch"):

            def factory(*, recording: bool = False, **kw: Any) -> TransformerBank:
                kw["cache_capacity"] = 0
                return (RecordingBank if recording else TransformerBank)(
                    args.model, **kw
                )

            RecordingBank.records = []
            reference, graphs, tape = run_one(
                "python",
                mode,
                args.variant,
                args.steps,
                restore=True,
                diagnostic=True,
                bank_factory=partial(factory, recording=True),
            )
            expected = RecordingBank.records
            RecordingBank.records = []
            native, observed, _ = run_one(
                "rust",
                mode,
                args.variant,
                args.steps,
                tape,
                extension=args.extension,
                restore=True,
                diagnostic=True,
                bank_factory=partial(factory, recording=True),
            )
            same(graphs, observed)
            same(reference["selections"], native["selections"])
            assert expected == RecordingBank.records
            # The restored instance's future work is also compared to uninterrupted work.
            continuous, unbroken, _ = run_one(
                "rust",
                mode,
                args.variant,
                args.steps,
                tape,
                extension=args.extension,
                restore=False,
                diagnostic=True,
                bank_factory=factory,
            )
            same(observed, unbroken)
            same(native["selections"], continuous["selections"])
            trajectories[mode] = dict(
                selections=reference["selections"], graph=graphs[-1]
            )
            observations[mode] = dict(
                exact_input_prediction_windows=len(expected),
                graph_stages=len(graphs),
                nodes=reference["nodes"],
                edges=reference["edges"],
                input_shapes=[
                    [[t[1] for t in row] for row in window["inputs"]]
                    for window in expected
                ],
                ordered_raw_scores=[window["outputs"] for window in expected],
                draws=tape,
                contract=reference["contract"],
            )
            if not args.verify_only:
                for repeat in range(args.repeat):
                    for backend in ("python", "rust"):
                        # Match R14: discard prior cyclic search owners outside
                        # the next backend's clock; natural in-run GC stays on.
                        gc.collect()
                        result, final, _ = run_one(
                            backend,
                            mode,
                            args.variant,
                            args.steps,
                            tape,
                            extension=args.extension,
                            restore=True,
                            bank_factory=factory,
                        )
                        same([graphs[-1]], final)
                        result["repeat"] = repeat
                        rows.append(result)
    scalar, batch = trajectories["scalar"], trajectories["batch"]
    equal_topology = scalar["graph"]["edges"] == batch["graph"]["edges"]
    result = dict(
        source=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        dirty=subprocess.check_output(
            ["git", "status", "--porcelain"], text=True
        ).splitlines(),
        extension_sha256=hashlib.sha256(args.extension.read_bytes()).hexdigest(),
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        model=args.model,
        variant=args.variant,
        steps=args.steps,
        observations=observations,
        rows=rows,
        scalar_batch=dict(
            same_selections=scalar["selections"] == batch["selections"],
            same_topology=equal_topology,
            max_value_abs=max(
                abs(a[slot][0] - b[slot][0])
                for a, b in zip(
                    scalar["graph"]["nodes"], batch["graph"]["nodes"], strict=True
                )
                for slot in ("direct", "tree", "effective")
                if a[slot] is not None and b[slot] is not None
            )
            if equal_topology
            else None,
        ),
        receipt_time=time.time(),
    )
    with args.output.open("x") as output:
        json.dump(result, output, indent=2)
    print(
        json.dumps(
            {k: result[k] for k in ("source", "model", "variant", "scalar_batch")}
        )
    )
    print(
        json.dumps(
            {
                mode: {
                    k: data[k]
                    for k in (
                        "exact_input_prediction_windows",
                        "graph_stages",
                        "nodes",
                        "edges",
                    )
                }
                for mode, data in observations.items()
            }
        )
    )


if __name__ == "__main__":
    main()
