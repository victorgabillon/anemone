"""Compare Python, native geometry and native entity buffers on controlled work."""

import argparse
import gc
import hashlib
import importlib
import json
import logging
import os
import platform
import subprocess
import time
from functools import partial
from pathlib import Path
from typing import Any

import torch
from chipiron.learning.torch_runtime import torch_execution_profile

from examples.native_consumer.benchmark import run_one, same
from examples.native_consumer.transformer import TransformerBank
from examples.native_consumer.transformer_compare import RecordingBank


def sources() -> dict[str, Any]:
    """Record actual imported repository identities, including local modifications."""
    result = {}
    for name in ("anemone", "atomheart", "valanga", "chipiron", "coral"):
        imported = Path(importlib.import_module(name).__file__).resolve()
        root = subprocess.check_output(
            ["git", "-C", str(imported.parent), "rev-parse", "--show-toplevel"],
            text=True,
        ).strip()
        result[name] = dict(
            imported=str(imported),
            root=root,
            revision=subprocess.check_output(
                ["git", "-C", root, "rev-parse", "HEAD"], text=True
            ).strip(),
            dirty=subprocess.check_output(
                ["git", "-C", root, "status", "--porcelain"], text=True
            ).splitlines(),
            tracked_diff_sha256=hashlib.sha256(
                subprocess.check_output(["git", "-C", root, "diff", "HEAD"])
            ).hexdigest(),
        )
    return result


def main() -> None:
    """Verify complete trajectories separately, then time unchanged inference recipes."""
    invocation_started_at = time.time()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=["transformer", "relational"], default="transformer"
    )
    parser.add_argument("--variant", choices=["5T", "5D"], default="5T")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument(
        "--extension",
        type=Path,
        default=Path("bindings/python/target/release/libanemone_native_consumer.so"),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.steps <= 3 or not 1 <= args.repeats <= 3:
        parser.error("bounded comparison supports 1..3 steps and repeats")
    if args.output.exists():
        parser.error("output already exists; preserve the previous receipt")
    logging.disable(logging.INFO)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    source_start = sources()
    artifact = dict(
        path=str(args.extension.resolve()),
        sha256=hashlib.sha256(args.extension.read_bytes()).hexdigest(),
        bytes=args.extension.stat().st_size,
    )
    configurations = (
        ("python", "python", False),
        ("native_geometry", "rust", False),
        ("native_buffers", "rust", True),
    )
    observations, rows = {}, []
    with torch_execution_profile("strict_math"):
        for mode in ("scalar", "batch"):

            def factory(*, recording: bool = False, **kw: Any) -> TransformerBank:
                kw["cache_capacity"] = 0
                return (RecordingBank if recording else TransformerBank)(
                    args.model, **kw
                )

            # One actual Python trajectory supplies this profile's random tapes.
            # Hashing and all intermediate graph observations occur only here.
            gc.collect()
            RecordingBank.records = []
            reference, expected_graphs, tape = run_one(
                "python",
                mode,
                args.variant,
                args.steps,
                restore=True,
                diagnostic=True,
                bank_factory=partial(factory, recording=True),
            )
            expected_windows = RecordingBank.records
            for label, backend, native_entities in configurations[1:]:
                gc.collect()
                RecordingBank.records = []
                result, graphs, _ = run_one(
                    backend,
                    mode,
                    args.variant,
                    args.steps,
                    tape,
                    extension=args.extension,
                    restore=True,
                    diagnostic=True,
                    native_entities=native_entities,
                    bank_factory=partial(factory, recording=True),
                )
                same(expected_graphs, graphs)
                same(reference["selections"], result["selections"])
                if result["contract"] != reference["contract"]:
                    message = f"{label}: inference contract changed"
                    raise AssertionError(message)
                if RecordingBank.records != expected_windows:
                    message = f"{label}: ordered inputs or predictions differ"
                    raise AssertionError(message)
            observations[mode] = dict(
                graph_stages=len(expected_graphs),
                exact_input_prediction_windows=expected_windows,
                selections=reference["selections"],
                contract=reference["contract"],
                draws=tape,
                final_graph=expected_graphs[-1],
                nodes=reference["nodes"],
                edges=reference["edges"],
            )
            RecordingBank.records = []
            for repeat in range(args.repeats):
                for label, backend, native_entities in configurations:
                    # Preserve natural in-run GC; remove prior cyclic owners first.
                    gc.collect()
                    run_started_at = time.time()
                    started = time.perf_counter()
                    result, final_graphs, _ = run_one(
                        backend,
                        mode,
                        args.variant,
                        args.steps,
                        tape,
                        extension=args.extension,
                        restore=True,
                        native_entities=native_entities,
                        bank_factory=factory,
                    )
                    # run_one's finally closes the native peer before returning.
                    # Its phase clocks exclude graph exports and peer finalization.
                    returned = time.perf_counter()
                    collected = gc.collect()
                    finalized = time.perf_counter()
                    result.update(
                        implementation=label,
                        repeat=repeat,
                        run_started_at=run_started_at,
                        run_completed_at=time.time(),
                        run_including_peer_close_s=returned - started,
                        final_gc_s=finalized - returned,
                        finalized_total_s=finalized - started,
                        final_gc_collected=collected,
                    )
                    same([expected_graphs[-1]], final_graphs)
                    same(reference["selections"], result["selections"])
                    if reference["contract"] != result["contract"]:
                        message = "timed inference contract changed"
                        raise AssertionError(message)
                    rows.append(result)
    source_end = sources()
    final_sha = hashlib.sha256(args.extension.read_bytes()).hexdigest()
    if final_sha != artifact["sha256"]:
        message = "extension artifact changed during comparison"
        raise AssertionError(message)
    payload = dict(
        schema="native-entity-buffer-comparison-v1",
        model=args.model,
        variant=args.variant,
        steps=args.steps,
        repeats=args.repeats,
        source_start=source_start,
        source_end=source_end,
        source_changed=source_start != source_end,
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        artifact=artifact,
        python=platform.python_version(),
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        torch_threads=[torch.get_num_threads(), torch.get_num_interop_threads()],
        observations=observations,
        rows=rows,
        invocation_started_at=invocation_started_at,
        receipt_time=time.time(),
        notes=[
            "Shared actual Python random tapes within each scalar/batch profile; no independent-trajectory speed claim.",
            "Growth phase clocks exclude graph exports, hashes, comparisons and finalization; nested counters must not be summed.",
            "Finalized totals include model setup, final graph export, snapshots, restoration, subsequent expansions, native peer close and final cyclic GC. Correctness comparisons follow that clock.",
            "The peer-close contribution is included in run_including_peer_close_s, not isolated from the rest of that run.",
            "Scalar and batch contracts are distinct; comparisons do not assume equal trajectories between them.",
            "Peak RSS is cumulative within this process, not an independent per-backend memory measurement.",
        ],
    )
    with args.output.open("x") as output:
        json.dump(payload, output, indent=2)
    print(
        json.dumps(
            dict(
                model=args.model,
                variant=args.variant,
                source_changed=payload["source_changed"],
                rows=[
                    dict(
                        implementation=row["implementation"],
                        mode=row["mode"],
                        repeat=row["repeat"],
                        growth_s=row["growth"]["wall_s"],
                        finalized_total_s=row["finalized_total_s"],
                    )
                    for row in rows
                ],
            )
        )
    )


if __name__ == "__main__":
    main()
