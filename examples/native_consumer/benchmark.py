"""Bounded equivalent-work comparison; all graph/oracle observations are untimed."""

import argparse
import gc
import hashlib
import json
import logging
import os
import platform
import resource
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from examples.native_consumer.inference import EvaluatorBank
from examples.native_consumer.native_search import NativeSearch, Process
from examples.native_consumer.python_search import PythonSearch
from tests.controlled_search.trace import first_difference


def same(a: Any, b: Any) -> None:
    """Use exact topology and R8's binary64 score tolerance outside timings."""
    difference = first_difference(a, b)
    if difference:
        raise AssertionError(difference)


def delta(after: dict, before: dict) -> dict:
    """Subtract additive numeric counters, keeping structured observations separate."""
    return {
        k: v - before.get(k, 0) for k, v in after.items() if isinstance(v, (int, float))
    }


def run_one(
    backend: str,
    mode: str,
    variant: str,
    steps: int,
    draws: dict | None = None,
    binary: Path | None = None,
    extension: Path | None = None,
    *,
    restore: bool = False,
    diagnostic: bool = False,
    native_entities: bool = False,
    bank_factory: Callable[..., EvaluatorBank] = EvaluatorBank,
) -> tuple[dict, list, dict]:
    """Time only real search phases; construct models and compare graphs separately."""
    bank = bank_factory(mode=mode, chunk_size=16, cache_capacity=8)
    peer = None
    if backend != "python":
        if extension:
            from examples.native_consumer.native_search import Extension

            peer = Extension(extension)
        else:
            peer = Process(binary)
    try:
        started = time.perf_counter()
        search = (
            PythonSearch(dict(variant=variant), bank, draws)
            if peer is None
            else NativeSearch(
                dict(variant=variant, native_entities=native_entities),
                bank,
                peer,
                draws,
            )
        )
        init_s = time.perf_counter() - started
        growth_before, inference_before = search.metrics(), bank.metrics
        total = 0.0
        selections, graphs = [], []
        for _ in range(steps):
            started = time.perf_counter()
            selected = search.advance()
            total += time.perf_counter() - started
            selections.append(selected["selected"])
            if diagnostic:
                graphs.append(search.observe())
        growth = dict(
            wall_s=total,
            search=delta(search.metrics(), growth_before),
            inference=delta(bank.metrics, inference_before),
            shapes=bank.metrics["batch_shapes"],
            windows=list(search.metrics()["windows"]),
        )
        # Population discovery is not part of reevaluation or inference timings.
        ids = search.eligible()[:32]
        bank.replace(100.0)
        started = time.perf_counter()
        search.replace()
        replacement_s = time.perf_counter() - started
        refresh = []
        for refresh_ids in (ids, ids[-16:]):
            before, inf_before = search.metrics(), bank.metrics
            started = time.perf_counter()
            search.refresh(refresh_ids, 32)
            elapsed = time.perf_counter() - started
            refresh.append(
                dict(
                    wall_s=elapsed,
                    search=delta(search.metrics(), before),
                    inference=delta(bank.metrics, inf_before),
                )
            )
            if diagnostic:
                graphs.append(search.observe())
        before = search.observe()
        started = time.perf_counter()
        snapshot = search.snapshot()
        snapshot_s = time.perf_counter() - started
        recovery_s = 0.0
        if restore:
            # Replace model owner too; no retained predictions survive cold recovery.
            bank = bank_factory(mode=mode, chunk_size=16, cache_capacity=8)
            bank.replace(100.0)
            search.bank = bank
            if peer is None:
                search.evaluator.bank = bank
            started = time.perf_counter()
            search.restore(snapshot)
            recovery_s = time.perf_counter() - started
            same(before, search.observe())
        continuation_s = 0.0
        for _ in range(2):
            started = time.perf_counter()
            selected = search.advance()
            continuation_s += time.perf_counter() - started
            selections.append(selected["selected"])
            if diagnostic:
                graphs.append(search.observe())
        if not diagnostic:
            graphs.append(search.observe())
        result = dict(
            backend=backend,
            mode=mode,
            variant=variant,
            steps=steps,
            init_s=init_s,
            growth=growth,
            replacement_s=replacement_s,
            refresh=refresh,
            snapshot_s=snapshot_s,
            recovery_s=recovery_s,
            continuation_s=continuation_s,
            nodes=len(graphs[-1]["nodes"]),
            edges=len(graphs[-1]["edges"]),
            selections=selections,
            peak_parent_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            contract=bank.contract,
        )
        tape = (
            {name: rng.events for name, rng in search.streams.items()}
            if peer is None
            else draws
        )
        return result, graphs, tape
    finally:
        if peer:
            peer.close()


def main() -> None:
    """Write exclusive evidence; compare actual ordered requests and resulting graphs."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--binary",
        type=Path,
        default=Path("rust/target/release/examples/consumer_process"),
    )
    p.add_argument("--extension", type=Path)
    p.add_argument("--variant", choices=["5T", "5D"], default="5T")
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if not 1 <= args.steps <= 5 or not 1 <= args.repeat <= 3:
        p.error("bounded example supports 1..5 steps and 1..3 repeats")
    logging.disable(logging.INFO)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rows = []
    shared_draws = None
    scalar_reference = None
    shape_observation = {}
    for mode in ("scalar", "batch"):
        warm, reference, draws = run_one(
            "python", mode, args.variant, args.steps, shared_draws
        )
        if mode == "scalar":
            shared_draws = draws
            scalar_reference = reference
        else:
            shape_observation = dict(
                same_decisions=warm["selections"] == rows[0]["selections"],
                max_value_abs=max(
                    abs(a[key][0] - b[key][0])
                    for a, b in zip(
                        scalar_reference[-1]["nodes"],
                        reference[-1]["nodes"],
                        strict=True,
                    )
                    for key in ("direct", "tree", "effective")
                    if a[key] is not None and b[key] is not None
                ),
            )

            def topology(graph: dict) -> dict:
                return dict(
                    edges=graph["edges"],
                    nodes=[
                        {
                            k: v
                            for k, v in n.items()
                            if k not in {"direct", "tree", "effective"}
                        }
                        for n in graph["nodes"]
                    ],
                )

            same(topology(scalar_reference[-1]), topology(reference[-1]))
        for repeat in range(args.repeat):
            for backend in ("python", "rust"):
                gc.collect()
                result, graphs, _ = run_one(
                    backend,
                    mode,
                    args.variant,
                    args.steps,
                    draws,
                    args.binary,
                    args.extension,
                    restore=repeat == 0,
                )
                same(reference, graphs)
                same(warm["selections"], result["selections"])
                result["repeat"] = repeat
                result["restored"] = repeat == 0
                rows.append(result)
                print(
                    f"{backend}/{mode} repeat {repeat}: growth {result['growth']['wall_s']:.4f}s, {result['nodes']} nodes; parity passed",
                    flush=True,
                )
    payload = dict(
        schema="native-consumer-benchmark-v1",
        source=dict(
            anemone=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            dirty=subprocess.check_output(
                ["git", "status", "--porcelain"], text=True
            ).splitlines(),
            artifact_sha256=hashlib.sha256(
                (args.extension or args.binary).read_bytes()
            ).hexdigest(),
            python=platform.python_version(),
            affinity=sorted(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else None,
        ),
        shape_observation=shape_observation,
        draws=shared_draws,
        variant=args.variant,
        transport="pyo3" if args.extension else "process",
        rows=rows,
        note="Model construction, graph capture and correctness comparisons excluded. RSS is cumulative process high-water, not per-backend memory. Repeated cold caches; repeat zero restores before two subsequent steps.",
    )
    with args.output.open("x") as out:
        json.dump(payload, out, indent=2)


if __name__ == "__main__":
    main()
