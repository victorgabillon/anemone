"""One fresh-process memory probe using a previously verified decision tape."""

import argparse
import json
import logging
import resource
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch

from examples.native_consumer.inference import EvaluatorBank
from examples.native_consumer.native_search import Extension, NativeSearch, Process
from examples.native_consumer.python_search import PythonSearch
from examples.native_consumer.run import bank_for


def rss(pid: str = "self") -> dict[str, int]:
    """Linux resident and high-water KiB, before diagnostic graph exports."""
    result = {}
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith(("VmRSS:", "VmHWM:")):
            name, number, _ = line.split()
            result[name.rstrip(":")] = int(number)
    return result


def main() -> None:
    """Measure startup, model and settled growth with a separately owned process."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tape", type=Path, required=True)
    p.add_argument(
        "--backend", choices=["python", "process", "extension"], required=True
    )
    p.add_argument("--mode", choices=["scalar", "batch"], default="batch")
    p.add_argument(
        "--binary",
        type=Path,
        default=Path("rust/target/release/examples/consumer_process"),
    )
    p.add_argument(
        "--extension",
        type=Path,
        default=Path("bindings/python/target/release/libanemone_native_consumer.so"),
    )
    p.add_argument(
        "--model", choices=["mlp41", "transformer", "relational"], default="mlp41"
    )
    p.add_argument("--strict", action="store_true")
    args = p.parse_args()
    logging.disable(logging.INFO)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    source = json.loads(args.tape.read_text())
    from chipiron.learning.torch_runtime import torch_execution_profile

    scope = torch_execution_profile("strict_math") if args.strict else nullcontext()
    with scope:
        measure(args, source)


def measure(args: Any, source: dict) -> None:
    """Measure only one independently launched backend before diagnostic export."""
    before = rss()
    bank = (
        EvaluatorBank(mode=args.mode, chunk_size=16, cache_capacity=8)
        if args.model == "mlp41"
        else bank_for(args.model, args.mode)
    )
    model = rss()
    peer = (
        None
        if args.backend == "python"
        else Process(args.binary)
        if args.backend == "process"
        else Extension(args.extension)
    )
    try:
        config = dict(variant=source["variant"])
        draws = (
            source["observations"][args.mode]["draws"]
            if "observations" in source
            else source["draws"]
        )
        search = (
            PythonSearch(config, bank, draws)
            if peer is None
            else NativeSearch(config, bank, peer, draws)
        )
        for _ in range(source.get("steps") or source["rows"][0]["steps"]):
            selected = search.advance()
        memory = rss()
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        child = rss(str(peer.process.pid)) if isinstance(peer, Process) else None
        print(
            json.dumps(
                dict(
                    backend=args.backend,
                    model_kind=args.model,
                    variant=source["variant"],
                    mode=args.mode,
                    startup=before,
                    model=model,
                    growth=memory,
                    peak_kib=peak,
                    native_child=child,
                    nodes=selected["nodes"],
                    edges=selected["edges"],
                )
            )
        )
    finally:
        if peer:
            peer.close()


if __name__ == "__main__":
    main()
