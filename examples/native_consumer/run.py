"""Run actual Torch-guided native Morpion, replacement, refresh and cold continuation."""

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from examples.native_consumer.inference import EvaluatorBank
from examples.native_consumer.native_search import Extension, NativeSearch, Process
from tests.controlled_search.trace import first_difference


def bank_for(kind: str, mode: str) -> Any:
    """Choose an existing real model owner; no neural code belongs in Rust."""
    if kind in {"transformer", "relational"}:
        from examples.native_consumer.transformer import TransformerBank

        return TransformerBank(kind, mode=mode)
    return EvaluatorBank(kind, mode=mode)


def run(args: Any, *, restore: bool) -> dict:
    """Use a fresh graph/model owner, with no historical experiment or training."""
    peer = Extension(args.extension) if args.extension else Process(args.binary)
    try:
        bank = bank_for(args.model, args.mode)
        search = NativeSearch(dict(variant=args.variant), bank, peer)
        for _ in range(args.steps):
            search.advance()
        ids = search.eligible()[:32]
        bank.replace(100.0)
        search.replace()
        search.refresh(ids, 32)
        snapshot = search.snapshot()
        if restore:
            cold = bank_for(args.model, args.mode)
            cold.replace(100.0)
            search.bank = cold
            search.restore(snapshot)
        selections = [search.advance()["selected"] for _ in range(2)]
        return dict(
            graph=search.observe(),
            selections=selections,
            recommendation=peer.call("recommendation"),
            snapshot_bytes=len(snapshot),
        )
    finally:
        peer.close()


def main() -> None:
    """Run two small independent searches and verify their restored continuation."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--binary",
        type=Path,
        default=Path("rust/target/release/examples/consumer_process"),
    )
    p.add_argument("--extension", type=Path)
    p.add_argument("--variant", choices=["5T", "5D"], default="5T")
    p.add_argument(
        "--model",
        choices=["linear", "mlp20", "mlp41", "transformer", "relational"],
        default="mlp41",
    )
    p.add_argument("--mode", choices=["scalar", "batch"], default="batch")
    p.add_argument("--steps", type=int, default=3)
    args = p.parse_args()
    if not 1 <= args.steps <= 5:
        p.error("steps must be in [1,5] for this bounded example")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    uninterrupted, restored = run(args, restore=False), run(args, restore=True)
    difference = first_difference(uninterrupted, restored)
    if difference:
        raise AssertionError(difference)
    print(
        json.dumps(
            dict(
                model=args.model,
                variant=args.variant,
                nodes=len(restored["graph"]["nodes"]),
                edges=len(restored["graph"]["edges"]),
                snapshot_bytes=restored["snapshot_bytes"],
                recommendation=restored["recommendation"],
                continuation="two subsequent expansions match uninterrupted search",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
