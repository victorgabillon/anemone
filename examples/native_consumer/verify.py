"""Untimed ordered-buffer and every-phase graph comparison, independent of benchmarks."""

import argparse
import json
import logging
from functools import partial
from pathlib import Path
from typing import Any

import torch

from examples.native_consumer.benchmark import run_one, same
from examples.native_consumer.inference import EvaluatorBank


class RecordingBank(EvaluatorBank):
    """Record actual requests/responses only in this untimed correctness run."""

    def __init__(self, journal: list, **kwargs: Any) -> None:
        """Attach an external diagnostic journal without changing inference."""
        super().__init__(**kwargs)
        self.journal = journal

    def predict(self, rows: Any) -> Any:
        """Keep exact binary32 inputs and outputs, with the bound model identity."""
        result = super().predict(rows)
        self.journal.append(
            (self.identity, rows.shape, rows.tobytes(), result.tobytes())
        )
        return result


def main() -> None:
    """Verify two variants/modes and cold continuation without publishing timings."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extension", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    logging.disable(logging.INFO)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    receipts = []
    for variant in ("5T", "5D"):
        draws = None
        for mode in ("scalar", "batch"):
            python_journal, rust_journal = [], []
            py, expected, tape = run_one(
                "python",
                mode,
                variant,
                3,
                draws,
                diagnostic=True,
                bank_factory=partial(RecordingBank, python_journal),
            )
            draws = tape
            native, actual, _ = run_one(
                "rust",
                mode,
                variant,
                3,
                draws,
                extension=args.extension,
                restore=True,
                diagnostic=True,
                bank_factory=partial(RecordingBank, rust_journal),
            )
            same(expected, actual)
            same(py["selections"], native["selections"])
            assert python_journal == rust_journal
            receipts.append(
                dict(
                    variant=variant,
                    mode=mode,
                    stages=len(actual),
                    windows=[row[1][0] for row in python_journal],
                    ordered_features_and_predictions="bitwise equal",
                    nodes=native["nodes"],
                    edges=native["edges"],
                    shared_nodes=sum(
                        len(set(n["parents"])) > 1 for n in actual[-1]["nodes"]
                    ),
                )
            )
    with args.output.open("x") as out:
        json.dump(receipts, out, indent=2)
    print(json.dumps(receipts, indent=2))


if __name__ == "__main__":
    main()
