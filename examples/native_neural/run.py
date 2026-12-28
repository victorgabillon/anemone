"""Actual Python search, controlled native replay and batched Torch-guided Rust.

No implicit build, installation or scientific execution. Requires compatible
source checkouts and an already installed CPU Torch environment.
"""

import argparse
import copy
import json
import selectors
import subprocess
import time
import uuid
from pathlib import Path

import torch

from examples.native_neural.models import Models
from tests.controlled_search.runner import run
from tests.controlled_search.trace import first_difference


def native(
    binary: Path,
    case: dict,
    bank: Models,
    journal: list,
    *,
    replay: bool,
    restore: bool,
) -> dict:
    """Keep one inference peer per search; reject wrong replies before retrying."""
    with (
        subprocess.Popen(
            [str(binary.resolve())],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        ) as process,
        selectors.DefaultSelector() as selector,
    ):
        assert process.stdin is not None and process.stdout is not None

        def send(value: dict) -> None:
            process.stdin.write(
                json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n"
            )
            process.stdin.flush()

        selector.register(process.stdout, selectors.EVENT_READ)

        def receive() -> dict:
            if not selector.select(60):
                process.kill()
                message = "native example response timeout"
                raise TimeoutError(message)
            line = process.stdout.readline(16 * 1024 * 1024 + 1)
            assert line.endswith("\n") and len(line) <= 16 * 1024 * 1024, line[:300]
            return json.loads(line)

        send(
            dict(
                profile="native-neural-frame-v1",
                session=uuid.uuid4().hex,
                case=case,
                subset=bank.subset,
                restore=restore,
            )
        )
        cursor = 0
        previous = None
        validation_s = 0.0
        refusal_s = []
        python_start = dict(bank.metrics)
        while True:
            message = receive()
            if message["kind"] == "done":
                assert cursor == len(journal)
                process.stdin.close()
                assert process.wait(timeout=10) == 0
                message["python_metrics"] = {
                    k: v - python_start[k]
                    for k, v in bank.metrics.items()
                    if k != "scalar_max_abs"
                }
                message["python_metrics"]["validation_s"] = validation_s
                message["python_metrics"]["refusal_roundtrip_s"] = refusal_s
                return message
            assert message["kind"] == "evaluate"
            expected = journal[cursor]
            validation_started = time.perf_counter()
            cursor += 1
            assert message["offset"] == expected["offset"]
            assert len(message["rows"]) == len(expected["rows"])
            for a, b in zip(message["rows"], expected["rows"], strict=True):
                for key in ("key", "points", "lines"):
                    assert first_difference(b[key], a[key]) is None, (
                        cursor,
                        key,
                        first_difference(b[key], a[key]),
                    )
                assert first_difference(b["features"], a["features"]) is None
                assert torch.equal(
                    torch.tensor(b["input"], dtype=torch.float32),
                    torch.tensor(a["input"], dtype=torch.float32),
                )
            validation_s += time.perf_counter() - validation_started
            scores = (
                expected["scores"]
                if replay
                else bank.predict(
                    [r["input"] for r in message["rows"]], message["offset"]
                )
            )
            assert scores == expected["scores"], (
                "identical batched input/model/numerical profile must match"
            )
            reply = dict(identity=message["identity"], scores=scores)
            if cursor == 1:
                # Wrong graph/session, generation, request, order and missing scores.
                bads = []
                for field in ("session", "epoch", "generation", "request", "batch"):
                    bad = copy.deepcopy(reply)
                    bad["identity"][field] = "stale"
                    bads.append(bad)
                bad = copy.deepcopy(reply)
                bad["scores"] = []
                bads.append(bad)
                bad = copy.deepcopy(reply)
                bad["identity"]["tickets"][0][1] += 1
                bads.append(bad)
                for bad in bads:
                    started = time.perf_counter()
                    send(bad)
                    assert receive()["kind"] == "rejected"
                    refusal_s.append(time.perf_counter() - started)
            if cursor == 2:
                bad = copy.deepcopy(reply)
                bad["identity"]["tickets"].reverse()
                assert len(bad["identity"]["tickets"]) > 1
                send(bad)
                assert receive()["kind"] == "rejected"
            if previous is not None:
                send(previous)
                assert receive()["kind"] == "rejected"
            send(reply)
            previous = reply


def main() -> None:
    """Compare complete traces without weakening the R8 comparator or engine defaults."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--native",
        type=Path,
        default=Path("rust/target/release/examples/neural_morpion"),
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=("linear", "mlp20", "mlp41"),
        default=["linear", "mlp20", "mlp41"],
    )
    parser.add_argument(
        "--variants", nargs="+", choices=("5T", "5D"), default=["5T", "5D"]
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--shared-refresh",
        action="store_true",
        help="use the R8 shallow/rank-one selection tape and prefer shared refresh targets",
    )
    parser.add_argument(
        "--python-restore-case",
        help="also cold-restore this named Python case, e.g. linear-5T",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(23)
    results = []
    for model in args.models:
        for variant in args.variants:
            bank = Models(model)
            case = dict(
                name=f"{model}-{variant}",
                variant=variant,
                seed=0 if args.shared_refresh else 23,
                steps=3,
                restore_after=0,
                refresh=True,
                refresh_shared=args.shared_refresh,
            )
            if args.shared_refresh:
                case["selection_tape"] = [{"kind": "unit", "value": 0.0}] * 4
            started = time.perf_counter()
            expected = run(case, record=True, evaluator_factory=bank.evaluator)
            python_s = time.perf_counter() - started
            journal = bank.journal
            python_metrics = dict(bank.metrics)
            shared_refreshes = sum(
                len(n["parents"]) > 1
                for step in expected["steps"]
                for key, _ in step["refresh"]["requests"]
                for n in step["refresh"]["graph"]["nodes"]
                if n["state"] == key
            )
            if args.shared_refresh:
                assert shared_refreshes > 0, (
                    "shared-position control did not reach a shared target"
                )
            case["draws"] = expected["draws"]
            if case["name"] == args.python_restore_case:
                cold_bank = Models(model)
                cold = run(case, restore=True, evaluator_factory=cold_bank.evaluator)
                assert first_difference(expected, cold) is None
                assert first_difference(journal, cold_bank.journal) is None
            replay = native(
                args.native, case, bank, journal, replay=True, restore=False
            )
            actual = native(
                args.native, case, bank, journal, replay=False, restore=False
            )
            resumed = native(
                args.native, case, bank, journal, replay=False, restore=True
            )
            for label, result in [
                ("replay", replay),
                ("actual", actual),
                ("restored", resumed),
            ]:
                error = first_difference(expected, result["trace"])
                assert error is None, (case["name"], label, error)
            row = dict(
                name=case["name"],
                python_s=python_s,
                python_metrics=python_metrics,
                replay=replay["metrics"],
                actual=actual["metrics"],
                restored=resumed["metrics"],
                final_nodes=len(expected["steps"][-1]["graph"]["nodes"]),
                scalar_max_abs=bank.metrics["scalar_max_abs"],
                actual_python=actual["python_metrics"],
                shared_refreshes=shared_refreshes,
            )
            results.append(row)
            print(json.dumps(row), flush=True)
    if args.output:
        with args.output.open("x") as output:
            json.dump(
                dict(
                    profile="native-neural-frame-v1",
                    torch=torch.__version__,
                    results=results,
                ),
                output,
                indent=2,
            )
    print(
        "Equivalent complete traces: Python + Torch, native controlled predictions, native + Torch, native cold continuation."
    )


if __name__ == "__main__":
    main()
