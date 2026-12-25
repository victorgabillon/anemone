"""External-only synthetic measurements and read-only authenticated G34 audit."""

import argparse
import gc
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
import tracemalloc
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable

from anemone.evidence import StatisticalInput, recursive_estimates
from anemone.evidence import reachable as candidate_reachable

BASE = "0bc570898f67aece6a916d7b9c038f4bb0615fe1"
G34 = Path(
    "/home/pompote/oldata/victor/audits/chipiron-anemone050-g34-20261211"
    "/AUTHENTICATED_GRAPH.json"
)
G34_SHA256 = "3af87136bebdc0bb6270f58645d00ebd03bab65c2d1f0cb9b9dfa1d636346dfa"


def sha(path: Path) -> str:
    """Hash the exact input bytes without changing the historical artifact."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition: bool, message: str) -> None:
    """Refuse a diagnostic whose scientific input contract does not hold."""
    if not condition:
        raise ValueError(message)


def g34_rows() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read the authenticated G34 bridge without reconstructing its graph."""
    # This bridge was authenticated by the unchanged historical reader. A
    # pinned hash reuses that authentication; this does not restore a runtime
    # with a different producer or reinterpret opaque state references.
    require(sha(G34) == G34_SHA256, "Historical graph identity changed")
    with G34.open() as stream:
        graph = json.load(stream)
    rows = graph["snapshot"]["nodes"]
    require(len(rows) == 93345, "Wrong G34 population")
    require(
        len(graph["canonical"]) == len(set(graph["canonical"].values())) == len(rows),
        "Duplicate canonical positions",
    )
    counts = Counter()
    for row in rows:
        contract = graph["contracts"][row["node_id"]]
        certainties = contract["certainties"]
        exacts = []
        for field in ("direct", "tree", "effective"):
            value = row[f"{field}_value_scalar"]
            certainty = certainties[field]
            require(
                (value is None) == (certainty is None),
                "Lost value/certainty association",
            )
            if certainty in ("FORCED", "TERMINAL"):
                require(value is not None, "Missing exact scalar")
                exacts.append(value)
        require(not exacts or min(exacts) == max(exacts), "Conflicting exact scalars")
        require(row["is_exact"] == bool(exacts), "Exactness/authority disagreement")
        require(
            row["is_terminal"] == (certainties["direct"] == "TERMINAL"),
            "Terminal authority disagreement",
        )
        row["facts"] = StatisticalInput(
            direct=row["direct_value_scalar"],
            exact=exacts[0] if exacts else None,
            fully_expanded=contract["all_branches_generated"],
            terminal=row["is_terminal"],
        )
        counts["repeated_child_references"] += len(row["child_ids"]) - len(
            set(row["child_ids"])
        )
        counts["exact"] += bool(exacts)
        counts["terminal"] += row["is_terminal"]
        counts["fully_expanded"] += contract["all_branches_generated"]
        counts["missing_direct"] += row["direct_value_scalar"] is None
    # Only the detached in-memory bridge is augmented; historical files are
    # opened read-only. No states are decoded and no Chipiron code is imported.
    return sorted(rows, key=lambda row: row["depth"], reverse=True), {
        "bridge": str(G34),
        "bridge_sha256": G34_SHA256,
        "descriptor_sha256": "743ca5781e4a7f81174d6a2236a52492794660f6b581c5270c1fe6c8d0fd2845",
        "counts": dict(counts),
        "state_materializations": 0,
    }


def synthetic_rows(count: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Construct the declared synthetic reduction input and metadata."""
    require(count >= 4, "At least four nodes required")
    rows = []
    for i in range(count):
        # A chain with shared descendants, variable degree and repeated actions.
        children = [str(i - 1), str(i // 2)] if i >= 2 else []
        if i >= 4 and i % 3 == 0:
            children.append(str(i // 4))
        rows.append(
            {
                "node_id": str(i),
                "child_ids": children,
                "facts": StatisticalInput(
                    direct=float(i % 151), fully_expanded=i % 5 != 0
                ),
            }
        )
    return rows, {"state_materializations": 0}


def fingerprint(records: Iterable[object]) -> str:
    """Hash the ordered JSON records used by both compared implementations."""
    result = hashlib.sha256()
    for record in records:
        result.update(json.dumps(record, allow_nan=False).encode() + b"\n")
    return result.hexdigest()


def compare_reachable(
    rows: list[dict[str, Any]], allocations: bool, output: Path
) -> dict[str, Any]:
    """Measure the exact main implementation and candidate on shared frozen input."""
    source = Path(__file__).resolve().parents[3]
    relative = "src/anemone/evidence/reachable.py"

    def git(*args: str) -> bytes:
        return subprocess.check_output(["git", "-C", str(source), *args])

    baseline_path = output / "main_reachable.py"
    with baseline_path.open("xb") as stream:
        stream.write(git("show", f"{BASE}:{relative}"))
    spec = importlib.util.spec_from_file_location(
        "main_reachable_baseline", baseline_path
    )
    require(spec is not None and spec.loader is not None, "Cannot load pinned main")
    baseline = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = baseline
    spec.loader.exec_module(baseline)
    require(
        Path(candidate_reachable.__file__).resolve() == source / relative,
        "Wrong candidate import",
    )
    for i, row in enumerate(rows):
        row["observation"] = None if i % 7 == 0 else row["facts"].direct

    def input_hash() -> str:
        return fingerprint(
            (row["node_id"], row["child_ids"], row["observation"]) for row in rows
        )

    before = input_hash()
    implementations = (("main", baseline), ("candidate", candidate_reachable))
    samples, expected = [], {}
    for order in ("MAX", "MIN"):
        # One unrecorded warmup, then six trials alternating execution order.
        # Allocation runs use one separately traced call per implementation/order.
        for trial in range(1 if allocations else 7):
            sequence = implementations if trial % 2 == 0 else implementations[::-1]
            for name, implementation in sequence:
                gc.collect()
                if allocations:
                    tracemalloc.start()
                try:
                    start = time.perf_counter()
                    values = implementation.best_reachable(
                        rows,
                        node_id=lambda row: row["node_id"],
                        child_ids=lambda row: row["child_ids"],
                        local_value=lambda row: row["observation"],
                        order=getattr(implementation.ObservationOrder, order),
                    )
                    elapsed = time.perf_counter() - start
                    memory = tracemalloc.get_traced_memory() if allocations else None
                finally:
                    if allocations:
                        tracemalloc.stop()
                result_hash = fingerprint(
                    (key, None if value is None else (value.score, value.source_id))
                    for key, value in values.items()
                )
                expected.setdefault(order, result_hash)
                require(result_hash == expected[order], "Reachable results differ")
                if allocations or trial:
                    sample = dict(
                        order=order, implementation=name, trial=trial, seconds=elapsed
                    )
                    if memory is not None:
                        sample.update(
                            retained_result_bytes=memory[0],
                            peak_reduction_bytes=memory[1],
                        )
                    samples.append(sample)
                del values
    require(input_hash() == before, "Benchmark input mutated")
    metric = "peak_reduction_bytes" if allocations else "seconds"
    ratios = {}
    for order in expected:
        medians = {
            name: median(
                s[metric]
                for s in samples
                if s["order"] == order and s["implementation"] == name
            )
            for name, _ in implementations
        }
        ratios[order] = {
            "metric": metric,
            "medians": medians,
            "candidate_over_main": medians["candidate"] / medians["main"],
        }
    return {
        "baseline_commit": BASE,
        "baseline_tree": git("rev-parse", BASE + "^{tree}").decode().strip(),
        "baseline_module_sha256": sha(baseline_path),
        "candidate_commit": git("rev-parse", "HEAD").decode().strip(),
        "candidate_tree": git("rev-parse", "HEAD^{tree}").decode().strip(),
        "candidate_module_sha256": sha(source / relative),
        "input_sha256": before,
        "matching_results_sha256": expected,
        "timing_instrumented": allocations,
        "samples": samples,
        "comparisons": ratios,
    }


def main() -> None:
    """Run only the explicitly selected owner-authorized diagnostic."""
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("synthetic", "reachable", "g34"))
    parser.add_argument("--nodes", type=int, default=10000)
    parser.add_argument("--allocations", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir()
    report = {"status": "FAIL_OR_INTERRUPTED", "kind": args.kind}
    try:
        start = time.perf_counter()
        rows, metadata = (
            g34_rows() if args.kind == "g34" else synthetic_rows(args.nodes)
        )
        report.update(metadata)
        report["preparation_s"] = time.perf_counter() - start
        report["nodes"] = len(rows)
        report["edges"] = sum(len(row["child_ids"]) for row in rows)
        if args.kind == "reachable":
            report.update(compare_reachable(rows, args.allocations, args.output))
            report["status"] = "PASS_DIAGNOSTIC"
            return
        if args.allocations:
            tracemalloc.start()
        start = time.perf_counter()
        estimates = recursive_estimates(
            rows,
            node_id=lambda row: row["node_id"],
            child_ids=lambda row: row["child_ids"],
            local_input=lambda row: row["facts"],
        )
        report["reduction_s"] = time.perf_counter() - start
        report["timing_instrumented"] = args.allocations
        if args.allocations:
            current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            report.update(retained_result_bytes=current, peak_reduction_bytes=peak)
        report["sources"] = dict(Counter(v.source.value for v in estimates.values()))
        with (args.output / "estimates.jsonl").open("x") as stream:
            for key, value in estimates.items():
                stream.write(
                    json.dumps({"node_id": key, **asdict(value)}, allow_nan=False)
                    + "\n"
                )
        report["serialized_bytes"] = (args.output / "estimates.jsonl").stat().st_size
        report["results_sha256"] = sha(args.output / "estimates.jsonl")
        if args.kind == "g34":
            require(sha(G34) == G34_SHA256, "Historical graph changed during audit")
            # Compare only known exact values to truth. Estimated nodes have no
            # independent ground truth in this snapshot; do not imply coverage.
            report["exact_input_mismatches"] = sum(
                row["facts"].exact is not None
                and (
                    estimates[row["node_id"]].pessimistic != row["facts"].exact
                    or estimates[row["node_id"]].optimistic != row["facts"].exact
                )
                for row in rows
            )
            require(report["exact_input_mismatches"] == 0, "Exact input changed")
        report["status"] = "PASS_DIAGNOSTIC"
    finally:
        with (args.output / "REPORT.json").open("x") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")


if __name__ == "__main__":
    main()
