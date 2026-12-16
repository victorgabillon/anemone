"""External-only synthetic measurements and read-only authenticated G34 audit."""

import argparse
import hashlib
import json
import time
import tracemalloc
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from anemone.evidence import StatisticalInput, recursive_estimates

G34 = Path(
    "/home/pompote/oldata/victor/audits/chipiron-anemone050-g34-20261211"
    "/AUTHENTICATED_GRAPH.json"
)
G34_SHA256 = "3af87136bebdc0bb6270f58645d00ebd03bab65c2d1f0cb9b9dfa1d636346dfa"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def g34_rows():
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


def synthetic_rows(count):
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("synthetic", "g34"))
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
