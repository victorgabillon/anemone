"""Python-controlled policy fixtures for native R4.

Run as a script with an explicit destination to regenerate the JSON. The adapters
invoke production policies; recorded unit/below draws deliberately do not promise
that another language's seeded generator reproduces Python's Random stream.
"""

import json
import sys
from dataclasses import asdict
from pathlib import Path
from random import Random
from typing import Any

from anemone.node_evaluation.common.canonical_value import (
    get_effective_value_candidate,
)
from anemone.node_selector.linoo import Linoo
from anemone.objectives import SingleAgentMaxObjective
from anemone.rollouts.action_selector import (
    RandomLegalPreferOpenableActionSelector,
    RolloutDecisionContext,
)
from anemone.rollouts.allocation import (
    RolloutAllocationContext,
    allocate_rollout_actions,
    uniform_rollout_allocation,
)
from anemone.tree_manager.tree_expander import TreeExpansions
from tests.test_linoo_selector import _FakeOpeningInstructor, _node, _tree, _value


class RecordingRandom(Random):
    """Record real Python decisions without changing sample/choice dispatch."""

    def __init__(self, seed: int, units: list[float] | None = None) -> None:
        """Initialize an independent seeded stream and empty decision history."""
        super().__init__(seed)
        self.events: list[dict[str, Any]] = []
        self.units = None if units is None else iter(units)

    def random(self) -> float:
        """Record one unit-interval draw made by the production policy."""
        value = super().random() if self.units is None else next(self.units)
        self.events.append({"kind": "unit", "value": value})
        return value

    def _randbelow(self, n: int) -> int:
        # Defining this explicitly is essential: Random.__init_subclass__ changes
        # choice/sample to float sampling if only random() is overridden.
        value = super()._randbelow(n)
        self.events.append({"kind": "below", "bound": n, "value": value})
        return value


def _linoo(case: dict[str, Any]) -> dict[str, Any]:
    objective = SingleAgentMaxObjective()
    nodes = []
    for row in case["nodes"]:
        direct = None if row.get("direct") is None else _value(row["direct"])
        tree_value = None if row.get("tree") is None else _value(row["tree"])
        candidate = get_effective_value_candidate(
            tree_value=tree_value,
            direct_value=direct,
            all_branches_generated=row.get("opened", False),
            semantic_compare=objective.semantic_compare_without_state,
        )
        nodes.append(
            _node(
                row["id"],
                row["depth"],
                score=row.get("direct"),
                effective_score=(
                    None if candidate.value is None else candidate.value.score
                ),
                effective_source=candidate.source,
                opened=row.get("opened", False),
                exact=row.get("exact", False),
                terminal=row.get("terminal", False),
            )
        )
    tree = _tree(*nodes, objective=objective)
    rng = RecordingRandom(case["seed"], case.get("unit_draws"))
    selector = Linoo(
        _FakeOpeningInstructor(), rng, depth_selection_policy=case["policy"]
    )
    selector._ensure_runtime_state(
        tree=tree, objective=objective, latest_tree_expansions=TreeExpansions()
    )
    nodes_by_id = {node.id: node for node in nodes}
    populations = []
    for depth in selector._active_frontier_depths():
        frontier = selector._frontier_nodes_at_depth(
            tree=tree, nodes_by_id=nodes_by_id, depth=depth
        )
        diagnostics = selector._candidate_heap.make_update_diagnostics()
        selector._register_frontier_candidates(
            depth=depth, nodes=frontier, objective=objective, diagnostics=diagnostics
        )
        ranked, _ = selector._rank_valid_candidates_at_depth(
            tree=tree, nodes_by_id=nodes_by_id, depth=depth
        )
        candidates = []
        for priority_key, node_id, _ in ranked:
            node = nodes_by_id[node_id]
            candidate = selector._require_candidate_value(node)
            candidates.append(
                {
                    "node": node_id,
                    "direct": selector._direct_value_score_or_none(node),
                    "candidate": candidate.value.score,
                    "source": candidate.source.value,
                    "priority": -priority_key,
                }
            )
        populations.append({"depth": depth, "candidates": candidates})
    results = []
    for _ in range(case.get("steps", 1)):
        selector.choose_node_and_branch_to_open(tree, TreeExpansions())
        report = selector.latest_selection_report
        assert report is not None
        results.append(
            {
                "node": report.selected_node_id,
                "depth": report.selected_depth,
                "step": report.depth_selection_step,
                "effective_policy": report.depth_selection_subpolicy,
                "direct": report.selected_node_direct_value,
                "candidate": report.selected_node_candidate_value,
                "source": report.selected_node_candidate_source,
                "priority": report.selected_node_priority,
                "rank": report.selected_node_rank,
                "ranked_count": report.ranked_candidate_count,
                "depth_index": report.selected_depth_selection_index,
                "rows": [asdict(row) for row in report.depth_rows],
                "draws_consumed": len(rng.events),
            }
        )
    return {"draws": rng.events, "populations": populations, "selections": results}


def _allocation(case: dict[str, Any]) -> dict[str, Any]:
    rng = RecordingRandom(case["seed"])
    context = RolloutAllocationContext(
        parent_node=None,
        candidate_actions=tuple(case["candidates"]),
        count=case["count"],
    )
    selected = allocate_rollout_actions(uniform_rollout_allocation, context, rng)
    return {"draws": rng.events, "selected": list(selected)}


def _continuation(case: dict[str, Any]) -> dict[str, Any]:
    rng = RecordingRandom(case["seed"])
    selector = RandomLegalPreferOpenableActionSelector(rng)
    actions = []
    for step, row in enumerate(case["contexts"]):
        context = RolloutDecisionContext(
            current_node=None,
            legal_actions=tuple(row["legal"]),
            opened_actions=tuple(row["opened"]),
            openable_actions=tuple(row["openable"]),
            rollout_step_index=step,
        )
        actions.append(selector.choose_action(context))
    return {"draws": rng.events, "selected": actions}


def _inputs() -> dict[str, list[dict[str, Any]]]:
    ranked = [
        {"id": 0, "depth": 0, "direct": 100, "opened": True},
        {"id": 10, "depth": 1, "direct": 1, "tree": 9},
        {"id": 11, "depth": 1, "direct": 8, "tree": 2},
        {"id": 7, "depth": 1, "direct": 9, "tree": 9},
    ]
    classified = [
        {"id": 0, "depth": 0, "direct": 0, "opened": True},
        {"id": 10, "depth": 1, "direct": 0, "opened": True},
        {"id": 11, "depth": 1, "direct": 0, "opened": True, "exact": True},
        {"id": 12, "depth": 1, "direct": 1},
        {"id": 20, "depth": 2, "direct": 2},
        {"id": 21, "depth": 2, "direct": 99, "exact": True},
        {"id": 22, "depth": 2, "direct": None},
        {
            "id": 23,
            "depth": 2,
            "direct": 99,
            "opened": True,
            "exact": True,
            "terminal": True,
        },
        {"id": 30, "depth": 3, "direct": 99, "exact": True},
    ]
    return {
        "linoo": [
            {
                "name": name,
                "policy": "inverse_depth",
                "seed": seed,
                "nodes": ranked,
            }
            for name, seed in [
                ("effective_tree_tie_id", 1),
                ("effective_direct_rank_three", 0),
                ("effective_tree_rank_two", 5),
            ]
        ]
        + [
            {
                "name": policy,
                "policy": policy,
                "seed": 4,
                "nodes": classified,
                "steps": 4,
            }
            for policy in [
                "inverse_depth",
                "opened_count_depth_index",
                "alternating_by_step",
            ]
        ]
        + [
            {
                "name": "compensated_zipf_boundary",
                "policy": "inverse_depth",
                "seed": 0,
                "unit_draws": [0.48],
                "nodes": [{"id": i, "depth": 0, "direct": 1} for i in range(4)],
            },
            {
                "name": "single_depth_single_candidate_still_draws",
                "policy": "inverse_depth",
                "seed": 7,
                "nodes": [{"id": 0, "depth": 0, "direct": 1}],
            },
            {
                "name": "equal_indices_choose_smaller_depth",
                "policy": "opened_count_depth_index",
                "seed": 7,
                "nodes": [
                    {"id": 0, "depth": 0, "direct": 1},
                    {"id": 10, "depth": 1, "direct": 9},
                ],
            },
        ],
        "allocation": [
            {
                "name": name,
                "seed": seed,
                "candidates": [f"a{i}" for i in range(size)],
                "count": count,
            }
            for name, size, count, seed in [
                ("empty", 0, 1, 17),
                ("zero_count", 5, 0, 17),
                ("singleton", 1, 1, 17),
                ("uniform_allocate_one", 5, 1, 17),
                ("pool_partial_and_shuffle", 5, 3, 17),
                ("pool_saturated_and_shuffle", 5, 8, 17),
                ("set_rejection_and_shuffle", 22, 2, 60),
                ("larger_pool_count_threshold", 30, 8, 17),
            ]
        ],
        "continuation": [
            {
                "name": "prefer_openable_then_opened_and_singletons",
                "seed": 23,
                "contexts": [
                    {
                        "legal": ["z", "a", "y", "b"],
                        "opened": ["a", "b"],
                        "openable": ["z", "y"],
                    },
                    {"legal": ["b", "a"], "opened": ["b", "a"], "openable": []},
                    {"legal": ["z"], "opened": [], "openable": ["z"]},
                    {"legal": ["b"], "opened": ["b"], "openable": []},
                    {"legal": [], "opened": [], "openable": []},
                ],
            }
        ],
    }


def _run(kind: str, case: dict[str, Any]) -> dict[str, Any]:
    return {"linoo": _linoo, "allocation": _allocation, "continuation": _continuation}[
        kind
    ](case)


def _fixture() -> dict[str, Any]:
    return {
        "schema": "python-r4-policies-v1",
        "source_revision": "3692be5",
        "rng_contract": "ordered Python random() and _randbelow(n) decisions",
        "cases": {
            kind: [{**case, "expected": _run(kind, case)} for case in cases]
            for kind, cases in _inputs().items()
        },
    }


def test_python_r4_policy_fixtures() -> None:
    """Actual production policies reproduce the checked-in controlled-draw cases."""
    fixture = json.loads(
        (
            Path(__file__).resolve().parents[1]
            / "specs/fixtures/python-r4-policies.json"
        ).read_text()
    )
    for kind, cases in fixture["cases"].items():
        for case in cases:
            assert _run(kind, case) == case["expected"], (kind, case["name"])


if __name__ == "__main__":
    destination = Path(sys.argv[1])
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(_fixture(), indent=2) + "\n")
