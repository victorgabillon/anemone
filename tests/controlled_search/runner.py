"""Bounded source-only conformance through the existing Python search engine."""

import json
from typing import Any

from atomheart.games.morpion import initial_state
from atomheart.games.morpion.dynamics import transform_action_rooted
from atomheart.games.morpion.state import Variant
from valanga.evaluations import Certainty

from anemone import NodeValueUpdate, SearchArgs, create_search_with_tree_eval_factory
from anemone.checkpoints import (
    build_search_checkpoint_payload,
    load_search_from_checkpoint_payload,
)
from anemone.node_evaluation.tree.single_agent.factory import NodeMaxEvaluationFactory
from anemone.node_selector.composed.args import ComposedNodeSelectorArgs
from anemone.node_selector.linoo import LinooArgs
from anemone.node_selector.node_selector_types import NodeSelectorType
from anemone.node_selector.opening_instructions import OpeningType
from anemone.node_selector.priority_check.noop_args import NoPriorityCheckArgs
from anemone.progress_monitor.progress_monitor import (
    StoppingCriterionTypes,
    TreeBranchLimitArgs,
)
from anemone.recommender_rule.recommender_rule import SoftmaxRule
from anemone.rollouts import (
    RandomLegalPreferOpenableActionSelector,
    RolloutAllocationConfig,
)
from anemone.tree_manager import (
    OpeningExpansionBudget,
    OpeningExpansionConfig,
    OpeningExpansionKind,
    RolloutActionSelectorKind,
    RolloutExpansionConfig,
)
from tests.controlled_search.morpion import (
    Codec,
    Dynamics,
    Evaluator,
    State,
    canonical,
    geometry,
    mapped_action,
    reference_actions,
)
from tests.controlled_search.trace import DecisionTape
from tests.test_native_r4_policies import RecordingRandom


def arguments() -> SearchArgs:
    """Build the B2/B3 policy without Bootstrap, inference or training."""
    return SearchArgs(
        node_selector=ComposedNodeSelectorArgs(
            type=NodeSelectorType.COMPOSED,
            priority=NoPriorityCheckArgs(type=NodeSelectorType.PRIORITY_NOOP),
            base=LinooArgs(
                type=NodeSelectorType.LINOO,
                depth_selection_policy="alternating_by_step",
            ),
        ),
        opening_type=OpeningType.ALL_CHILDREN,
        stopping_criterion=TreeBranchLimitArgs(
            type=StoppingCriterionTypes.TREE_BRANCH_LIMIT, tree_branch_limit=10000
        ),
        recommender_rule=SoftmaxRule(type="softmax", temperature=1.0),
        opening_expansion=OpeningExpansionConfig(
            kind=OpeningExpansionKind.ROLLOUT,
            rollout=RolloutExpansionConfig(
                max_extra_steps=None,
                stop_on_existing_node=False,
                action_selector_kind=RolloutActionSelectorKind.RANDOM_LEGAL_PREFER_OPENABLE,
                allocation=RolloutAllocationConfig(count=1, random_seed=0),
            ),
        ),
    )


def nodes(runtime: Any) -> list[Any]:
    """Creation order is a behavioral tie rule, not mathematical state identity."""
    return sorted(
        (
            n
            for d in runtime.tree.descendants.range()
            for n in runtime.tree.descendants[d].values()
        ),
        key=lambda n: n.id,
    )


def key(node: Any) -> list[Any]:
    """Exact reachable geometry plus depth; no digest or implementation node ID."""
    lines, points = canonical(node.state.board)[0]
    return [node.tree_depth, [list(x) for x in lines], [list(x) for x in points]]


def action(node: Any, branch: Any) -> list[int]:
    """Normalize an action in its canonical-parent frame."""
    return list(mapped_action(branch, canonical(node.state.board)[1]))


def value(v: Any) -> Any:
    """Observe a value without merging its certainty with another slot."""
    return (
        None
        if v is None
        else {"score": v.score, "certainty": str(v.certainty).lower().split(".")[-1]}
    )


def populations(runtime: Any) -> list[Any]:
    """Independent observation at settled boundaries, only on tiny test graphs."""
    by_depth: dict[int, list[Any]] = {}
    for node in nodes(runtime):
        evaluation = node.tree_evaluation
        if (
            node.state.is_terminal
            or node.all_branches_generated
            or evaluation.has_exact_value()
        ):
            continue
        candidate = evaluation.get_effective_value_candidate()
        if candidate.value is not None:
            by_depth.setdefault(node.tree_depth, []).append((node, candidate))
    return [
        {
            "depth": depth,
            "candidates": [
                {
                    "state": key(n),
                    "priority": c.value.score,
                    "source": c.source.value.replace("_self", ""),
                }
                for n, c in sorted(
                    rows, key=lambda row: (-row[1].value.score, row[0].id)
                )
            ],
        }
        for depth, rows in sorted(by_depth.items())
    ]


def unique_pv(node: Any) -> Any:
    """Validate every cached PV edge; compare paths only when optimality is unique."""
    current = node
    unique = True
    result = []
    for branch in node.tree_evaluation.best_branch_sequence:
        children = [(b, c) for b, c in current.iter_child_links() if c is not None]
        scores = [(b, c.tree_evaluation.get_value()) for b, c in children]
        best = max((v.score, v.certainty != Certainty.ESTIMATE) for _, v in scores)
        optimal = [
            b for b, v in scores if (v.score, v.certainty != Certainty.ESTIMATE) == best
        ]
        assert branch in optimal, "PV contains a stale or nonoptimal edge"
        unique = unique and len(optimal) == 1
        result.append(action(current, branch))
        current = current.child_for_branch(branch)
    assert current.tree_evaluation.best_branch() is None, "PV is truncated"
    return result if unique else None


def witness(parent: Any, initial: Any, edges: Any, by_id: dict) -> list[Any]:
    """Replay the actual path plus a legal root prefix, transporting each frame."""
    prefix = []
    current = parent
    while current.parent_count():
        previous, branches = next(current.iter_parent_items())
        branch = min(branches, key=lambda b: action(previous, b))
        prefix.append((previous, branch))
        current = previous
    path = (
        list(reversed(prefix))
        + [(parent, initial)]
        + [(by_id[int(e.parent_node_id)], e.action) for e in edges]
    )
    physical = current.state.board
    output = []
    for stored, branch in path:
        symmetry = next(
            i for i in range(8) if geometry(physical, i) == geometry(stored.state.board)
        )
        concrete = transform_action_rooted(branch, (0, 3, 2, 1, 4, 5, 6, 7)[symmetry])
        assert concrete in reference_actions(physical), "illegal record witness"
        physical = Dynamics(True).inner.next_state(physical, concrete)
        output.append(action(stored, branch))
    end = (
        by_id[int(edges[-1].child_node_id)]
        if edges
        else parent.child_for_branch(initial)
    )
    assert canonical(physical)[0] == canonical(end.state.board)[0]
    assert not reference_actions(physical)
    return output


def capture(runtime: Any) -> dict[str, Any]:
    """Compare topology, order, value provenance and optimal sets, not just totals."""
    rows = []
    for node in nodes(runtime):
        evaluation = node.tree_evaluation
        children = [
            (branch, child)
            for branch, child in node.iter_child_links()
            if child is not None
        ]
        scores = [
            (branch, child.tree_evaluation.get_value()) for branch, child in children
        ]
        best = max(
            ((v.score, (v.certainty != Certainty.ESTIMATE)) for _, v in scores),
            default=None,
        )
        optimal = sorted(
            action(node, b)
            for b, v in scores
            if (v.score, (v.certainty != Certainty.ESTIMATE)) == best
        )
        chosen = evaluation.best_branch()
        if chosen is not None:
            assert action(node, chosen) in optimal, (
                "recommendation is not an optimal child"
            )
        incoming = [key(parent) for parent, _ in node.iter_parent_items()]
        rows.append(
            {
                "state": key(node),
                "terminal": node.state.is_terminal,
                "complete": node.all_branches_generated or node.state.is_terminal,
                "direct": value(evaluation.direct_value),
                "tree": value(evaluation.tree_value),
                "effective": value(evaluation.get_value()),
                "source": evaluation.get_effective_value_candidate().source.value.replace(
                    "_self", ""
                ),
                "legal": [
                    action(node, b)
                    for b in Dynamics(True).legal_actions(node.state).get_all()
                ],
                "children": [
                    {"action": action(node, b), "state": key(c)} for b, c in children
                ],
                "parents": incoming,
                "optimal": optimal,
                "unique_pv": unique_pv(node),
            }
        )
        for branch, child in children:
            successor = Dynamics(True).inner.next_state(node.state.board, branch)
            assert canonical(successor)[0] == canonical(child.state.board)[0], (
                "illegal graph edge"
            )
    return {"nodes": rows, "edges": runtime.tree.branch_count}


class ObservedContinuation:
    """Observe actual policy inputs, delegating every choice to the R4 selector."""

    def __init__(self, rng: Any) -> None:
        """Retain one test-local callback log and the original policy."""
        self.random_generator = rng
        self.inner = RandomLegalPreferOpenableActionSelector(rng)
        self.calls: list[Any] = []

    def choose_action(self, context: Any) -> Any:
        """Record populations before delegating, without an extra random draw."""
        selected = self.inner.choose_action(context)
        self.calls.append(
            (
                context.current_node,
                context.legal_actions,
                context.openable_actions,
                selected,
            )
        )
        return selected


def _wire_streams(runtime: Any, streams: dict[str, Any]) -> None:
    runtime.node_selector.base.random_generator = streams["selection"]
    executor = runtime.tree_manager.opening_expansion_executor
    executor.allocation_random_generator = streams["allocation"]
    executor.rollout_action_selector = ObservedContinuation(streams["continuation"])


def _cursor(stream: Any) -> int:
    return stream.cursor if isinstance(stream, DecisionTape) else len(stream.events)


def run(
    case: dict[str, Any],
    *,
    record: bool = False,
    restore: bool = False,
    evaluator_factory: Any = Evaluator,
) -> dict[str, Any]:
    """Run controlled decisions through real construction, expansion and backup."""
    streams = {
        name: RecordingRandom(case["seed"] + i)
        if record
        else DecisionTape(case["draws"][name])
        for i, name in enumerate(("selection", "allocation", "continuation"))
    }
    if record and "selection_tape" in case:
        streams["selection"] = DecisionTape(case["selection_tape"])
    evaluator = evaluator_factory(0.0)
    runtime = create_search_with_tree_eval_factory(
        state_type=State,
        dynamics=Dynamics(True),
        starting_state=State(initial_state(Variant(case["variant"]))),
        args=arguments(),
        random_generator=streams["selection"],
        master_state_evaluator=evaluator,
        state_representation_factory=None,
        node_tree_evaluation_factory=NodeMaxEvaluationFactory(),
        rollout_action_selector=RandomLegalPreferOpenableActionSelector(
            streams["continuation"]
        ),
    )
    _wire_streams(runtime, streams)
    trace = []
    for step in range(case["steps"]):
        before_nodes = nodes(runtime)
        before_ids = {n.id for n in before_nodes}
        before_edges = {
            (n.id, b)
            for n in before_nodes
            for b, c in n.iter_child_links()
            if c is not None
        }
        population = populations(runtime)
        observer = (
            runtime.tree_manager.opening_expansion_executor.rollout_action_selector
        )
        observer.calls.clear()
        evaluator.requests.clear()
        try:
            runtime.step(
                expansion_budget=OpeningExpansionBudget(
                    require_complete_initial_batch=True, retain_continuation_edges=True
                )
            )
        except AssertionError as error:
            message = (
                f"case {case['name']}, step {step + 1}, controlled decisions: {error}"
            )
            raise AssertionError(message) from error
        all_nodes = nodes(runtime)
        by_id = {n.id: n for n in all_nodes}
        selected = runtime.node_selector.latest_selection_report
        parent = by_id[selected.selected_node_id]
        initial = []
        seen = set(before_ids)
        for b, c in parent.iter_child_links():
            if c is not None and (parent.id, b) not in before_edges:
                initial.append(
                    {
                        "action": action(parent, b),
                        "state": key(c),
                        "created": c.id not in seen,
                    }
                )
                seen.add(c.id)
        rollout = runtime.tree_manager.latest_rollout_report
        paths = []
        choices = []
        choice_index = 0
        for path in rollout.path_reports:
            for edge in path.continuation_edges:
                current, legal, openable, chosen = observer.calls[choice_index]
                choice_index += 1
                assert current.id == int(edge.parent_node_id) and chosen == edge.action
                choices.append(
                    {
                        "state": key(current),
                        "legal": [action(current, b) for b in legal],
                        "openable": [action(current, b) for b in openable],
                        "action": action(current, edge.action),
                        "child": key(by_id[int(edge.child_node_id)]),
                        "materialized": edge.materialized,
                    }
                )
            end = by_id[int(path.end_node_id)]
            assert path.stop_reason == "terminal" and end.state.is_terminal
            assert not reference_actions(end.state.board)
            paths.append(
                {
                    "initial": action(parent, path.initial_action),
                    "endpoint": key(end),
                    "stop": path.stop_reason,
                    "extra": path.extra_edge_count + path.traversal_count,
                    "traversals": path.traversal_count,
                    "terminal": float(end.state.board.moves),
                    "witness": witness(
                        parent, path.initial_action, path.continuation_edges, by_id
                    ),
                }
            )
        row = {
            "population": population,
            "selection": {
                "state": key(parent),
                "depth": selected.selected_depth,
                "step": selected.depth_selection_step,
                "rank": selected.selected_node_rank,
                "count": selected.ranked_candidate_count,
                "priority": selected.selected_node_priority,
                "source": selected.selected_node_candidate_source.replace("_self", ""),
            },
            "initial": initial,
            "choices": choices,
            "paths": paths,
            "predictions": list(evaluator.requests),
            "allocations": [
                {
                    "parent": key(by_id[int(a.parent_node_id)]),
                    "candidates": [
                        action(by_id[int(a.parent_node_id)], b)
                        for b in a.candidate_actions
                    ],
                    "selected": [
                        action(by_id[int(a.parent_node_id)], b)
                        for b in a.selected_actions
                    ],
                }
                for a in rollout.allocation_reports
            ],
            "graph": capture(runtime),
            "draws": {name: _cursor(rng) for name, rng in streams.items()},
        }
        assert choice_index == len(observer.calls)
        if case.get("patches") and step == case.get("patch_step", 0):
            candidates = [
                n
                for n in all_nodes
                if n.id != parent.id
                and not n.state.is_terminal
                and not n.tree_evaluation.has_exact_value()
            ]
            target = next(
                n
                for n in candidates
                if not n.all_branches_generated
                and (not case.get("patch_shared") or n.parent_count() > 1)
            )
            row["patches"] = []
            for score in [100.0, -100.0]:
                runtime.apply_node_value_updates(
                    [NodeValueUpdate(str(target.id), score)], allow_missing=False
                )
                row["patches"].append(
                    {
                        "state": key(target),
                        "score": score,
                        "graph": capture(runtime),
                        "population": populations(runtime),
                    }
                )
        if case.get("refresh"):
            before = capture(runtime)
            before_origins = origins(runtime)
            evaluator = evaluator_factory(100.0 if step == 0 else -100.0)
            runtime.set_evaluator(evaluator)
            assert capture(runtime) == before
            assert origins(runtime) == before_origins
            eligible = [
                n
                for n in all_nodes
                if not n.all_branches_generated
                and not n.tree_evaluation.has_exact_value()
            ]
            if case.get("refresh_shared"):
                eligible.sort(key=lambda n: n.parent_count() <= 1)
            targets = eligible[:2]
            report = runtime.reevaluate_nodes([*targets, targets[0]])
            assert report.reevaluated_count == len(targets)
            row["refresh"] = {
                "generation": runtime.evaluator_version,
                "before_origins": before_origins,
                "requests": list(evaluator.requests),
                "graph": capture(runtime),
                "population": populations(runtime),
                "origins": origins(runtime),
            }
        trace.append(row)
        if restore and step == case["restore_after"]:
            payload = build_search_checkpoint_payload(runtime, state_codec=Codec())
            evaluator = evaluator_factory(evaluator.offset)
            runtime = load_search_from_checkpoint_payload(
                payload,
                state_codec=Codec(),
                dynamics=Dynamics(True),
                args=arguments(),
                state_type=State,
                master_state_value_evaluator=evaluator,
                node_tree_evaluation_factory=NodeMaxEvaluationFactory(),
                state_cache_capacity=0,
            )
            # External controlled inputs belong to the harness. Python's native
            # checkpoint remains unchanged; do not pretend its RNG is ChaCha/tape.
            _wire_streams(runtime, streams)
    return {
        "name": case["name"],
        "steps": trace,
        "draws": {name: rng.events for name, rng in streams.items()},
    }


def origins(runtime: Any) -> list:
    """Prediction generations only; terminal facts have no model provenance."""
    return [
        [
            key(n),
            None
            if n.state.is_terminal
            else n.tree_evaluation.direct_evaluation_version,
        ]
        for n in nodes(runtime)
    ]


def graph_check(graph: dict) -> str:
    """Compact fixture guard, not identity/authentication; full comparison is exact."""
    payload = [
        [
            n["state"],
            n["terminal"],
            n["complete"],
            n["legal"],
            [[e["action"], e["state"]] for e in n["children"]],
            n["parents"],
            [
                None if n[k] is None else n[k]["certainty"]
                for k in ("direct", "tree", "effective")
            ],
            n["source"],
            n["optimal"],
            n["unique_pv"],
        ]
        for n in graph["nodes"]
    ]
    result = 14695981039346656037
    for byte in json.dumps(payload, separators=(",", ":")).encode("ascii"):
        result = ((result ^ byte) * 1099511628211) & ((1 << 64) - 1)
    return f"{result:016x}"


def summary(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Small shared golden: full graphs are compared dynamically, not checked in."""
    return [
        {
            "selection": {k: v for k, v in row["selection"].items() if k != "state"},
            "selected_lines": row["selection"]["state"][1],
            "initial_actions": [x["action"] for x in row["initial"]],
            "paths": [
                {
                    "initial": p["initial"],
                    "stop": p["stop"],
                    "extra": p["extra"],
                    "traversals": p["traversals"],
                    "terminal": p["terminal"],
                }
                for p in row["paths"]
            ],
            "nodes": len(row["graph"]["nodes"]),
            "edges": row["graph"]["edges"],
            "root": row["graph"]["nodes"][0]["effective"],
            "draws": row["draws"],
            "graph_check": graph_check(row["graph"]),
            "patches": [
                {
                    "root": p["graph"]["nodes"][0]["effective"],
                    "graph_check": graph_check(p["graph"]),
                }
                for p in row.get("patches", [])
            ],
        }
        for row in result["steps"]
    ]


def run_parallel(fixture: dict) -> list[dict]:
    """Existing table-game adapter: parallel edges and two existing-edge traversals."""
    from tests.test_native_conformance import _runtime

    runtime = _runtime(fixture, opening_expansion=arguments().opening_expansion)
    streams = {name: DecisionTape(events) for name, events in fixture["draws"].items()}
    executor = runtime.tree_manager.opening_expansion_executor
    executor.allocation_random_generator = streams["allocation"]
    executor.rollout_action_selector = RandomLegalPreferOpenableActionSelector(
        streams["continuation"]
    )
    result = []
    for _ in range(2):
        runtime.step(
            expansion_budget=OpeningExpansionBudget(
                require_complete_initial_batch=True, retain_continuation_edges=True
            )
        )
        ns = nodes(runtime)
        by_id = {n.id: n for n in ns}

        def name(public_id: Any, mapping: dict = by_id) -> str:
            return mapping[int(public_id)].state.node_id

        report = runtime.tree_manager.latest_rollout_report
        result.append(
            {
                "allocations": [
                    {
                        "parent": name(a.parent_node_id),
                        "candidates": list(a.candidate_actions),
                        "selected": list(a.selected_actions),
                    }
                    for a in report.allocation_reports
                ],
                "paths": [
                    {
                        "parent": name(p.parent_node_id),
                        "initial": p.initial_action,
                        "end": name(p.end_node_id),
                        "stop": p.stop_reason,
                        "traversals": p.traversal_count,
                        "edges": [
                            [
                                name(e.parent_node_id),
                                e.action,
                                name(e.child_node_id),
                                e.materialized,
                            ]
                            for e in p.continuation_edges
                        ],
                    }
                    for p in report.path_reports
                ],
                "graph": [
                    {
                        "state": [n.tree_depth, n.state.node_id],
                        "complete": n.all_branches_generated or n.state.is_game_over(),
                        "direct": value(n.tree_evaluation.direct_value),
                        "tree": value(n.tree_evaluation.tree_value),
                        "effective": value(n.tree_evaluation.get_value()),
                        "children": [
                            [b, c.state.node_id]
                            for b, c in n.iter_child_links()
                            if c is not None
                        ],
                    }
                    for n in ns
                ],
                "draws": {name: rng.cursor for name, rng in streams.items()},
            }
        )
    return result
