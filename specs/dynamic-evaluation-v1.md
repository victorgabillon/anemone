# Dynamic evaluation v1

A model change, a new prediction, a replacement prediction and a changed ancestor
value are four different operations. This contract keeps them separate.

## Native lifecycle

`set_evaluator_for_future()` advances the local generation. Existing predictions,
per-node generations, topology, evidence, cached backups, PVs and selector entries
remain unchanged. With no pending batch it is O(1); with pending work it reissues
only those tickets under a fresh batch ID/generation. The application owns the
mapping from generation to model parameters/identity. A generation is not a model
content hash, EMA receipt or scientific provenance record.

`request_reevaluation(scope, limit)` creates an ordered, exclusive evaluation batch
for existing nodes. It does not erase their old predictions. All scopes skip nodes
whose **effective value is exact**, including terminal states and proven positions.
This deliberately conservative native contract is stricter than Python's ability
to update the unused estimated direct slot of a completely opened exact node.
It preserves proof semantics and avoids inference that cannot affect search.

| Scope | Order / cost |
|---|---|
| `Nodes(&handles)` | First occurrence in caller order; validates all supplied handles, including a tail beyond the limit; O(input + selected log selected) |
| `RootChildren` | Existing root edge order, shared/parallel children deduplicated; no other nodes examined |
| `PrincipalVariation` | Current best path below root; follows existing best edges |
| `Frontier` | Existing Linoo index: depth ascending, then descending priority and creation ties; requires configured Linoo; no whole-graph scan |
| `Leaves` | Nodes without outgoing edges, in depth/creation order; scans until the selected limit, worst case O(graph) |
| `All` | Depth/creation order; scans until the selected limit, worst case O(graph) |

Limits count unique eligible nodes. Zero/empty requests create no batch. Use
explicit bounded handle windows for application-specific population traversal.
There is no new authoritative node index or persistent learning cache.

Existing ordered tickets carry graph epoch, node, direct-prediction revision and
evaluator generation. `apply` validates the complete response before any write:
length, order, exact ticket identity, finite scores, current generation/revision
and one-use batch identity. Wrong, missing, duplicate, reordered, foreign, stale
and nonfinite responses leave the outstanding batch retryable. While pending,
search expansion, patches and snapshots are refused. Future-only activation may
reissue the same work; the previous response becomes invalid. Public exclusive
ownership prevents revision races; a private fault-injection test independently
checks the revision fence. Direct revisions are readable through nodes/tickets.

Accepted estimates can increase or decrease. Existing all-parent propagation
recomputes selected nodes and affected ancestors deepest first, including parallel
and shared links; equality includes certainty, proof, PV and effective value.
Unchanged ancestors stop propagation. Linoo membership is synchronized through the
same path. No replacement backup engine or selection cache was added.

## Recovery

The existing native snapshot v2 already stores global/per-node generations, direct
prediction revisions, values, evidence, links, selector cursor and random streams.
No format evolution is needed; v1 compatibility remains covered. Snapshots require
a settled graph. Restoration allocates a fresh public epoch; old handles/tickets
are invalid. Model parameters remain application-owned and must be restored with
the correct generation mapping and numerical/profile identity.

## Python and consumers

Python `TreeExploration.set_evaluator` is future-only; `reevaluate_nodes` and scoped
refresh are separate. `apply_node_value_updates` is a local patch operation;
`refresh_with_evaluator(scope="all")` performs whole-population inference/backups.
Prepared evaluator v1 builds/validates/installs a whole context and deliberately
supports only `search_only` or `independent_rollout` RNG layouts. Its installation
and source validators explicitly reject allocation configuration/RNG state. That
is a supported-subset restriction, not a mathematical barrier to selective search
or ordinary model activation. Extending it would require allocation RNG/layout,
continuation and installation validation coverage; R9 does not relax that contract.

Chipiron main c5abce0583c8a5aa4973c6b7f98364683d6862d3 was inspected read-only:
`bootstrap/runtime/runner.py` separates future-only model activation and full
refresh; `runtime/reevaluation_patching.py` applies bounded patches;
`prediction_ema.py` blends **direct** predictions and retains application evidence.
The native engine supplies identity, revision and ordered application primitives.
Model content authentication, numerical recipes, asynchronous queues, EMA policy,
scientific origins and durable publication remain consumer responsibilities.
No Chipiron runtime or environment is changed by this work.

## Conformance and independent checks

R8's typed tapes, semantic geometry, first-divergence comparator and actual search
adapters are extended, not replaced. The existing diamond receives shared-node
predictions 7 then 1: both parents update and the recommendation changes A to B.
Two three-step Morpion 5T/5D cases activate new evaluators, check unchanged old
origins, issue deduplicated bounded reevaluation, compare ordered inference inputs,
all values, evidence, populations and later selections, then compare two subsequent
steps after each implementation's own settled restore. Model offsets and external
controlled-tape cursors belong to the test harness, not a common checkpoint format.

Exact/numerical/mathematical/unsupported classes from R8 remain applicable.
Native revisions have no claimed Python per-prediction equivalent. Native Linoo
`Frontier` is not Python's recursively ordered branch-frontier refresh population;
shared traces specify explicit node populations. Equal-score PV tie differences
remain optimal-set comparisons. No seeded RNG, prepared context or neural parity
is implied.

The native small-DAG oracle recomputes max values independently from direct inputs
and public topology. Unit-only work counters verify zero backups during future-only
activation/request creation and exactly two recomputations for an unchanged
single-node update with one parent. This is a complexity regression, not a speedup
measurement. Existing minimax/proof and R8 regressions remain relevant.

```sh
cargo +1.99.0 build --manifest-path rust/Cargo.toml --offline --locked --example dynamic_evaluation
PYTHONPATH=src:../atomheart/src:../valanga/src /path/to/python3.14 -B -m tests.test_dynamic_evaluation --native rust/target/debug/examples/dynamic_evaluation
cargo +1.99.0 test --manifest-path rust/Cargo.toml --offline --locked --test reevaluation --test dynamic_evaluation
```
