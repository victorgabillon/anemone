# Reachable observations, separate from search values

`anemone.evidence` computes an extremum of **observations in the explored
reachable subgraph, including the current node**. The caller decides when to
run it. Importing it installs no hook, changes no constructor and adds no field
to a search node. Search, backup, selection, proof checking, evaluator refresh
and checkpoint formats are unchanged.

For a local observation `f` and a fixed order:

```text
R(n) = extremum({f(n), R(child_1), ..., R(child_k)} excluding None)
```

The result is `None` when that set is empty. Otherwise it is an immutable
`ReachableObservation(score, source_id)`. Zero is an observation, not absence.
MAX and MIN are explicit; neither is inferred from whose turn it is. Equal
scores choose the lexicographically smallest source ID, including the current
node. IDs are strings, so `"10"` precedes `"2"`. This rule is independent of
iteration order. Signed zero is normalized to positive zero.

## A first observation

A partial search has opened two children of the root. One child has a recorded
terminal score of 78. The other is still open. Rows list children before
parents, and the scores use the same player's perspective throughout.

```python
from anemone.evidence import ObservationOrder, best_reachable

children = {"finish": (), "open": (), "root": ("finish", "open")}
terminal_scores = {"finish": 78}
observations = best_reachable(
    children,
    node_id=str,
    child_ids=children.__getitem__,
    local_value=terminal_scores.get,
    order=ObservationOrder.MAX,
)
root = observations["root"]
assert root is not None and (root.score, root.source_id) == (78, "finish")
assert observations["open"] is None
```

The root entry records the score reached on the terminal branch. The open
branch may still produce other scores.

## Why one small generic primitive

Terminal observations and Morpion lower-bound observations have the same
reduction and different local extractors. Maintaining two recursive algorithms
would duplicate topology, tie-breaking and absence semantics. `best_reachable`
therefore owns the traversal and `reduce_reachable` exposes its single-node
operation. The latter lets a Dataset reader calculate several quantities in
its **existing traversal**.

Terminal extraction is provided for live nodes and exported metadata. A second
`compute_terminal_evidence` traversal or convenience wrapper is unnecessary:
it would hide the explicit graph order and scalar perspective while adding no
validation. No plugin registry, solver, `BoundsPolicy` or persistent cache is
introduced. The optional incremental strategy below reuses the same reducer.

A non-game use is a dependency DAG of tasks: the same reduction can report the
largest measured memory usage of a reachable task, with that task's identity.
This is a maximum of observations, not the simultaneous memory of the pipeline.

## Contracts and limits

- Input is a finite DAG. Each node ID appears exactly once, **all concrete
  children precede every parent**, and all concrete referenced children occur
  in the input. Disconnected components, shared descendants and repeated edges
  are supported. Unexpanded branch slots are omitted; they supply no evidence.
- Duplicate IDs, missing/forward references and cycles are rejected. There is
  no recursion, automatic topological sort or silent pruning in the core.
- Local scores are finite floats (representable integers are accepted). NaN,
  infinity and booleans are rejected. Scores must use one common scalar utility
  perspective and scale. Do not mix side-to-move values, discounted values at
  different depths, or model identities without defining their meaning first.
- Callers authenticate facts, origins, node identities and topology with their
  existing readers. These helpers do not prove a terminal certificate or legal
  reachability from raw, untrusted JSON. Extractors must be read-only and must
  not materialize lazy positions.
- A graph must not change during traversal. A later expansion, retraction or
  change to extractor facts requires a new calculation; the batch table is a snapshot,
  not a maintained index. Persisted observations, if needed, must be bound to
  the caller's existing snapshot identity. No new persistence format is defined.
- The witness is a source ID, not a stored path or position. The owning snapshot
  supplies its provenance. Retaining the result does not retain graph objects.

An accessible winning terminal in a MAX/MIN game is **not** a guaranteed win:
an opponent may choose another branch. For example, MAX chooses between MIN
subtrees `[+1, -1]` and `[0, 0]`; the reachable maximum is `+1`, but minimax is
`0`. Nothing here changes `Value`, `Certainty` or exactness. A nonterminal
`FORCED` value is not a terminal witness.

## Live search graph

```python
from anemone.evidence import (
    ObservationOrder,
    best_reachable,
    live_child_ids,
    live_nodes_bottom_up,
    live_terminal_score,
)

observations = best_reachable(
    live_nodes_bottom_up(tree),
    node_id=lambda node: str(node.id),
    child_ids=live_child_ids,
    local_value=live_terminal_score,
    order=ObservationOrder.MAX,
)
root_observation = observations[str(tree.root_node.id)]
```

The adapter uses the existing depth buckets. It requires strictly increasing
depth along concrete edges and checks bucket membership. It reads stored
values and concrete links, not `state`, `tag`, legal moves, or compatibility
child dictionaries that allocate lazy storage. Terminal facts must be local
`TERMINAL` values with valid over-event metadata, no concrete child, and no
conflicting backed-up value. These consistency checks supplement, rather than
replace, the runtime's existing certificate validation.

## Validated exported metadata

```python
from anemone.evidence import (
    ObservationOrder,
    best_reachable,
    snapshot_nodes_bottom_up,
    snapshot_terminal_score,
)

observations = best_reachable(
    snapshot_nodes_bottom_up(snapshot),
    node_id=lambda node: node.node_id,
    child_ids=lambda node: node.child_ids,
    local_value=snapshot_terminal_score,
    order=ObservationOrder.MAX,
)
```

This adapter is for an already validated `TrainingTreeSnapshot` with explicit
scalar extractors used at export. Terminal flags, exactness and recorded scalar
facts must agree. Nonterminal exact values are ignored for terminal evidence.
`state_ref_payload`, targets and arbitrary metadata are never decoded. The
convenience sorter orders references by descending depth; a scientific reader
already yielding children before parents should pass its iterator directly to
`best_reachable` and avoid this sort. Neither API requires a complete position
snapshot or an additional graph materialization.

## Two quantities in an existing pass

```python
from anemone.evidence import ObservationOrder, reduce_reachable

terminals = {}
lower_bounds = {}
for row in validated_rows_bottom_up:
    # Children must already be present. The owning reader checks topology.
    terminals[row.node_id] = reduce_reachable(
        row.node_id,
        terminal_score_or_none(row),
        (terminals[key] for key in row.child_ids),
        order=ObservationOrder.MAX,
    )
    lower_bounds[row.node_id] = reduce_reachable(
        row.node_id,
        morpion_local_lower_bound(row),
        (lower_bounds[key] for key in row.child_ids),
        order=ObservationOrder.MAX,
    )
```

The last two extractors belong to the consumer. For Morpion's undiscounted
single-agent final score, a validated exact value can be used as the local
bound; otherwise an authenticated nonterminal at **absolute played-move count**
`d` supplies `d + 1`. A terminal supplies its exact score, not `d + 1`.
Relative search depth is not a substitute for `d`. Taking a reachable maximum
is a lower bound here because the player can choose that legal continuation;
this reasoning does not transfer to minimax or arbitrary scalar objectives.
Contradictory certified facts remain an input-validation error, not something
the extremum operation repairs.

The primitive never relabels an ESTIMATE as FORCED, alters a search value or
recursively substitutes new learning targets into backup. An observed
continuation and a scientific exactness proof remain different facts.

## Complexity, ownership and measurement

With bounded-length IDs, `best_reachable` takes O(V + E) time and O(V) result
storage. Observations can be shared immutably across entries; no object is
allocated for an absent local value. There is no separate adjacency copy or
DFS stack. A call to `reduce_reachable` uses O(1) temporary space beyond its
child iterator and does not retain it.

The live adapter adds O(D log D) sorting of D depth keys. The snapshot
convenience adapter adds O(V log V) sorting and O(V) node references. These
adapters do not materialize positions. Avoid the sorter when the reader already
provides a suitable order.

An O(V) result table is **not constant-memory streaming**. A bounded-memory
reader can stream its existing metadata into it without duplicating states,
but must budget the table. Consumers with an external result store or a known
last-use schedule can call `reduce_reachable` themselves. No implicit eviction
policy or disk cache is imposed on them.

For occasional reads, a single pass when the results are needed avoids
maintaining a table through intervening expansions. If queries follow each
search step, benchmark incremental maintenance at the application's actual
read frequency. Shared descendants and changes near the leaves can trigger
updates through many ancestors. Include those updates in timing comparisons.

## Optional incremental maintenance

```python
from anemone.evidence import ObservationOrder, ReachableEvidencePropagator

terminal = ReachableEvidencePropagator(search, order=ObservationOrder.MAX)
report = terminal.step()  # native search.step(), then evidence maintenance
observed = terminal.for_node(search.tree.root_node)
```

This explicit companion does not subclass or replace `TreeExploration`. The
runtime, factories, nodes and their disabled hot path remain unchanged. The
first construction is a metadata-only bottom-up reconstruction. It stores one
integer-keyed table with weak node identities and immutable observations.
Reads accept the actual node, not an unscoped ID from another runtime. The
runtime/tree are also weakly bound. Retaining evidence alone does not retain
the graph (a consumer must likewise avoid capturing it in its extractor).

A loop managing multiple quantities calls the native step once:

```python
terminal = ReachableEvidencePropagator(search, order=ObservationOrder.MAX)
local_bound = ReachableEvidencePropagator(
    search,
    order=ObservationOrder.MAX,
    local_value=consumer_local_bound,
)
search.step()
terminal.update()
local_bound.update(local_changes=consumer_changed_bound_nodes)
```

The latter iterable must include **all** changed consumer-local facts, even
ones on ancestors changed by proof backup. A generic extractor can depend on
more than terminal discoveries. No Morpion rule, prediction, proof or bound
interpretation is imposed by this library. Arbitrary stable facts and local
fact retractions/decreases work through explicit notification and complete
child recomputation. Direct writes without notification are outside the
contract; a full graph scan is not secretly performed on every lookup.

Each expansion log includes creations and connections to existing subtrees.
New entries are initialized bottom-up; every connected child seeds the existing
`propagate_dirty_ancestors` scheduler. A recomputed observation (including its
witness ID) propagates only when it changes. New evidence cannot be masked by
an unchanged neural estimate or PV. An unchanged child still seeds a newly
connected parent. Multiple quantities currently use separate propagators;
there is no new scheduler or callback registry to fuse them.

Updates return `EvidenceUpdate` counts of created nodes, reductions, changes
and touched ancestors. A node may be reduced during initialization and again
in an ancestor wave, so reductions are not a count of distinct nodes. These
counts exclude work done by the underlying search. `last_update` also exposes
the last completed update after `step()`.

Lifecycle and failure rules:

- Call `update()` immediately after each native step or use the companion's
  `step()`. Reads refuse an unconsumed log. Count/log inconsistencies, skipped
  structural waves and identity collisions fail closed. Empty no-op waves do
  not alter evidence.
- `step()` invalidates the companion if native search fails partway through.
  If calling the native runtime directly, discard/rebuild the companion after
  **any failed mutation**, even if no completed expansion log was published.
- Successful evaluator replacement and neural reevaluation preserve terminal
  evidence when node identities and terminal facts remain unchanged. The
  native prepared-install invalidation guard also protects evidence reads.
- Tree replacement, node-ID reuse, structural rollback, graph surgery or a
  failed evidence update require a new instance on the authenticated runtime.
  There is no reset flag to expose partially updated results.
- Cold restoration constructs new identities: reconstruct from the existing
  validated graph metadata. There is no evidence field in the checkpoint.
- `search.explore()` does not automatically maintain a companion. Use an
  explicit step loop when enabling it, or rebuild after an existing full run.
- Mutation and observation are synchronous; concurrent mutations need the
  caller's existing exclusion. This module adds no lock or transaction layer.

Storage is deliberately independent of the reduction strategy. The table
choice avoids adding slots to disabled nodes and avoids losing observations
when prepared installation replaces `NodeTreeEvaluationState`. It is not a
claim that Python dictionaries are smaller than node fields or compact arrays.
Budget the entries and their identity guards when measuring memory on the
graph used by your application.
