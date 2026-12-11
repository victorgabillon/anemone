# Reachable observations, separate from search values

`anemone.evidence` computes an extremum of **observations in the explored
reachable subgraph, including the current node**. The caller decides when to
run it. Importing it installs no hook, changes no constructor and adds no field
to a search node. Search, backup, selection, proof checking, evaluator refresh
and checkpoint formats are unchanged.

For a local observation `f` and a fixed order:

```text
R(n) = extremum({f(n), R(child_1), ..., R(child_k)} excluding None
```

The result is `None` when that set is empty. Otherwise it is an immutable
`ReachableObservation(score, source_id)`. Zero is an observation, not absence.
MAX and MIN are explicit; neither is inferred from whose turn it is. Equal
scores choose the lexicographically smallest source ID, including the current
node. IDs are strings, so `"10"` precedes `"2"`. This rule is independent of
iteration order. Signed zero is normalized to positive zero.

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
validation. No plugin registry, solver, `BoundsPolicy`, incremental propagator
or persistent cache is introduced.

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
  model refresh requires a new calculation; the returned table is a snapshot,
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

The prepared external measurement separates graph preparation, reduction
(including the result table), incremental result allocation, serialized result
storage and state materialization. It includes a deterministic synthetic DAG
at 10,000 and 100,000 nodes with shared descendants. Timing runs do not use a
profiler; allocation measurements are separate processes. Synthetic scaling
does not establish a speedup or peak memory for a historical Morpion run.
The focused validation and measurements must complete before integration; no
performance gain is claimed by this implementation.
