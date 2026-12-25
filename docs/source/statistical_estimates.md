# Recursive statistical estimates

`anemone.evidence.recursive_estimates` is an opt-in, read-only calculation on
a frozen maximization or zero-sum adversarial DAG. Its pessimistic and optimistic numbers are
**statistical hypotheses, not certified bounds or a confidence interval**.
It neither changes search values nor installs a search hook. There is no
central estimate, training target, new certainty flag or checkpoint field.

For authoritative exact input `E`, direct evaluation `D`, and represented
children already transformed to the parent's utility coordinates:

| Node | Pessimistic L | Optimistic U |
| --- | --- | --- |
| Exact, terminal or nonterminal | E | E |
| Non-exact, no concrete children | D | D |
| Non-exact, partially expanded | mean of child L | max(D, child U) |
| Non-exact, fully expanded with children | mean of child L | max of child U |

The immutable result has `pessimistic`, `optimistic`, and a `StatisticalSource`:
`EXACT_INPUT`, `DIRECT_SEED`, or `RECURSIVE`. Source records how the pair was
obtained. It is not a Valanga `Certainty` or an independent certificate.
Equal values never establish exactness. A direct seed is especially unsuitable
as an independent target for the same prediction that produced it. A recursive
pair may also depend on direct predictions, so its source does not establish
independent supervision. Target selection remains entirely consumer-owned.
Construction requires equal endpoints for `EXACT_INPUT` and `DIRECT_SEED`.
`RECURSIVE` may have equal or unequal endpoints; equality does not change source.

## Consumer contract

```python
from anemone.evidence import (
    StatisticalInput,
    recursive_estimates,
    snapshot_nodes_bottom_up,
)

# These facts must be authenticated against the SAME snapshot identity.
# exact_values maps each node to its authoritative exact scalar or None.
# opening maps each node to the authoritative completeness flag.
result = recursive_estimates(
    snapshot_nodes_bottom_up(snapshot),
    node_id=lambda node: node.node_id,
    child_ids=lambda node: node.child_ids,
    local_input=lambda node: StatisticalInput(
        direct=node.direct_value_scalar,
        exact=exact_values[node.node_id],
        fully_expanded=opening[node.node_id],
        terminal=node.is_terminal,
    ),
)
```

The ordinary `TrainingNodeSnapshot` does **not** contain opening completeness
or certainty for each stored scalar. A node-level `is_exact` flag alone does
not tell which direct/tree/effective scalar is authoritative. In particular,
the effective search candidate can favor a larger estimate over an exact
child-derived value at a partially opened node. Do not select a scalar by
convenience or assume every node with children is fully opened.

Chipiron's authenticated scientific `value_contract` sidecar already supplies
`all_branches_generated`, serialized values and per-value certainties. A
consumer can supply the four generic facts above without any Anemone dependency
on Chipiron or Morpion. Resolve conflicting exact facts using the existing
reader's validation; an inconsistent certificate is not something this reducer
can repair. A reliable point target, if available, remains separate.

Live callers can reuse `live_nodes_bottom_up`, `live_child_ids`, typed stored
`Value` certainties, and synchronized `all_branches_generated` bookkeeping.
Run only at a quiescent boundary. Calling legal-action helpers to reconstruct
opening status can materialize cold states; this API never does that for you.
Check stale or conflicting opening facts in the owning runtime/reader.

### Missing and inconsistent information

- Direct values are required for childless non-exact seeds and partially
  expanded non-exact nodes. Exact nodes and fully expanded nodes with children
  can omit them. No search-value fallback, zero imputation or child omission
  repairs a missing direct evaluation.
- Opening completeness is required at non-exact nodes with children. Unknown
  completeness is harmless for exact nodes and childless seeds and is accepted
  only there. A fully expanded childless non-exact node follows the requested
  seed rule; the consumer must authenticate its domain-specific meaning.
- Terminal input requires an exact scalar and forbids concrete children.
  An exact nonterminal can have children. Exact input overrides neural values;
  a different finite neural prediction is not a conflicting certificate.
- Supplied numbers must be finite real floats or representable integers.
  Booleans, NaN and infinity are rejected even in unused inputs. Signed zero
  is canonicalized. Invalid flags and unordered pairs also fail closed.
- Every ID is a nonempty string, appears once, and has all referenced concrete
  children earlier in the stream. Cycles, missing references and forward
  references fail closed, including beneath exact nodes. Unexpanded slots
  should not appear as child IDs: they are represented only by partial
  completeness and the parent's D, not a fictional value.

### Transpositions and repeated references

The iterable is a collection of represented **actions**, with one entry per
concrete child link. Repeated child IDs therefore have multiplicity in the
mean. For child L values `0, 90, 90`, L is `60`, not `45`. This matches live
`iter_child_nodes()`, which iterates concrete branch links. Shared descendants
are computed once and reused by every parent; paths are never enumerated.

Accidental duplicate entries cannot be distinguished from distinct actions by
IDs alone. The producer must supply each intended action exactly once. If the
research definition instead averages distinct successor states, explicitly
deduplicate each parent's IDs before calling. This changes the estimand and
must be recorded with the results. The training exporter preserves multiplicity
for live iterators but its compatibility dictionary fallback deduplicates;
generic snapshots do not universally certify branch multiplicity. Obtain
edge data from the consumer when that distinction matters. Never collapse
transpositions across *different* parents.

### Value coordinates and minimax

All inputs and children must be in the parent's maximization coordinates.
Identity is appropriate for undiscounted absolute final scores. An optional
`to_parent(parent, child_id, estimate)` callback transforms the **whole pair**.
Each consumed transformation must return a `StatisticalEstimate` with the same
source as its child. A coordinate conversion cannot relabel a seed as exact or
recursive, or discard the provenance of an exact input.
Positive affine conversions such as reward plus nonnegative discount can be
applied to each endpoint. Distinct actions to the same child must share that
transformation with this ID-based API. For edge-specific rewards, use
`reduce_statistical(local, transformed_children)` in the consumer's existing
edge-aware traversal. Nonlinear conversions do not commute with the mean;
the consumer owns mathematical validity, beyond the finite/ordered pair checks.

For a zero-sum game, express each node's D and authoritative exact value in
that node's player's perspective. Then use the same MAX reducer at every node:

```python
from anemone.evidence import StatisticalEstimate


def to_parent(parent, child_id, child):
    # players is authenticated metadata from the same frozen graph.
    if players[parent.node_id] == players[child_id]:
        return child
    return StatisticalEstimate(-child.optimistic, -child.pessimistic, child.source)
```

Pass this function as `to_parent=`. Determine player equality from metadata,
never depth parity: extra turns keep the pair; a perspective change swaps and
negates endpoints. One transposed node has one declared perspective; each
incoming edge converts its cached pair for its own parent. Terminal nodes also
need a declared scalar perspective even though no player acts there.
To report a MIN node in the fixed MAX player's perspective, apply the same
swap-negation to its result. L/U labels always refer to the current coordinates.

The equivalence is algebraic. In MIN coordinates, the child pair is
`(-U_fixed, -L_fixed)`. Applying mean/MAX gives
`(-mean(U_fixed), -min(L_fixed))`; converting back yields the desired dual:

| Acting player in fixed perspective | Full L | Full U | Partial change |
| --- | --- | --- | --- |
| MAX | mean(child L) | max(child U) | U includes max with D |
| MIN | min(child L) | mean(child U) | L includes min with D |

For partial MIN nodes, the relative direct value is `-D_fixed`, so including
it in the relative upper maximum produces `min(D_fixed, child L_fixed)`.
No MIN reducer, turn enum, game-state access or inherited policy is needed.
The earlier unreleased candidate's scalar callback could only produce `(-L,-U)`;
it was insufficient for minimax. This pair callback replaces that unpublished
signature; Anemone 0.5.0 has neither signature.

### Replacing the mathematical policy

`recursive_estimates(..., reducer=my_reducer)` independently replaces the local
calculation. A reducer is a pure callable accepting `StatisticalInput` and an
iterable of already transformed child estimates, returning `StatisticalEstimate`.
The default is `reduce_statistical`; an experiment can inject a median or other
pair aggregation without rewriting traversal or coordinate conversion. Such a
policy owns its exact/seed/partial rules and scientific interpretation; the
default recurrence's theorem does not automatically transfer to another policy.
The graph driver always validates topology, even if a policy short-circuits or
catches a child-reference exception. A per-node completion marker distinguishes
normal exhaustion from a generator closed by a swallowed validation error.
This adds constant auxiliary space without retaining adjacency or a second pass.
Unused transformations are not invoked by a short-circuiting policy. Reducers
remain responsible for their own mathematics and must propagate fact/conversion
errors; callback validation is not authentication of user-supplied scientific facts.
No extra public protocol class, registry, inheritance or new result framework is
needed. Streaming consumers can still call the local reducer directly.

## The fixed-frontier minimax property

For a finite fully represented zero-sum tree (or acyclic transposition graph),
fix every frontier evaluation. Treat authoritative exact internal nodes as
absorbing cutoffs in **all three** calculations. Then the default recurrence,
in a fixed player perspective, satisfies `L <= M <= U`, where M is ordinary
numeric minimax on that same evaluated frontier.

At a frontier/cutoff, `L=M=U`. For MAX, induction gives
`mean(L_children) <= max(M_children) <= max(U_children)`. For MIN, it gives
`min(L_children) <= min(M_children) <= mean(U_children)`. This is also a
bottom-up proof for a DAG; neither strict alternation nor a uniform depth is
required. The statement concerns numeric utilities, not Anemone's additional
terminal-outcome ordering or certificate tie breaks.

L is the expected payoff when MAX chooses uniformly among represented actions
at each of its nodes and MIN responds optimally to that policy. U is the payoff
when MAX responds optimally to a uniformly acting MIN. Thus L can understate
optimal MAX play, while U can overstate performance against optimal MIN play.
Uniformity is local over actions, including multiplicity, not over all leaves.
Transpositions share computation; they do not supply independent observations.

For partial nodes, the same inequalities still enclose minimax restricted to
represented actions. They also enclose an artificial game where each partial
node can choose D as an extra terminal action. The averaging endpoint excludes
that artificial action, so this is not uniform play over all actions of the
artificial game. Neither game is the unknown full game. The independent tests
check both partial interpretations without supplying fictional children to
production.

This is a property of the **fixed evaluated model**, not certified bounds on
unknown true leaf values. Biased frontier predictions can place both L and U
on the same side of the true game value. Likewise, an internal authoritative
exact override can disagree with heuristic minimax computed by ignoring that
override; the theorem compares identical cutoffs, not contradictory frontiers.
Equality of L and U still does not establish a scientific exactness proof.

## Hand calculations and scientific limits

Children `100, 80` give `(L,U)=(90,100)` when full. Partial opening with parent
`D=130` gives `(90,130)`; `D=70` gives `(90,100)`. Completing expansion removes
the parent's D. If `80` is reevaluated to `60`, L becomes `80` while U remains
`100`. Propagation must notice that L-only change.

For a full root whose children are a full subtree `[0,100]` and a seed `80`,
L is `(50+80)/2=65`. Averaging all reachable leaves would give `60`; averaging
the children's maximized search values would give `90`. Neither is this rule.
Each level applies its own equal action weights, so deep and unevenly branching
graphs weight leaves differently. On a DAG, a shared continuation can influence
multiple choices; it is not multiple independent statistical evidence.

“Pessimistic” means this local averaging hypothesis, not a calibrated lower
quantile or guaranteed underestimate. Search-selected children are biased;
unopened actions have no contribution to L. Repeated averaging can depress L
relative to the maximizing objective, especially through weak sibling branches,
but it cannot remove an upward bias in all neural seeds. U's maximum can amplify
optimistic model errors, and dropping D on full expansion can sharply reduce U.
Either expansion or reevaluation can move estimates non-monotonically.

Both estimates can be above the truth (predictions `100,80`, true optimum `10`)
or below it (the same predictions, true optimum `200`). The numerical invariant
`L <= U` follows by induction from ordered pairs and admissible transforms;
it provides no truth coverage, independence, confidence level or proof.
Neither quantity should be merged into reachable certified evidence or relabeled
`FORCED`. Scientific calibration and target usefulness require separate study.

## Reuse, complexity and incremental follow-up

Existing Anemone supplied frozen training models, stored value contracts,
bottom-up live/snapshot adapters, witness extrema and a dirty-ancestor scheduler.
The added module supplies the statistical input/result types, one local
reducer and a small batch adapter with injected coordinates and reduction.
The statistical adapter uses the private policy-aware ordered-DAG fold in
`evidence.reachable`. `best_reachable` retains main's specialized loop and child
iterator: its fixed reducer always exhausts its children, whereas custom
statistical reducers require a final topology drain and completion marker.
This avoids per-edge tuple/adapter costs in witness batches without adding a
public graph engine. Both paths reuse scalar/ID validation and their existing
local reducers. Witness extrema cannot implement an arithmetic mean; the mean
has no single witness. A consumer-owned experimental
module could implement the same recurrence through today's public traversal
APIs; this opt-in module is the proposed minimal reusable core addition.

With bounded-length IDs and machine-float inputs, batch reduction is O(V+E)
work and O(V) result storage, with no adjacency/state/path copy. Python's
`statistics.mean` uses exact accumulation of float ratios, avoiding overflow
of a finite mean and making sibling permutations invariant. Its constant factor
is higher than a naive float sum. Temporary numeric accumulator size is bounded
by float exponent range and logarithmic count growth, rather than outdegree.
Snapshot sorting adds O(V log V) reference work; pass an existing bottom-up
iterator to avoid it. Timing and allocation measurements are separate processes.

Incremental maintenance is deliberately deferred. `propagate_dirty_ancestors`
is reusable, but `ReachableEvidencePropagator` owns a witness-specific table,
reducer and runtime admission/lifecycle checks. Subclassing private methods or
copying those guards would introduce a second maintenance responsibility.
The smallest follow-up is to share that internal lifecycle only when a second
live consumer is justified, while retaining distinct public result semantics:

1. Bind weak runtime/node identities and rebuild via this exact reducer.
2. Admit each expansion wave with existing identity/count/reciprocity checks.
   Recompute new nodes bottom-up and seed every newly connected parent even
   when the connected child's pair is unchanged.
3. Explicitly notify every changed direct/exact/terminal/opening fact and edge
   transform, including evaluator refresh of descendants and ancestor proof
   changes. A partial-to-full change needs a seed even without a new child.
4. Recompute from all represented children. Propagate when either scalar **or
   source** changes, regardless of search value, PV, or witness changes. Exact
   overrides naturally stop irrelevant waves.
5. Invalidate on failed updates, skipped waves, replacement, rollback or graph
   surgery; never expose partial tables. Restore by full recomputation.
6. Compare every maintained entry against batch after each event, including
   shared descendants, duplicate actions, retractions, L-only changes and
   unchanged children connected to new parents. Preserve existing search and
   certified-evidence fingerprints. Measure touched-edge work separately.

No incremental implementation or performance improvement is claimed here.
See `docs/research/recursive_estimates/README.md` for external validation commands
and `docs/research/recursive_estimates/ARCHITECTURE_REVIEW.md` for the second review.
