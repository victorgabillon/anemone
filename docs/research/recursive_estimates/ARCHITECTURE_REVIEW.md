# Second architectural review

The shared-fold description below records the qualified `6107740c` design.
The subsequent [batch performance revision](BATCH_REVIEW.md) restores main's
specialized witness batch loop; the statistical fold and public L/U API remain
unchanged. Qualification of the new source is pending owner-run validation.

This is a fresh review of source and equations against Anemone main
`0bc570898f67aece6a916d7b9c038f4bb0615fe1`, not a claim that the revised candidate
has executed validation. The first candidate was
`60a72f89ea57c1793bc4f1366c635ff87c40b5fb`; its verified 152-test focused receipt
is retained unchanged. The owner subsequently validated `d3f975a` with 168
focused tests; the narrow follow-up below has a new external validation gate.

## Findings and changes

The first candidate's local MAX reducer was already mathematically sufficient
for player-relative minimax. Its batch adapter was not: a scalar callback
applied independently to L and U gives `(-L,-U)`, rather than the necessary
`(-U,-L)`. The documentation incorrectly suggested that a separately specified
MIN/MAX construction was necessary instead of identifying this adapter defect.
That claim is corrected. The callback now receives/returns the whole immutable
pair and preserves source provenance under coordinate conversion.

The local reduction was also hard-coded in the graph driver. An optional
`reducer=` callable now replaces it independently. This matches the composition
used by explicit backup policies without adding policy classes or inheritance.
The separate bottom-up admission loop duplicated `best_reachable`; both now
use a small private fold in its existing module. No second topological sorter,
adjacency owner, registry, cache, graph protocol or public fold API is added.

The private fold checks all IDs/references even if an injected reducer does not
consume its child stream. A completion marker also rejects a generator closed
by a child-validation error swallowed by a policy. There is one result table, one visit per node and
one child-reference admission per represented edge. Unused transformations are
not invoked for a short-circuiting custom policy; the default consumes children
and validates their transformed estimates even at an exact nonterminal.

## Responsibility boundaries and existing conventions

| Responsibility | Owner | Existing architectural match |
| --- | --- | --- |
| Produce bottom-up order | Existing live/snapshot adapters or consumer reader | `evidence.adapters`; no automatic sorting in the fold |
| Validate IDs/order/references, store results | Private `_fold_bottom_up` in `evidence.reachable` | Shared by both statistical and witness batch adapters |
| Extract D, exact scalar, completeness, terminality | Consumer `local_input` returning frozen `StatisticalInput` | Existing evidence extractors keep domain authentication outside traversal |
| Convert child coordinates | Consumer `to_parent(parent, child_id, pair)` | Like objective context separated from aggregation; works on metadata |
| Mathematical node reduction | Injected pure `reducer`, default `reduce_statistical` | `ExplicitTreeBackupPolicy` composes aggregation and proof policies |
| Represent result | Frozen `StatisticalEstimate` and `StatisticalSource` | Immutable evidence values; no search `Value`, witness or proof payload |

`backup_policies.aggregation.AggregationPolicy` operates on mutable search
evaluation/branch caches and returns a selected canonical `Value`. Reusing that
protocol would couple this read-only numerical calculation to active search.
A callable is the smaller structural interface here. An experimental median
policy in the tests demonstrates independent replacement, retaining the same
graph inputs, ordering, coordinates and result table. New policies own their
own scientific and exact/seed/opening rules; the default theorem is not a
promise about arbitrary injected code.

`Objective` supplies state-aware interpretation of `Value`; the frozen
`AdversarialZeroSumObjective` composes `EvaluationOrdering`. This confirms the
separation of interpretation from aggregation. Neither object's ordering key
should be reused blindly as an arithmetic utility: terminal outcomes may be
projected to configured win/draw/loss scores, certainties affect comparisons,
and the API can require live state. Statistical means need one explicit numeric
scale and perspective. The new callback uses consumer-authenticated player
metadata and never loads `state` or imports a game-specific player enum.

`EvaluationOrdering` and backup proof policies retain all existing behavior.
The scalar minimax oracle in this review is ordinary numeric minimax, not a
claim of equivalence to every configured semantic ordering in active search.

## Mathematical check

For a MIN node in a fixed MAX perspective, convert each child `(L,U)` to
`(-U,-L)` in the node's own maximizing perspective. The existing reducer gives
`(-mean(U), -min(L))`. Transforming its output back gives `(min(L), mean(U))`.
For partial opening, `max(-D, -L_children)` becomes `min(D, L_children)`.
Same-player continuations use identity. A transposed node has one declared
perspective and is converted separately on every incoming edge. Neither sign
nor actor is inferred from depth or distance from root.

The fixed-frontier sandwich has an independent induction:

- Base: frontier evaluation or authoritative exact cutoff has `L=M=U`.
- MAX: `mean(L_children) <= max(M_children) <= max(U_children)`.
- MIN: `min(L_children) <= min(M_children) <= mean(U_children)`.

This uses identical frontier values/cutoffs and ordinary numeric minimax M.
It also holds for a finite acyclic graph by bottom-up induction. Float means
are correctly rounded from exact float-ratio sums; comparisons with a minimax
frontier endpoint preserve these extrema inequalities for identity/sign
conversions. No confidence statement about unknown true values follows.

Equivalently, L evaluates uniform action selection by MAX against optimal MIN
response; U evaluates optimal MAX response to uniform MIN action selection.
The new tests enumerate pure strategies independently to verify this on a
small irregular DAG, including same-player continuations and repeated actions.
The fixed-perspective Fraction oracle uses explicit MIN/MAX formulas rather
than production's player-relative transform. A separate minimax recursion
does not reuse either statistical endpoint. Deterministic generated DAGs cover
variable degrees, transpositions, exact cutoffs and partial expansion.

For partial nodes, tests compare both represented-only minimax and minimax
with a provisional extra D action. Their enclosing pairs are still estimates
of these artificial evaluated games. Uniform endpoints average only represented
actions, not the D action. The theorem does not repair selection bias or neural
error. An authoritative exact internal cutoff can contradict the heuristic
descendant-only game; the reference must stop at that same cutoff.

## Public API and compatibility

Relative to released main, only five public exports are added:
`StatisticalInput`, `StatisticalEstimate`, `StatisticalSource`,
`reduce_statistical`, and `recursive_estimates`.

Relative to the first unpublished candidate, no public symbol is added:

```python
# Before (unpublished)
to_parent: Callable[[NodeT, str, float], float] | None = None

# After
to_parent: Callable[[NodeT, str, StatisticalEstimate], StatisticalEstimate] | None = (
    None
)
reducer: Callable[
    [StatisticalInput, Iterable[StatisticalEstimate]], StatisticalEstimate
] = reduce_statistical
```

There is deliberately no scalar-callback compatibility shim for an unreleased
API. Positive affine consumers now construct a pair instead of returning one
scalar. The existing local reducer and its four default cases are unchanged.
No MIN class, reducer family, turn flag, public generic graph engine or new
protocol type is necessary.

The input's terminal flag is useful independently of exactness: terminals
cannot have represented children; exact nonterminals can. Unknown completeness
is explicit, not guessed. The result source prevents treating equal seeds as
independent targets or certified exactness. Retain these small types rather
than conflating facts with results or using a positional tuple without origin.
Finite scalar and ID validation are reused; small runtime type checks protect
public dataclass and callback boundaries. No game-specific validators are added.

All released evidence signatures, result types, exception identity, witness
tie-breaking, missing-observation behavior and immutable result mapping remain
unchanged. Extractors are still read-only functions on frozen inputs. The
shared fold may change their evaluation order; no callback side-effect order
is promised. The existing reachable and incremental suites remain in the
focused gate. Checkpoint schemas, search slots, value/proof semantics, prepared
evaluation, defaults and factory wiring have no diff against main.

## Cost, size and validation

Only explicitly importing `anemone.evidence` adds the statistical module and
its standard-library dependencies. `statistics` imports Fraction/Decimal,
random and numeric helpers; there is no new third-party dependency, GPU import,
network action, graph construction or policy activation. No lazy-import
framework is justified without measurement. The owner-run focused/FULL gate
now records a cold `-X importtime` trace; no measured latency is asserted here.

The shared fold introduces per-edge `(child_id, result)` tuples and a wrapper
generator into `best_reachable`. These are ephemeral; asymptotic work/storage
stay O(V+E)/O(V), but unchanged throughput is not yet demonstrated. Existing
incremental propagation does not use this batch fold. Standard-library exact
mean accumulation remains potentially more expensive than naive summation.
These are measurement questions, not grounds for claiming a speedup.

## Narrow follow-up after independent production review

The production architecture and default recurrence are retained. The immutable
result now rejects unequal endpoints for `EXACT_INPUT` and `DIRECT_SEED`.
Consumed coordinate conversions must return a result preserving the child's
source. No new public symbols, signatures or policy types are introduced.

The child iterator is local to the existing fold and sets a per-node boolean
only after normal exhaustion. The final drain still handles early-returning
reducers; checking the boolean additionally rejects swallowed validation errors.
There is no adjacency copy, duplicate traversal, persistent state or error list.
Focused regressions cover invalid source pairs, every source relabeling, invalid
transform output and swallowed missing/self/invalid child-reference errors.

Owner-run measurements now compare the exact main `best_reachable` module with
the candidate on identical inputs, checking score/witness equality and source
hashes. Both MAX and MIN use six alternating timed trials after warmup, with
allocation runs separate. The existing statistical/G34 diagnostics remain.
No new tests, static-analysis suites or measurements ran during this follow-up;
the 168-test pass remains evidence for `d3f975a` only.

The LOC report alongside the review patch separates physical added/deleted/net
lines from source-only logical lines (excluding blanks/comments/docstrings).
Production includes `src/`; tests include `tests/`; documentation includes
Markdown/RST; validation tooling includes the research Python runner and
diagnostic. Tooling's size is mainly the owner's required offline environment,
source-identity, build/test/report and historical-provenance workflow. It is
not imported by production. Morpion paths and G34 hashes occur only there and
in documentation, never in the evidence modules.

The complete diff against the pinned main is retained as `FULL.patch`. The
requested `PRODUCTION.patch` includes complete production source and exports;
`PUBLIC_API.patch` contains the new public module and exports; `REVISION.patch`
isolates production changes from the first candidate. Their hashes, LOC totals and exact
new commit/tree are recorded in the external review receipt, avoiding
self-referential commit hashes in tracked documentation.

Recommendation: this revision is structurally simpler and supports the
requested minimax mathematics with one default reducer. It is ready for
owner-run **focused revalidation first**, followed by FULL and separate
measurements/G34. The old focused pass applies only to its old source. No tests,
static-analysis suites, benchmarks or scientific diagnostics are executed by
this review. No downstream activation is recommended before those gates.
