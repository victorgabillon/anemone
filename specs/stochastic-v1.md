# Stochastic search v1

This specification names the shared single-agent Linoo and selective-rollout
behavior. Native graph, value, evidence and all-parent backup rules remain those
of [search v1](search-v1.md). Python implementations are independently maintained;
native API spelling need not mirror Python classes.

## Frontier and selection

Classify each node in this precedence: terminal; fully opened; exact effective
value; missing effective value; frontier. Thus a fully opened exact node contributes
to the opened count, while a terminal node never does. Only depths containing
frontier nodes are active. Their ordering is increasing absolute depth.

Effective maximum values follow the existing partial/complete backup rule. On a
partial node, a strictly better direct estimate wins; otherwise the tree child
wins, including numeric ties. Missing tree values fall back to direct values.
Selection records retain this provenance and the candidate value at decision time.
They are historical diagnostics, not recomputed descriptions after expansion.

Depth policies:

* `inverse_depth`: weight `1/(d+1)` for each active depth. Draw one unit only when
  more than one depth is active; otherwise select the sole depth without a draw.
* `opened_count_depth_index`: minimize `(opened_count(d)*(d+1), d)`. No depth draw.
* `alternating_by_step`: one-based accepted selection count, odd inverse, even
  opened-count. Refusal does not advance this count or replace the last report.

Within the selected depth, order by decreasing finite numeric candidate priority,
then increasing stable node creation ID. Draw one unit **even for a singleton**;
rank `r` has weight `1/r`. Choose the first rank/depth whose cumulative weight is
strictly greater than `unit * total`; use the last entry for rounding residue.
No tie shuffle or forced-value tie priority is introduced.

The named binary64 profile matches Python 3.14: total weights use compensated
positive summation; cumulative selection thresholds use sequential ordinary
addition. These are deliberately distinct. Four equal-priority candidates with
unit `0.48` select rank two. See the [CPython sum implementation](https://github.com/python/cpython/blob/v3.14.0/Python/bltinmodule.c#L2561)
and the shared boundary fixture. Native scores normalize negative zero and reject
nonfinite values. Changing the numerical profile requires explicit conformance
review; no cross-CPU fast-math profile is implied.

Native maintenance updates changed records during ordinary propagation, including
opening-completeness changes with unchanged values. Configuration and restore
rebuild once. Selection is O(D + log Fd), with D active depths and Fd candidates at
the selected depth. Sorted vectors avoid repeated sorting, heap reconstruction and
global node indexing. Updating one depth costs O(Fd) shifts; this deliberate simple
implementation is not an order-statistic tree or a claimed million-node optimum.
Harmonic thresholds/totals are cached up to the maximum observed depth width.

## Initial admission and allocation

Initial expansion is ALL_CHILDREN: every currently unopened legal action of the
selected parents, in proposal/game order. Complete edge admission is atomic.
The native selective node budget follows Python's conservative initial admission:
reserve capacity for one potential new node per action, even if some successors
will be shared. After admission, charge actual node creations and distinct edges.
Fallible initial transitions are staged before any graph, cursor or RNG mutation.
The resource callback is observed once before admission and before each subsequent
nonterminal continuation decision; exact callback counts are not a Python API.

Every parent contributing actual initial edges receives allocation. Candidates are
those distinct edges in initial order, including different actions reaching one
successor. Empty parents receive no allocation report. Allocate all parents before
executing any continuation. Allocation of `k` means `min(k,n)` candidates without
replacement, then uniformly shuffle their execution order in the same stream.
Zero count and empty populations consume no decisions; a singleton consumes an
integer draw with bound one. Python's actual ordered `sample`/`shuffle` decisions
are represented explicitly:

1. `setsize = 21`, plus the smallest power of four at least `3*k` if `k > 5`.
2. If `n <= setsize`, use an ordered pool: draw `j < n-i`, select pool[j], and
   replace it with pool[n-i-1]. Otherwise draw `j < n` until k distinct indices
   have been accepted in order (rejections still consume a decision).
3. Shuffle selected indices backwards, drawing `j < i+1` and swapping at each i.

Raw actions, symmetry-orbit representatives and distinct edges to a shared node
are different populations. Uniform representative selection does not imply
uniform raw-action selection. Neither allocation nor graph sharing silently
collapses parallel edges. Morpion's selected action mode remains an Atomheart
game/codec setting.

## Continuation and stopping

Native B2 convenience configuration is alternating Linoo, complete ALL_CHILDREN,
one continuation per parent, `random_legal_prefer_openable`, no horizon and no
collision stop. General counts and finite horizons remain supported.

At each path endpoint:

1. An actual terminal state ends the path, including an initially terminal child.
2. A reached finite extra-step horizon ends the path (zero is supported).
3. Optional initial-existing-node stopping applies before a decision.
4. Resource cancellation precedes exhausted node capacity. Both stop before drawing,
   even when the remaining path could traverse only existing edges.
5. Choose uniformly among unopened legal action ordinals; if none, uniformly among
   all opened legal actions, in the same game order. A singleton consumes a draw.
6. Existing-edge traversal charges a path decision but no new edge/node. An
   unopened action then checks edge capacity: branch exhaustion consumes that
   already-made choice. A new transposition edge charges an edge, not a node.
7. Optional collision stopping applies to newly created edges reaching an existing
   child, even a terminal one; it does not stop ordinary existing-edge traversal.

Natural termination means absence of an artificial horizon, not permission for an
unbounded application run. Callers must bound resources when play may be infinite.

Every allocated action receives an outcome on normal completion or resource stop,
including zero-extra-step, initially terminal and interrupted paths. Reports retain
the endpoint, reason, extra decisions, new edges/traversals, optional path edges,
actual terminal value, and pre-evaluation endpoint effective value (possibly absent).
Forced evidence is not an actual terminal endpoint. Optional trace retention does
not affect choices or graph mutation.

After all paths, evaluate every newly created unresolved node once, then propagate
through every incoming parent and every touched parent, including transposition-only
openings. Direct estimates, backed-up values and terminal returns stay separate.
The driver yields the existing ordered evaluation tickets; no evaluator or neural
framework is embedded in rollout execution.

Initial refusal permits identical retry and consumes no selection state. Accepted
resource interruption retains its prefix and reports all allocations. Invalid game
transitions or malformed/exhausted test tapes after admission return an error;
the accepted prefix remains settleable through `pending_evaluation`. Such errors
are not transactional initial refusals and return no successful rollout report.

## Reproducibility and recovery

The three decision streams are independent: selection, allocation and continuation.
`RandomStreams::seeded` uses pinned `rand_chacha` 0.3.1 ChaCha8, one 32-byte seed and
stream identifiers 0,1,2. A unit is the high 53 bits of the next u64 divided by
2^53. An integer bound n uses rejection from `bit_length(n)` high bits of successive
u64 words. This is unbiased and consumes one *logical* decision even when it needs
several generator words. These details are scientific reproducibility contracts,
not an application security interface.

| Claim | Supported meaning |
|---|---|
| Same supplied decisions | Same ordered populations/profile yield the same selected depth, rank, allocated actions and continuation actions |
| Native cold continuation | Same settled snapshot, game/profile and future inputs reproduce topology, values, evidence, selection reports and all three stream positions |
| Different generators | Intended depth/Zipf/uniform distributions agree; equal finite trajectories are not required |
| Equal Python/Rust seed | **Unsupported**; Python Random and native ChaCha8 are different streams |

The fixture `python-r4-policies.json` records actual Python policies and typed
`Unit(x)` / `Below { bound, value }` decisions. The native tape rejects exhausted,
wrong-kind or wrong-bound decisions, making population mismatches observable.
Python's fixture adapter includes an explicit boundary draw, not only seeded draws.
Independent native scan/sort tests exercise population additions, decreases, depth
changes, provenance, all exclusion classes and unchanged updates. Native graph
tests separately exercise all-parent backup, refusal and several restored steps.

The native wire version 2 extends [settled recovery](recovery-v1.md) with Linoo
state and RNG profiles/positions. It reads nonstochastic version 1 for the existing
native reference examples. It does not import historical Python checkpoints.
Derived frontier indexes rebuild once; public handles receive a fresh epoch.
Unresolved evaluation batches cannot be snapshotted. A settled interrupted step
resumes at the next selection, without a pending-rollout journal. Per-call options,
limits and callbacks must be supplied again by the caller.

The Morpion demonstration uses native numeric action ordering and canonical stored
frames. Python's representative string order and its stored frames differ. It
demonstrates the B2 search policy and legal native continuation, not a claim of
identical Python Morpion trajectories. Shared exact traces require an explicit
common population/order/frame adapter before comparing supplied draws end to end.

R8 supplies the missing explicit representative-order/frame adapter for a bounded
Morpion corpus: see [controlled search v1](controlled-search-v1.md). It checks
full paired traces with existing typed decisions; ordinary seeded trajectories,
raw action mode and default Python ordering retain their existing contracts.
