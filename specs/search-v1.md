# Native search v1

Anemone owns graph, selection, evaluation application, backup and recommendation
semantics. Game contracts belong to
[Valanga](https://github.com/victorgabillon/valanga/blob/main/specs/game-core-v1.md);
integer rules belong to
[Atomheart](https://github.com/victorgabillon/atomheart/blob/main/specs/integer-reduction-v1.md).
This specification covers the supported native 0.1 subset. The Python baseline is
Anemone 0.9.0 at `67fc538e97e4cc6517f79ebf06adc9124eec8b50`.

## Graph and values

One search owns append-only typed node/edge arenas. External node handles bind a
graph instance; no deletion/reuse occurs. Capacity and depth arithmetic are checked
before graph mutation. Identity is `(depth, exact game key)` within one immutable
game instance. Distinct actions remain distinct edges even if they reach one child.
All incoming edges are retained, including parallel edges from the same parent.

States and complete legal-action sequences are materialized once per new node.
No state/action `Clone` bound exists. Inspection is borrowed; immutable state
identity is an assumption on the game implementation, not inferred from a hash.

Values have separate direct, child-backed and effective slots. The default
`Objective::Maximize` compares score,
then exactness. Tied children prefer lower creation ID, then smaller action under
`Ord` (lexical string order for shared string fixtures). A terminal node has a
game outcome and terminal value supplied by the explicit terminal-score function.
A maximizing nonterminal parent is forced only when all actions are opened and all
children are exact. Minimax proof rules are specified below. External predictions
can install estimates only.

With no opened children, effective value is direct. With incomplete opening, use
the semantically better of direct and child-backed value, preferring tree on ties.
With complete opening, use child-backed value even if lower. Direct predictions
are preserved with evaluator-generation provenance. Explicit patches cannot revoke
terminal/forced evidence. A PV follows child-backed best edges; it need not justify
an optimistic direct estimate at an incomplete node and is not an achieved result.

Updates reach every parent in descending depth, ascending ID within one depth.
Recompute from all current children; propagate value, certainty and PV changes.
Child PV revisions detect equal-valued path changes even when the parent's first
edge stays fixed. Dirty scheduling is incremental; there is no per-update complete
node-ID index. A full-recomputation oracle intentionally remains in tests.

## Selection is separate from admission

`Selection::Uniform` proposes every unopened action of every non-exact node in the
current depth layer. For `Maximize`, nodes are in ascending score order, with stable creation order
on ties; their actions use game enumeration order. The cursor advances one layer
after a successful opening. This matches the inspected Python Uniform proposal.

`Admission::TrimFromEnd` reverses the proposal and takes up to the remaining edge
budget, including reversal when the whole proposal fits. This matches Python
`TreeBranchLimit.respectful_opening_instructions`/`OpeningInstructions.pop_items`.
The limit counts action edges, not unique successor nodes. An ordinary partially
opened layer is **not automatically revisited** by Uniform on a later call.
`Selection::Node(handle)` is the explicit way to finish such a node.

`Admission::Complete` preserves proposal order and refuses before mutation when
the entire initial proposal cannot fit, including zero capacity. A refusal or
staged transition/capacity error preserves graph and selector cursor. Native
complete admission supports Uniform because selection is computed before commit.
Python no-priority composed Uniform supports the same complete admission through
its reversible depth cursor. R1 originally exposed a missing rollback capability;
the separate integration fix and shared refusal/retry fixture resolve that gap.
Complete admission remains distinct from ordinary trimming and ordering.

Zero ordinary budget returns `Budget`; a terminal root returns `TerminalRoot`,
and a forced nonterminal root returns `ExactRoot`. No eligible opening returns an
explicit finish reason. Python's low-level `step` can instead return an empty
iteration; exact-root stepping also has a different API boundary. No stochastic
policy or partial-rollout interruption contract is claimed.

## Evaluation protocol

Construction of a nonterminal root yields an unresolved request. `advance` stages
all fallible transitions, commits admitted topology in order, and yields tickets
for unique new nonterminal states, in creation order. While requests are pending,
further expansion, direct patches, recommendation and PV publication are refused.
Raw inspection may show unsettled topology/old parent values; callers must inspect
`pending_evaluation` before treating a graph as settled.

A ticket binds graph instance, node, prediction revision and evaluator generation.
The batch binds a one-use ID and exact ticket order/cardinality. All tickets and
finite scores are checked before any write. Missing, duplicate, reordered, foreign,
stale or nonfinite responses leave values and the pending batch unchanged, allowing
a corrected retry. `EvaluationBatch::response` also rejects short/long score lists.
Successful application settles backup before clearing the evaluation boundary.

`evaluate_pending` is a convenience adapter over precisely this protocol. It does
not implement a second evaluation/search path. `set_evaluator_for_future` preserves
existing predictions and provenance; unresolved tickets are reissued with a new
generation. `patch_estimates(generation, updates)` is explicit, validates the whole
patch first and propagates both increases and decreases. It does not expose a way
to forge exact outcomes or proofs. Model fingerprint/EMA admission remains a future
consumer contract, not something a generation counter proves.

No cancellation or checkpoint boundary is claimed while evaluation is pending.
Deterministic continuation supports pausing and answering an in-memory batch,
retrying a refused operation, and restoring a settled snapshot as specified below.

## Fixtures and numerical profiles

| Owned fixture | What it establishes |
|---|---|
| `fixtures/seven-exact.json` | Explicit root/A/B openings and exact scalar patches: 9 → 5 → 6, A → B → B |
| `fixtures/diamond.json` | Shared child increases/decreases update both parents and common root |
| `fixtures/parallel-edges.json` | Parallel action edges remain distinct through scalar and certainty changes |
| `fixtures/python-uniform.json` | Actual whole-layer/branch-limit edge order and current tutorial's numerical profile |

The exact fixtures are mathematical examples. Their Python adapter applies the
specified exact scalars through public `apply_node_value_updates`, after ordinary
inference; it does not pretend Python's direct evaluator omits scaling. The native
example uses those scalars directly and an explicit node policy, not Uniform.

The Python tutorial uses terminal values 1/0/6/4 (the exact example uses 3/2/6/4).
Its nonterminal values are `(1 / 0.99999999) ** depth * raw_score`. Consequently
the internal depth-one estimates are slightly above 9 and 5 even though the tutorial
prints one decimal. The shared tutorial profile compares these scores with absolute
tolerance `1e-14`, relative tolerance zero, on this tiny corpus. Topology, edge order,
recommendation and certainty are exact comparisons. This is not a universal model
tolerance, bitwise CPU-profile qualification or a promise about near-tie traces.
The native core never silently applies this scaling; the fixture adapter does.

Python adapter: `tests/test_native_conformance.py`. Native adapters:
`rust/tests/conformance.rs`, `rust/tests/search_contract.rs`; the independent
generated-DAG oracle is `rust/tests/recompute_oracle.rs`. The JSON schemas are
small fixture formats, not checkpoint or generic serialization APIs.

## R2 fixed-perspective minimax

`Objective::Minimax` maps game players to `Side::Max`/`Side::Min` and terminal
outcomes to `ProvenOutcome::Win(side)` or `Draw`. Scores stay in one fixed
perspective; no implicit negation occurs at transitions. A nonterminal chooses
children according to its own turn, including partial direct/tree comparison.
Proven outcomes are propagated separately from raw scores. Estimates cannot forge
proofs and patches still cannot revoke game-derived exact evidence.

A proven winning child for the player to move can establish a forced win before
all actions are opened. Loss/draw proofs require complete opening and all children
exact. Proven wins rank above any estimate; proven losses rank below any estimate.
Draw versus estimate compares against zero. Exact outcomes rank win/draw/loss first,
then raw fixed-perspective score for equal outcomes. These are Python's default
minimax proof/ordering semantics. Direct/tree ties select tree. Uniform sorts its
eligible layer by Python's root objective search key (descending scores for a
minimax Max root, ascending for a Min root); stable creation order resolves ties.
This differs from the single-agent `Maximize` priority. Complete admission and ordinary reverse
trimming retain their distinct orders.

Native child ties retain the R1 child-creation-ID, then action-`Ord` rule. Python
also uses favorable/unfavorable path length before its final tie break. Consequently
Nim conformance compares **optimal action sets** and membership of the recommendation,
not identical choices when multiple moves are equally good. Repeated native runs
must still select the same action and PV.

Anemone owns `fixtures/nim-minimax-v1.json` for search results; Atomheart separately
owns the game-rule fixture. The independent mathematical oracle loses exactly on
multiples of four. Shared search cases cover both starting players and 0–12 stones.
The same fixture specifies unequal-score Uniform proposal order for both starters,
including stable ties and the reversal performed by ordinary admission.
The Python adapter explicitly supplies terminal scores +1 for White wins and -1 for
Black wins. Existing Python Nim tests otherwise use a node-local terminal-score
fallback; that production convention remains unchanged. This named profile removes
an accidental scalar comparison without suppressing winner/proof comparisons.

See [native settled recovery](recovery-v1.md) for restored continuation. Python
proof retraction through external exact-evidence replacement, arbitrary multiplayer
payoffs, stochastic search and asynchronous mutation remain outside this subset.

## Explicit estimated-direct refresh (R16)

`request_reevaluation` and `patch_estimates` retain their existing policy: protect
all effective exact values. Their `*_with_policy` counterparts accept
`EstimatePolicy::RefreshEstimatedDirect` for the named Chipiron model-write contract.
This policy requires an estimated direct slot and protects an exact tree while
opening is incomplete, even if an estimate hides that tree. A complete exact tree
may receive a new direct estimate; tree/effective values, outcome and PV remain
proved. Direct Forced/Terminal values are never overwritten by model estimates.

Both policies share ordered tickets, whole-response validation, generation fencing
and all-parent propagation. Accepted equal scores advance direct prediction revision
and generation. Policy chooses a request population; settled recovery needs no new
core snapshot field because it already retains every value/provenance slot. Caller
population cursors, model contents and EMA observation ledgers remain external.

A minimal discriminator is IntegerReduction(2): direct9, complete tree1 Forced;
ordinary refresh skips it, explicit direct refresh writes direct−3 Estimate while
tree/effective remain1 Forced. `rust/examples/direct_refresh.rs` runs this case.
`rust/tests/reevaluation.rs` also covers shared parents and cold continuation;
`tests/test_native_direct_refresh_contract.py` uses actual Python Anemone and
Chipiron protection/blending, including hidden partial proofs and equal-score writes.
