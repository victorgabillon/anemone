# Controlled search equivalence v1 (R8)

This explicit **test/example profile** compares the two real engines. It adds no
production mode, runtime dependency, cache, shared RNG or default-policy change.

## Existing precedent and ownership

Chipiron's `tests/integration_test/test_universal_behavior.py` compares Python-chess
and Shakmaty through sorted UCI moves. Player construction forwards the explicit
`universal_behavior` flag to `sort_legal_moves`; both Atomheart boards sort semantic
UCI strings rather than their different move keys. The integration test checks
ordered moves, successors, recommendation and evaluation. This is a useful ordering
seam, not a proof of every draw/history rule or a portable random generator.

R8 reuses that principle and R4's existing `unit` / `below {bound,value}` tapes.
Atomheart owns actual rules, geometry, rooted transforms, action orbits and codecs
([Morpion contract](https://github.com/victorgabillon/atomheart/blob/e236f4b9b3d0a77ad03910a14d1a386b1ec29fc9/specs/morpion-v1.md)).
Anemone's small source-only adapters compose those operations for observations;
there is no third search implementation. No Valanga extension is needed.

## Compatibility classes

| Class | Guarantee in this profile |
|---|---|
| A — exact behavior | Ordered legal populations, depth-qualified full identities, node creation order, per-parent child/incoming-parent order, transposition relationships, selected depth/parent/rank, initial actions, allocation, continuation choices, ordered prediction inputs, opening/evidence flags, three tape cursors and complete settled topology |
| B — numerical | Finite binary64 scores/priorities use absolute tolerance `1e-12`, zero relative tolerance. Supplied predictions are line counts with the existing Python depth scaling `(1/0.99999999)^depth`; independent binary64 power/multiplication can round differently. Counts, coordinates, action tuples and flags are exact. No fast-math or cross-CPU bit-identity promise. R4's separate compensated-total/sequential-threshold boundary cases remain normative. |
| C — mathematical | Equivalent rooted frames, terminal zero-action completeness despite Python's raw flag, and equal-valued optimal PVs. Every cached PV is legally optimal; unique optimal PVs are compared exactly. Optimal action sets are compared at ties. A cached PV is not an achieved rollout return or justification for an optimistic direct estimate. |
| D — outside this profile | Equal seeded Python/ChaCha trajectories, a common historical checkpoint format, arbitrary coordinate-sensitive evaluators, custom comparator semantics, minimax Linoo, concurrent/asynchronous search, neural inference, Bootstrap/B3 and dynamic evaluator replacement. R9 should address the last item separately. |

## Morpion vocabulary and order

Actions are integer `[direction, start_x, start_y, missing_index]`, in Atomheart's
existing direction order and endpoint normalization. Raw actions remain distinct;
quotienting them into stabilizer orbits is explicit. No repr/debug/hash iteration
order, memory address or engine node ID is a shared identity.

For the reachable fixed Greek cross, compare the full sorted played-line endpoint
list **and points**, with the variant in the case and depth in every graph key.
For canonical coordinates, choose the lexicographically minimum `(lines, points)`
over all eight *rooted* D4 transforms around `(-1/2,-1/2)`. Keep all transforms
attaining that minimum. Map an action through all those transforms and take its
minimum tuple: this identifies its canonical-parent stabilizer orbit. Sort these
representative keys numerically. A raw-coordinate profile must retain every action
instead of collapsing orbit keys; R8's end-to-end Morpion runner uses representatives
and canonical identities, not an alleged raw/canonical graph equivalence.

Python may retain a different stored frame; Rust stores canonical successors. The
adapters compare semantic keys and transport actual rollout actions back through
rooted frame witnesses for legal replay. Witness records in the shared transcript
use successive canonical-parent frames. The original-coordinate physical records
are validated independently and need not be identical under a stabilizer.
Both variants and all eight symmetries also check raw legal actions against the
independent reference enumeration. Handcrafted/sparse/nonstandard-root identities
are not established by this reachable-position corpus.

## Decisions and supplied predictions

For example, two engines can have moves `[A,B]` and `[B,A]`. The same integer draw
`below(2)=0` chooses different actions. Stable ordering fixes that ambiguity, but
identical seeds still differ because Python Random and native ChaCha8 have different
streams and sampling implementations. R4 logical tapes solve the required problem:
check the draw kind, population order, bound, consumption and selected action.

Selection, allocation and continuation have independent tapes. Allocation is one
uniformly sampled initial edge per parent, followed by random legal continuation
preferring openable actions, with no artificial rollout horizon or collision stop.
All initial openings are complete; the bounded fixtures remain well below their
explicit edge/node caps. Parallel actions are never merged merely because their
child is shared. Deterministic supplied predictions isolate search from inference;
all newly requested nonterminal predictions retain order and terminal values remain
separate. Existing estimate patches test increases/decreases, frontier changes and
all-parent backup, including shared children. Evaluator generations remain fixed;
new generation/stale-response conformance belongs to R9 and existing native protocol
tests, not a claim about a new Python inference bridge.

## Tests, fixtures and diagnostics

`controlled-morpion-v1.json` contains four three-step Morpion cases: nonzero typed
decisions and early patches in both variants, then commuting/shared-position cases
with all-parent patches. The small table-game case retains parallel edges and two
existing-edge traversals, one continuation per parent, natural terminal stopping.
Integer Reduction uses the real rules to populate the existing Python declarative
game adapter and the actual native game; its three complete layers keep `2` at
multiple depths and parallel actions to `1`. Nim uses actual games, both starters,
White-perspective minimax and a stable explicit expansion schedule. The independent
`n % 4` oracle checks final winners; existing shared Nim fixtures check optimal sets
and incomplete winning versus complete losing proofs.

Ordinary Python and native tests consume the same compact expectations.
Native CI also runs both full paired commands below on changes to either engine. The 64-bit FNV-1a
graph guard is only a regression checksum of canonical JSON arrays of geometry,
ordered topology, legal actions, certainty/source, optimal sets and unique PVs. It
is neither state identity, authentication nor a substitute for full comparison.
Integer identities are compared exactly, including values above 2^53.
Floating scores are deliberately absent from that checksum. The runnable paired
comparison checks **all fields** at every settled step and patch, including scores;
it does not rely on checksum equality. Full large graph goldens are not retained.

The comparator identifies the first differing case/step/field, expected and observed
values. Negative controls perturb real populations, initial order, tape consumption,
prediction order, topology, scalar values, certainty, completeness and PVs while
leaving the final root score unchanged. Malformed/exhausted/wrong-bound/wrong-kind
tapes fail explicitly. Run the full paired command to expand a compact fixture
checksum failure into the actual first field difference.

## Settled recovery and limits

Each Morpion case restores after its first settled step and checks two subsequent
steps, patches and all three decision positions. Rust uses its own snapshot,
validates byte-equivalent roundtrip and allocates a fresh handle epoch. Python uses
its typed checkpoint, real Atomheart codec and zero-capacity lazy state cache.
Controlled decisions are **external test inputs**: the Python harness retains its
three tape cursors separately and reattaches future inputs after restore. It does
not claim that a Python Random checkpoint contains a native tape/ChaCha state.
Ordinary seeded RNG/refusal/continuation contracts remain covered by their existing
checkpoint and complete-admission fixtures. Mid-selection tape refusal and partially
consumed rollout recovery are not added by this settled-boundary profile.

## Reproduce without installations

From the Anemone source checkout, using existing Rust 1.99 and Python 3.14:

```sh
cargo +1.99.0 build --manifest-path rust/Cargo.toml --locked --offline --example controlled_search
PYTHONPATH=src:../atomheart/src:../valanga/src /path/to/python3.14 -B -m tests.test_controlled_search --native rust/target/debug/examples/controlled_search
```

The native executable also accepts a fixture path and emits JSON independently:

```sh
rust/target/debug/examples/controlled_search specs/fixtures/controlled-morpion-v1.json
```

The command never installs tools or compiles implicitly. For a fast local check,
run one `test_controlled_morpion` case; ordinary test discovery and `cargo test`
already include the fixture adapters. Run the broader paired command when its inputs
change. There is no mandatory performance benchmark or new qualification workflow.
R6/R7 production files and ordinary game ordering/RNG implementations are untouched.

## Dynamic evaluation

Run the [evaluator lifecycle](dynamic-evaluation-v1.md) comparison in the same
environment. It covers replacement, ordered refresh, subsequent selection,
shared ancestors and settled recovery.

```sh
cargo +1.99.0 build --manifest-path rust/Cargo.toml --locked --offline --example dynamic_evaluation
PYTHONPATH=src:../atomheart/src:../valanga/src /path/to/python3.14 -B -m tests.test_dynamic_evaluation --native rust/target/debug/examples/dynamic_evaluation
```

Local sibling sources above and CI's release-pinned Python dependencies can differ.
State which inputs ran. A score tolerance can never excuse a different decision.

## Permanent engineering guard

Both paired commands execute live Python and native transcripts, then compare an
actual Python cold-restored continuation. Native cold continuation is exercised by
`rust/tests/controlled_search.rs` and `rust/tests/dynamic_evaluation.rs` in the same
native lane. Four negative controls mutate real decision, evaluator-input,
certainty and restored-choice observations while retaining the final root score.
Each must report its exact first divergent path. These are engineering guards for
this existing controlled profile, not new symmetry or numerical claims.

The native CI lane runs for either implementation's changes and retains import
origins, distinct dependency source pins, native binary hashes and comparison
output. Existing Python CI retains installed-package checks. Optional neural and
learning qualification belongs to Chipiron's authenticated consumer lane.
