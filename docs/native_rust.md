# First native Rust search

The independent native crate searches a layered graph with either a single-agent maximum
objective or fixed-perspective two-player minimax. It needs no Python, PyTorch, Coral or Chipiron. Rust **1.99+** is required;
native version **0.1.0 is unpublished** and is deliberately smaller than Python
Anemone 0.9.0. Existing Python packages and examples remain unchanged.

Keep the three compatible checkouts as siblings:

```text
workspace/
  valanga/rust/
  atomheart/rust/
  anemone/rust/
```

The commands below explicitly select the tested Rust **1.99.0** toolchain with
rustup. Check that it is already installed using `rustup toolchain list`; a shell
whose default is 1.98 will otherwise fail the crates' minimum-version check.
This per-command selection leaves the global default unchanged. If 1.99.0 is
absent, follow your environment's installation policy first: Cargo's `--offline`
flag does not prevent rustup from downloading a missing toolchain.

From the Anemone checkout, run the complete example:

```bash
cargo +1.99.0 run --manifest-path rust/Cargo.toml --example first_search
```

Add `--offline` when using a populated Cargo cache, as in R1 validation. Cargo may
download development dependencies otherwise; follow local environment policy.
The engine depends on native Valanga and pinned `rand_chacha`/`rand_core` for
recoverable independent random streams. Atomheart and `serde_json`
are development dependencies for the example/fixtures. A native consumer uses
`anemone` as the library name (`algorhino-anemone` is the package name).

```text
Exact fixture: explicit node openings (not Uniform)
opened root: action=A, value=9, certainty=Estimate
opened a: action=B, value=5, certainty=Estimate
opened b: action=B, value=6, certainty=Forced
Integer 2: 2 nodes, 2 action edges; shared terminal successor
  half -> node 1
  dec1 -> node 1
```

The exact example opens one named node at a time. Completing A removes an
optimistic estimate; completing B proves the better terminal reward. This is a
different fixture/profile from the existing Python tutorial. The shared Uniform
fixture separately tests its full-layer proposal, reversed branch-budget order,
terminal values and depth-dependent numerical scaling.

## Small architecture

```text
Valanga Game ──→ Atomheart rules
      │
      └───────→ Anemone Search
                  │ owns nodes, edges, identity map, layer cursor
                  │ advance(selection, budget)
                  ↓
              ordered evaluation tickets ──→ caller's evaluator
                  ↑                              │
                  └──── validated response ─────┘
                  │ all-parent backup
                  ↓
              recommendation / borrowed inspection
```

`Search::new` requests the root estimate unless the game is already terminal.
`pending_evaluation` returns owned tickets; `node(ticket.node()).state()` provides
a borrowed state for encoding. `apply` validates the complete response before
changing values. `evaluate_pending` is the native heuristic convenience driver
over that same protocol. The graph stays suspended while a batch is unresolved.

Use `Selection::Uniform` for whole-depth search; supply `Budget` with either
`TrimFromEnd` (Python branch-limit order) or `Complete` (atomic native admission).
`Selection::Node` explicitly opens a node. Interpret `Step::Finished` rather than
looping blindly when no eligible openings remain. Recommendation uses deterministic
best action; random recommenders are not included.

The graph owns append-only arenas and a persistent depth-qualified identity map.
All incoming edges support decreases and shared ancestors. Values and PV revisions
are updated by a depth-ordered dirty worklist. States do not need cloning, and
there are no per-node locks, reference-counted graph pointers or unsafe blocks.
Per-node vectors favor clarity in this first slice; no memory/speedup target has
yet been measured. Terminal outcomes are game data; an application's durability,
model fingerprints and scientific acceptance remain separate responsibilities.

Read [the exact contract](../specs/search-v1.md) and
[supported features/contributor map](../specs/parity.md) before extending it.
Nim/minimax, settled native recovery and Morpion 5T/5D are now available below.
Linoo and selective rollouts are described below. Bindings, neural inference and
production Bootstrap remain absent.

## Focused development

```bash
cargo +1.99.0 test --manifest-path rust/Cargo.toml --offline
cargo +1.99.0 clippy --manifest-path rust/Cargo.toml --offline --all-targets -- -D warnings
cargo +1.99.0 fmt --manifest-path rust/Cargo.toml --check
```

In a compatible prepared Python 3.14 environment:

```bash
python -m pytest -q -x --no-cov tests/test_native_conformance.py tests/test_native_nim.py
```

Verify which source/package Python imported; this test is not an installed-wheel
qualification. To test unpublished sibling Python source, explicitly set
`PYTHONPATH=src:../valanga/src:../atomheart/src` in that prepared environment. No
environment recreation, package installation or scientific execution is necessary.
The native tests include an independent full-recompute oracle over 24 small DAGs,
invalid/stale response and game-failure boundaries, parallel edges, capacity,
opening completeness, PV-only changes and deterministic in-memory continuation.

Cargo manifests/lockfiles live under `rust/`; Python's setuptools configuration and
release tags are unchanged. Versioned sibling paths support local coordinated work
without publishing intermediate releases. `publish = false` protects this milestone.
Future registry publication needs separately authorized dependency-ordered releases;
it is not part of building or reviewing R1.


## Two-player search

```bash
cargo +1.99.0 run --manifest-path rust/Cargo.toml --offline --example nim_search
```

This solves piles of 4, 5 and 7 for **both** starting players. Scores always mean
White's result (+1 win, -1 loss); Black therefore minimizes. `Objective::Minimax`
accepts explicit player/outcome mapping functions. Winner evidence travels with
values, so a proven winning move can finish a search before every sibling is
opened. A losing proof needs all actions and exact children. No score threshold
is treated as evidence. See [the complete example](../rust/examples/nim_search.rs)
and its small [game mapping](../rust/examples/support/nim.rs).

Nim's independent oracle is simple: a multiple of four loses under perfect play.
Several moves may be equally optimal in a losing position. The shared fixtures
compare those sets; native search consistently chooses its documented creation-ID
then action-order tie break. Python's additional path-length preference is not
silently imposed on native search.

Uniform uses the root objective's search priority. In the fixed White perspective,
it proposes higher estimates first for a White root and lower estimates first for
a Black root, retaining creation order on ties. `TrimFromEnd` reverses that proposal;
`Complete` keeps it. The shared Nim fixture tests both orders explicitly.

## Pause, save and continue

```bash
cargo +1.99.0 run --manifest-path rust/Cargo.toml --offline --example resume_search
```

The example snapshots settled Nim, restores into a fresh owner and compares each
subsequent expansion with uninterrupted search. For an application, call
`search.snapshot("your-evaluation-profile-v1")`, store the returned bytes, then use
`Search::restore(game, &bytes, RecoveryProfile { id, terminal_score, objective },
limits)`. The example keeps bytes in memory; storage and durable publication are
application responsibilities.

Capture refuses unresolved evaluations. Restore validates game/action identities,
transitions, values and proofs, and rejects incompatible codec/profile IDs. Old
handles are rejected; reacquire nodes through the restored root/find/inspection
API. Integer reduction, Nim and Morpion implement `StateCodec`; ordinary `Game` implementations
need no codec. Profile IDs identify your scoring/objective semantics and must change
when those semantics change. This native format does not read Python checkpoints.
Read the [format and validation contract](../specs/recovery-v1.md) before persisting
long-lived data.

Focused R2 checks are `cargo +1.99.0 test --manifest-path rust/Cargo.toml --offline --test
minimax --test recovery` and the Python `tests/test_native_nim.py` adapter. No neural
framework or Python installation is needed for either native example.

## Morpion: shared geometry, legal replay and recovery

```bash
cargo +1.99.0 run --manifest-path rust/Cargo.toml --offline --example morpion_search
```

The [example](../rust/examples/morpion_search.rs) opens two complete Uniform layers
for both 5T and 5D, retaining all 28 distinct root action edges. Canonical graph
sharing produces 61 nodes for 5T and 60 for 5D (root, four one-move states, then
56 or 55 two-move states). Without canonical sharing, the same layers contain
411 or 403 nodes. These are shallow enumeration counts, not solved-game results.
The evaluator estimates the number of played lines; terminal values use the final
line count. The printed recommendation is an estimate, not a certified record.

Morpion lives entirely in Atomheart. Its `CoordinateMode::Canonical` and
`ActionMode::Raw` are independent settings. A move remains in its parent's stored
coordinate frame. `transition_with_witness` supplies the rooted transformation into
the successor's canonical frame. The example's [small helper](../rust/examples/support/morpion.rs)
uses inverse mappings to replay its principal variation legally in the original
board coordinates. Every edge retains its action even when several edges share
the same child. For arbitrary interior starts, canonicalize the initial state too.
Use canonical/orbit reduction only with symmetry-invariant evaluation semantics.

The example also restores a settled snapshot into fresh graph handles and compares
three further node expansions with uninterrupted execution. The game codec records
full variant/point/line geometry, distinguishes coordinate/action modes and rebuilds
caches. It does not import historical Python checkpoints. Persistence remains the
application's responsibility.

```bash
cargo +1.99.0 test --manifest-path rust/Cargo.toml --offline --test morpion
```

These tests verify raw/canonical counts, all incoming-parent witnesses, both
variants and action modes, eight transformed interior starts, terminal roots,
PV transport and deterministic recovery. Atomheart's `specs/morpion-v1.md` owns
the shared game contract and its Python/Rust fixture. No change to generic graph,
evaluation, selection or propagation code was needed for this integration.


## Linoo and selective natural rollouts

```bash
cargo +1.99.0 run --manifest-path rust/Cargo.toml --offline --example morpion_b2
```

The [complete example](../rust/examples/morpion_b2.rs) performs six steps for each
Morpion variant with representative actions, alternating Linoo depths, all-child
initial expansion and one uniformly allocated natural continuation. It reports
selected depths and ranks, graph growth, path lengths, terminal scores, shared
nodes and complete original-coordinate record witnesses. Every witness is replayed
with Atomheart's independent reference rules. A settled snapshot after step three
must reproduce the next three steps, including random-stream positions.

Use the existing graph and evaluator driver:

```rust
use anemone::{DepthPolicy, Selection, RolloutConfig, RolloutBudget};
use anemone::randomness::RandomStreams;

// First answer the root's evaluation request, then configure a settled search.
search.configure_linoo(
    DepthPolicy::AlternatingByStep, RandomStreams::seeded([17; 32]),
)?;
let result = search.advance_rollouts(
    Selection::Linoo,
    RolloutConfig::default(),
    RolloutBudget { max_edges: 1024, max_new_nodes: Some(1024) },
    || false, // true requests resource interruption
)?;
// Feed result.step's ordered tickets to your evaluator, or use evaluate_pending.
// result.report contains an outcome for each allocated initial action.
```

`DepthPolicy` also offers `InverseDepth` and `OpenedCountDepthIndex`. Linoo uses
single-agent effective values, with direct/tree provenance in its latest report.
Use `advance(Selection::Linoo, budget)` when only initial expansion is wanted.
No neural framework or Python callback is required. The three seeded streams
separate selection, allocation and continuation. `RandomStream::tape` instead
accepts checked `Unit`/`Below` decisions for conformance tests.

`RolloutConfig::default()` describes the B2 search policy: `count=1`, no extra-step
horizon, traverse existing nodes, retain edge traces. Set `count` for several
continuations and `max_extra_steps=Some(n)` for a finite horizon. This native
convenience default is **not** a claim about Python's default rollout configuration.
Use resource limits on games without guaranteed finite play. Every accepted path
reports terminal, horizon, branch/node-budget, cancellation or optional collision
termination. Terminal values represent actual reached terminal states; a forced
backed-up value is not a terminal record. Endpoint estimates are captured before
final batch evaluation, and can be absent for newly created active nodes.

A refused complete initial batch changes neither graph nor selector/RNG state.
After admission, resource interruption retains the materialized prefix; answer its
evaluation tickets before the next step or snapshot. A game error or invalid draw
tape after admission is an error, not a retryable refusal: its prefix is finalized
and any pending evaluation remains accessible through `pending_evaluation`.

Snapshots preserve Linoo's policy, counter, last report and all three stream
positions. Per-call rollout configuration, resource callbacks and budgets remain
caller inputs; supply the same inputs to compare continuation. Restoring a partial
but settled step starts the next normal selection, not an unfinished rollout.
Profile IDs should identify the application's scoring and continuation semantics.
Read the [precise stochastic contract](../specs/stochastic-v1.md) for ordering,
numerical profiles and the limits of cross-language reproducibility.

The incremental frontier touches records visited by ordinary graph propagation.
Selection scans active depths, then binary-searches cached Zipf cumulative weights;
it does not rebuild a graph index or sort the population per decision. Sorted
per-depth vectors keep the implementation small but shift entries on updates;
wide-depth update cost is linear. Graph-wide work remains at initial configuration
and restoration. No large-graph speed or memory claim has been measured.

Focused checks add `--test stochastic` and `--lib` to native testing, and
`tests/test_native_r4_policies.py` to the prepared Python fixture checks. The current
Read the Docs native learning path links this page, contracts and parity inventory;
Rust API reference publication on docs.rs remains a later release decision.

## Change a model, then choose what to reevaluate

A new model does not retroactively change existing predictions:

```rust,ignore
let generation = search.set_evaluator_for_future()?;
// Existing direct values still carry their original generation.
if let Some(batch) = search.request_reevaluation(
    anemone::ReevaluationScope::RootChildren, 32,
)? {
    let scores = batch.tickets.iter().map(|ticket| {
        let node = search.node(ticket.node()).unwrap();
        my_model.predict(node.state())
    }).collect::<Vec<_>>();
    search.apply(batch.response(scores)?)?;
}
```

The request preserves current values until the whole ordered response is accepted.
The same operation supports explicitly selected nodes, PV, configured Linoo
frontier, structural leaves and all eligible nodes. Shared nodes are evaluated once
and changes propagate through every parent. Exact effective values are skipped.
The [dynamic contract](../specs/dynamic-evaluation-v1.md) explains ordering,
revision/generation checks, recovery and the differences from Python refresh.

The runnable conformance example uses actual engines. On the shared diamond,
raising shared X to 7 raises both A and B to 7; lowering X to 1 exposes Y=2 under
A and Z=3 under B, so the root recommendation changes from A to B. The Morpion
cases then demonstrate the same lifecycle with real geometry and Linoo:

```sh
cargo +1.99.0 run --manifest-path rust/Cargo.toml --offline --example dynamic_evaluation
```

## Read observations and supply batches

`node(handle)` borrows one checked node; `nodes()` streams the graph. Use
`child_edges(handle)` and `parent_edges(handle)` for local relationships, including
parallel edges. Direct predictions expose their own generation and revision;
backed-up/effective values and terminal/proven evidence are separate fields.

`pending_inputs()` borrows each ordered state with its ticket/depth. For an
external evaluator, borrow `pending_evaluation_ref()`, encode its ticket slice in
bounded chunks, accumulate ordered outputs and call `apply(batch.response(scores)?)`.
The ordinary `evaluate_pending` adapter uses the same protocol for native models.
[Learning interfaces v1](../specs/learning-interfaces-v1.md) defines memory bounds,
observation meanings and future Morpion scalar/entity input ownership.

## Learn, reevaluate and continue a Morpion search

Run the complete native learning example from the Anemone checkout:

```sh
cargo +1.99.0 run --release --manifest-path rust/Cargo.toml --offline --locked --example learning_morpion
```

It runs both 5T and 5D, writes its snapshots and legal records to the printed
temporary directory, and needs no Python or neural framework. To choose a new
output directory, append `-- /path/to/new-output`. Existing output files are
refused, not overwritten. Sibling Valanga/Atomheart checkouts and the installed
toolchain/cache described above are still required.

Start with `first_search` to see direct and backed-up values, then
`dynamic_evaluation` for the shared diamond, and finally `learning_morpion`.
The [example](../rust/examples/learning_morpion.rs) is the small application
driver; its [helper](../rust/examples/support/learning.rs) contains the learner,
feature recipe, record replay and application-owned model envelope.

Each interaction does the following through the actual native engine:

1. Select one parent with alternating Linoo, open its complete action inventory,
   and allocate one natural-terminal continuation. Continue through existing edges
   when encountered. Both edge and new-node budgets are 2,048; failure to reach a
   terminal position within these bounds fails this fixed educational example.
2. Predict newly created positions with the **current** model. Borrow the ordered
   ticket/state inputs in windows of 16 and apply one complete ordered response.
3. Replay the actual continuation, including a root prefix, in physical coordinates
   with Atomheart's independent reference dynamics. Retain the legal record
   separately from predictions and cached principal variations.
4. Sample at most eight nonterminal states along that actual continuation. The
   target is its achieved terminal move count minus that state's move count.
   Fit eight deterministic gradient steps to those remaining returns.
5. Advance the evaluator generation. This leaves every old prediction and the
   root value unchanged. Request at most 32 eligible Linoo frontier predictions
   from the new model; applying them updates all affected parents and priorities.

The model predicts `moves_so_far + dot(weights, features)`, with features
`[1, moves_so_far / 64, raw_legal_actions / 32]`. The initial weights are zero.
These are actual observed return labels, **not optimal-value labels**. The learner
reduces mean squared error on this tiny current sample; it does not establish
generalization, stronger search or compatibility with a Chipiron trained model.
There is no retained per-node feature cache or replay-buffer framework.

After four interactions, the example saves the current three weights, generation
and settled graph, reads the file into a fresh search, and runs two further
interactions on both searches. It checks identical selections, losses, predictions,
records and native snapshot bytes after each interaction. Restored handles have
a fresh epoch. The fixed ChaCha streams are native reproducibility controls;
equal Python seeds are not claimed to generate the same search.

Observed results for the supplied seed and profile:

| Observation | 5T | 5D |
|---|---:|---:|
| First sample MSE, before → after fitting | 373.0000 → 41.2819 | 1013.5000 → 179.6626 |
| First root effective score, before → after reevaluation | 31.0000 → 43.5950 | 52.0000 → 54.6734 |
| Graph after four interactions, nodes / edges | 236 / 236 | 248 / 248 |
| Saved graph + model envelope, bytes | 494,492 | 501,368 |
| Graph after two matched subsequent interactions | 362 / 366 | 347 / 351 |
| Best independently replayed achieved record over six interactions | 68 | 54 |

The root's estimate can exceed the best achieved record. Later bounded updates
may leave that root estimate unchanged because an unmodified branch still backs
up the same maximum. Neither observation is an improved certified record.
For example, the first 5T interaction achieves 31 moves while its post-refresh
root estimate is about 43.595. The JSON record contains only independently replayed
physical actions and their achieved count.

A separate causal control starts two searches from the same graph and random
streams, rotates supplied child estimates in one, and preserves the next sampled
depth/rank. The next selected parent changes from node 4 to node 1 in both variants.
These deliberately supplied scores are a test intervention, not fitted labels or
a claim that the learner's policy is better.

The example's versioned `LEARN01` envelope embeds the unchanged native snapshot
v2. It validates finite coefficients and matching model/graph generations; it
preserves old per-node prediction generations without storing every historical
model. It is not a content-authenticated model archive, portable Python checkpoint,
crash-durable publication protocol or Chipiron recovery replacement. Applications
own those choices and the mapping from model generations to scientific origins.

## Validation and next performance work

The local R9–R11 checks cover the following:

- Native regression suite: 62 passing tests, including minimax/proof semantics,
  controlled R8 traces, dynamic evaluation, independent DAG recomputation,
  malformed responses, snapshot compatibility and the learning example.
- Controlled Python/native dynamic traces: shared diamond and both Morpion
  variants, explicit ordered updates, old prediction origins, subsequent selection
  and each implementation's own settled continuation. Python lifecycle and
  conformance regressions also cover the optimized Python implementation.
- Native work counters: future-only activation performs zero graph recomputations;
  an unchanged single-node prediction with one parent recomputes exactly two
  nodes. Borrowed/local views and bounded output consumption have focused tests.
- All-target Clippy with warnings denied, Rust formatting, affected Python Ruff,
  and runnable release example checks. These are bounded validation probes, not
  a performance benchmark or production scientific qualification.

Useful focused commands:

```sh
cargo +1.99.0 test --manifest-path rust/Cargo.toml --offline --locked --test reevaluation --test learning_views --test learning_morpion
cargo +1.99.0 clippy --manifest-path rust/Cargo.toml --offline --locked --all-targets -- -D warnings
```

R12 should first measure **native learning/search overhead** using the existing
R5/R6 controlled-work methodology. Keep a fixed model, explicit selected node lists,
ordered prediction vectors and saved small 5T/5D graphs; compare future-only
activation, 1/32-node updates, local observation extraction, complete expansion
and settled recovery. Also run a separate ordinary seeded trajectory. Report graph
size, edges, actual updates, recomputed ancestors, frontier width, allocation
counts/bytes and phase time. Match work before comparing time; the tutorial's
achieved scores are not a benchmark target.

Start with three bounded questions: how much time is spent shifting/sorting the
current Linoo frontier vectors, scanning children during backup, and copying or
canonicalizing game states? Test unchanged, increasing, decreasing and equal-score
certainty updates on both a small wide shared DAG and ordinary Morpion. Borrowed
feature extraction should be measured separately from evaluator arithmetic and
atomic response storage. Capture cold restore and the first subsequent expansion
separately. Reuse existing profilers/counters and installed tools; do not introduce
a dependency or new index before a measured bottleneck warrants it.

The first R12 implementation, if justified, should remove one recurring allocation
or repeated scan through an existing interface. More complex incremental backup
or rank-index redesign belongs in a separate review. Acceptance requires unchanged
controlled decisions, draw consumption, proofs, all-parent propagation and restore
continuation, plus measured time/memory tradeoffs. There is no predetermined
speedup threshold and no R12 implementation in R9–R11.

## Readiness for a future Chipiron backend

This is now an independently usable native **learning/search prototype**: games,
selection, external ordered evaluation, bounded refresh, observations and settled
continuation work without Python. It is not yet a drop-in Chipiron Bootstrap
backend. The next consumer work needs explicit model/feature schemas (41-scalar
and entity-token profiles), evaluator/EMA provenance and queue ownership,
application checkpoint/model binding, and equivalent sampling and numerical
profiles. Those contracts need controlled fixtures before optional inference or
bindings are considered. Scientific training, promotion, orchestration and durable
record publication remain in the application; they do not belong in Anemone.

Python prepared-context installation, recursive frontier refresh ordering, neural
features, seeded RNG equivalence and historical checkpoint interchange remain
outside the demonstrated cross-language subset. R6/R7 Python production behavior
is unchanged. See the [parity inventory](../specs/parity.md) and
[dynamic contract](../specs/dynamic-evaluation-v1.md) for precise differences.
