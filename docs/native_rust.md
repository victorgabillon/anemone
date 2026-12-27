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
The engine's only normal dependency is native Valanga. Atomheart and `serde_json`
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
Nim/minimax and settled native recovery are now available below. Native Morpion
remains future work, beginning with exhaustive geometry and symmetry-action tests.
Bindings, neural inference, stochastic selectors and production Bootstrap are absent.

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
API. Both reference games implement `StateCodec`; ordinary `Game` implementations
need no codec. Profile IDs identify your scoring/objective semantics and must change
when those semantics change. This native format does not read Python checkpoints.
Read the [format and validation contract](../specs/recovery-v1.md) before persisting
long-lived data.

Focused R2 checks are `cargo +1.99.0 test --manifest-path rust/Cargo.toml --offline --test
minimax --test recovery` and the Python `tests/test_native_nim.py` adapter. No neural
framework or Python installation is needed for either native example.
