# First native Rust search

The independent native crate searches a layered graph with a single-agent maximum
objective. It needs no Python, PyTorch, Coral or Chipiron. Rust **1.99+** is required;
native version **0.1.0 is unpublished** and is deliberately smaller than Python
Anemone 0.9.0. Existing Python packages and examples remain unchanged.

Keep the three compatible checkouts as siblings:

```text
workspace/
  valanga/rust/
  atomheart/rust/
  anemone/rust/
```

From the Anemone checkout, one ordinary Cargo command runs the complete example:

```bash
cargo run --manifest-path rust/Cargo.toml --example first_search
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
R2 should add Nim/minimax and settled native recovery. Native Morpion can follow
the stabilized game contract, with exhaustive geometry and symmetry-action tests.
Bindings, neural inference, stochastic selectors and production Bootstrap are absent.

## Focused development

```bash
cargo test --manifest-path rust/Cargo.toml --offline
cargo clippy --manifest-path rust/Cargo.toml --offline --all-targets -- -D warnings
cargo fmt --manifest-path rust/Cargo.toml --check
```

In a compatible prepared Python 3.14 environment:

```bash
python -m pytest -q -x --no-cov tests/test_native_conformance.py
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
