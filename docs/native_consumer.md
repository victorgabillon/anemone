# Native search with a Python model owner

For the subsequent explicit refresh policy, bridge hardening and actual Transformer
search, see the [R16–R17 interop review](native_interop.md) and
[current Chipiron shadow review](native_readiness.md). The measurements below
retain their original R14–R15 scope.

R14–R15 provides a working, optional Morpion consumer: Rust owns search; Python
owns real Chipiron linear/MLP models. Both a persistent process and a small PyO3
extension call **the same native search owner**. Neither native library nor the
published Python package acquires a neural dependency.

The recommendation is to retain this as a source example and experimental leaf
binding. The measured native advantage is substantial; the binding's additional
Growth benefit is modest. Production Chipiron adoption, EMA integration and package
publication remain separate decisions. The independently releasable Python 0.9.1
candidate is unchanged.

The native CI job also builds the optional bridge and runs
`python -I bindings/python/smoke.py PATH_TO_EXTENSION`. This boundary check uses
only the standard library: no Torch, NumPy, Chipiron or Python Anemone installation.
It covers owned buffers, invalid replies, generation replacement and cold continuation;
the actual-model evidence below remains a separate focused local check.

## Run it

From the Anemone checkout, use sibling Valanga/Atomheart Rust checkouts and the
compatible Chipiron/Coral source profile in the [neural guide](native_neural.md).
`NEURAL_PYTHON` must identify an **already installed** CPU Torch interpreter.
There is no implicit installation, model download, training or historical run access.

```sh
export PYTHONPATH=src:../chipiron/src:../coral/src:../atomheart/src:../valanga/src
cargo +1.99.0 build --manifest-path rust/Cargo.toml --offline --locked --release --example consumer_process
"$NEURAL_PYTHON" -B -m examples.native_consumer.run --variant 5T --model mlp41
```

This runs genuine neural-guided Linoo search, replaces the evaluator, refreshes up
to 32 estimates and verifies two subsequent expansions against cold continuation.
The weights are deterministic test weights of the actual model classes, **not a
trained or promoted model**. `--model linear|mlp20|mlp41`, `--variant 5T|5D` and
`--mode scalar|batch` select the supported recipes.

The optional Linux/CPython extension uses cached PyO3 0.30.1. It needs no Maturin,
Rust NumPy crate or environment installation:

```sh
PYO3_PYTHON="$NEURAL_PYTHON" cargo +1.99.0 build --manifest-path bindings/python/Cargo.toml --offline --locked --release
"$NEURAL_PYTHON" -B -m examples.native_consumer.run --extension bindings/python/target/release/libanemone_native_consumer.so
ANEMONE_NATIVE_EXTENSION=bindings/python/target/release/libanemone_native_consumer.so "$NEURAL_PYTHON" -B -m pytest -q -x --no-cov tests/test_native_consumer_bridge.py tests/test_native_consumer_contract.py
```

Always name the actual application interpreter in `PYO3_PYTHON`. The bridge build
requires it and records its major/minor ABI; importing under a different Python
ABI refuses before constructing a search. `BOOTSTRAP_CONTRACT=2` identifies the
bounded application observation/binding contract. A native seed is configured with
`{"seed": 917}`; explicit shared decision tapes remain a separate mode. Snapshot
restoration resumes stored streams and never reapplies a fresh constructor seed.
The application-only `replace_inputs` binding can change a supported model input
layout without changing existing graph values; rejected schemas/token bounds leave
the previous binding and pending request usable.

An unavailable offline dependency is a setup limitation; these commands do not
silently install it. This is a source-checkout example, not a distributable wheel
or a promised stable public binding API.

## Ownership and the numerical contract

```text
Python orchestration / model owner
  EvaluatorBank: ordered schema + weights + CPU numerical recipe
  bounded disposable prediction cache; actual Torch forward
       ^ contiguous owned float32 rows, ordered node/depth metadata
       |             coarse request / response
       v float32 scores + opaque request token
Optional Session owner (same code for process and PyO3)
  first-discovery frames, feature recipe, generation fencing, depth scaling
       |
Native Anemone                         Native Atomheart
  graph / selection / rollouts --------> transitions / legal actions
  all-parent backup / snapshot          canonical identities / codecs
```

The contract is deliberately concrete:

- **Identity is not an evaluation frame.** Graph merging uses canonical geometry
  and depth. Features use the first discovered physical frame, including an
  explicitly supplied asymmetric root. One symmetry byte per node is derived
  from ordered first-parent witnesses; later parents cannot replace it. The root
  witness is retained in the consumer snapshot. No feature tensor is cached per node.
- Inputs follow the exact ordered 20-core or 41-feature schema from
  [feature compatibility v1](../specs/morpion-features-v1.md), with binary32 values
  in contiguous row-major order. Evaluation-only support includes actual linear41,
  MLP20 and MLP41 factories. Terminal outcomes bypass inference.
- A consumer identity includes loaded weights, resolved model arguments and target
  transform, ordered feature names, first-frame convention, CPU/device/dtype and
  the existing Torch execution profile. It also explicitly records **1D scalar
  forward versus 2D original-order chunks, chunk size and padding policy**.
  This is a separate consumer identity, not a replacement for Chipiron provenance.
  The supported numerical evidence is same-machine CPU execution. The inherited
  Torch profile is not a hardware/ISA fingerprint; cross-machine bitwise continuation
  requires an application-supplied compatibility policy and is not certified here.
- Model output is already denormalized. Anemone's existing nonterminal depth factor
  `(1 / 0.99999999) ** depth` is applied once, in binary64, before backup. No EMA
  operation belongs in this boundary.
- Every ordered response retains the original native typed evaluation batch.
  Tokens include a caller-generated session namespace, fresh graph epoch, batch
  and evaluator generation. Wrong tokens, counts, nonfinite values, invalid dtype
  or strided prediction buffers refuse without applying a partial update. Retry
  uses the still-pending batch. Replacing weights requires explicit search replacement;
  old tickets refuse even when replacement weights have identical contents.
- Snapshot restore requires the expected model/numerical identity, validates the
  native graph and allocates a fresh public epoch. Cached predictions are disposable.
  Old population handles refuse; callers must capture a new population. Restore
  is staged before replacing the old owner. Unresolved evaluations cannot be saved.

The optional class has one graph owner. PyO3 serializes mutation and permits safe
owner transfer between threads, as checked by the R16 bridge tests. It
copies a bounded Rust feature vector once into an owned Python `bytearray`; NumPy
and Torch view that storage. Scores use PyO3's safe buffer copy, then native atomic
application. No Python callback occurs per node, no graph borrow crosses the
boundary, and no handwritten unsafe code is required. The core Cargo manifest
has no PyO3, Python, Torch or neural-framework dependency.

The default bounds are 4,096 request rows, 10,000 nodes/30,000 edges and 16 MiB
snapshots/messages. R20 adds explicit graph/snapshot opt-ins and a bounded binary
envelope; see the [current limits and measured costs](native_readiness.md).
The JSON-lines reference transport retains its 16 MiB message bound. A maximum 41-feature buffer is 656 KiB, temporarily
present as both the Rust vector and Python-owned copy. Optional memoization is
limited by row count and a conservative 8 MiB payload accounting budget; Python
object overhead is additional. The default runnable search has no prediction cache.

## Compatibility with existing Chipiron

Read-only review used Chipiron `a76f644`; fetched `bd463c6` has identical production
sources. Coral was `c5a9d45`, Atomheart `4542e27`, Valanga `957f9c0`.

The existing evaluator input key preserves the full physical state payload;
canonical graph identity must not replace it. Current `prediction_ema.py` derives
inference identity from weights, model arguments and the Torch profile. The profile
does not encode batch shape/padding. `reevaluation_prediction_cache.py` authenticates
observation/node entries with state payload and depth and stores raw direct output
before EMA/backup. `prediction_origin_tracking.py` protects generation/predecessor
and inference identity: repeated observations do not advance EMA counts. Identical
weights repacked into another artifact are still the same inference observation.

Therefore production scalar inference remains the compatibility baseline. Moving
to batching must neither reuse scalar-cache claims silently nor count a numerical
profile change as a new scientific EMA observation. No production cache, EMA,
Bootstrap, B3, Chipiron or Coral code changes in this proposal.

The experimental cache keys **full original chunk contents, row position and
consumer identity**. A partial hit recomputes the original chunk and verifies
retained values bitwise; it does not compact only missing rows. This preserves the
numerical context through eviction and cold cache recovery. Small windows remain
small; evaluation never crosses dependent search decisions.

Existing chess bindings reinforce this ownership choice: Atomheart's Python Rust
board wrapper caches bitboards to reduce crossings but retains history, repetition
and draw policy in Python. Its UCI ordering is explicitly controlled only in
specific paths. This bridge instead keeps the complete search graph native and
shares coarse buffers; it does not attempt to reuse chess-specific ownership or
assume backend iteration orders coincide.

## Measured equivalent work

Bounded CPU measurements on 2026-12-28 used Rust 1.99.0 release, Python 3.14.10,
Torch 2.16.0+cpu, NumPy 2.5.5, affinity CPU 11 and one Torch intra/inter-op thread.
The recorded Torch profile was `existing` (`deterministic=false`); these small
CPU kernels were repeatable in the observed runs, not qualified under Chipiron
strict recomputation policy. Each profile used three repeats of three actual Growth decisions, a 32-position
refresh, a 16-position follow-up and two further expansions. The first repeat
cold-restored before those expansions. Models were constructed outside timing.

All four paths replay the same logical decision tape. Full graph/value comparisons
and independent geometry oracles are outside timed search; the Python matched
ordering adapter uses existing game transformations. Native and Python graph,
parent ordering, decisions and values agree within each inference profile (exact
structure, binary64 score tolerance `1e-12`). Scalar versus batch topology/decisions
also agree on these cases, although scores differ by up to `5.83e-11`.

| Three-decision Growth, median | 5T | 5D |
|---|---:|---:|
| Python + scalar Torch | 511.2 ms | 423.4 ms |
| Python + batched Torch | 513.9 ms | 395.9 ms |
| Rust/PyO3 + scalar Torch | 66.6 ms | 54.9 ms |
| Rust/PyO3 + batched Torch | 61.9 ms | 49.5 ms |
| Python batching / Rust batching | **8.30×** | **8.00×** |

5T batched Growth varied 493.2–522.0 ms in Python and 58.25–62.40 ms with PyO3.
The separate process comparison measured 62.66 ms Rust batching (60.78–64.58 ms).
PyO3's median Growth benefit is only **1.2%**, smaller than the observed variation;
this does not establish a meaningful Growth speedup over the process transport.
Earlier repeats were tighter; no frequency/load cause was measured, and the final
receipt retains the variability rather than selecting the best run.

A stronger **whole-request batching, zero-cache** control used the same decisions
and three repeats, with no batching across search steps. Python/Rust medians were
491.1/58.2 ms for 5T (8.44×) and 404.3/49.3 ms for 5D (8.19×). Removing chunk/cache
overhead therefore does not explain the native advantage. These remain small
matched workloads, not end-to-end scientific-bootstrap promises.

| 5T batched Growth component, median | Python | Rust/PyO3 |
|---|---:|---:|
| Legal actions including matched ordering | 74.03 ms | 1.49 ms |
| Transitions | 11.89 ms | 5.12 ms |
| Selection (Python) / advance incl. game+graph work (Rust) | 3.88 ms | 7.36 ms |
| Backup (Python) / apply+backup (Rust) | 9.36 ms | 0.09 ms |
| Feature extraction | 377.01 ms | 31.36 ms |
| First-frame reconstruction | included in Python state ownership | 21.43 ms |
| Actual Torch inference | 0.83 ms | 0.64 ms |
| Tensor/result conversion | 0.24 ms | 0.17 ms |

Counters are **nested**, not additive: Python expansion includes game work;
native advance includes game work and graph maintenance. Native selection alone
is not isolated. `transport_call_s` includes native execution; subtracting native
counters estimates only a boundary/other-work residual. It is not a pure FFI timer. For 5T batching this residual was 2.23 ms
with JSON process transport versus 0.25 ms with PyO3.
JSON row conversion and transport are avoided by the bridge, but frame/feature
work remains the dominant native cost. Actual inference and conversion counters
are retained in the receipts, separately from these search phases.

5T windows were `[1,58,83,9]` including the root; 5D used `[1,23,79,29]`. Batching
used chunks of at most 16, including natural 1/3/7/9/10/13-row tails. In the 16-row
follow-up, eight batch-cache hits still required a full 16-row recomputation;
retained predictions stayed bitwise equal. No future selection was precomputed.

The first 5T batched refresh took about 63.0 ms in Python and 6.4 ms through PyO3;
the partial-cache follow-up took 37.2 and 3.8 ms. Native cold decoding was **slower**
than Python on this tiny graph: about 42.3 versus 18.8 ms. Process transport raised
native recovery to 99.9 ms because the development snapshot is JSON around byte
arrays; the binding passes bytes directly. Recovery includes graph validation and
state reconstruction, not just parsing. This argues for measuring codec work
before designing a durable application protocol.

Fresh-process 5T probes stopped after the same 154-node/154-edge Growth graph,
**before diagnostic exports**. Batched resident high-water was 273.4 MiB Python,
272.2 MiB PyO3, or 271.4 MiB parent plus 4.3 MiB native process. Torch/source imports
dominate these totals; they do not establish large-graph memory scaling. The
separate memory command records startup/model/search deltas. Earlier cumulative
RSS values in timing receipts are explicitly not per-backend memory comparisons.

Asymmetric and near-tied tests show why a tolerance alone is insufficient: swapping
physical/canonical frames can reverse an argmax while passing a `2e-6` numerical
comparison. Actual linear/MLP scalar/batch and cache-miss-compaction probes record
exactness, maximum discrepancy and stable rankings. This evidence does not grant
universal scalar/batch equivalence, especially with other BLAS kernels, accelerators,
Transformer padding or reduced precision.

## Reproduce and inspect

```sh
# Process comparison; exclusive-create receipt, no silent overwrite.
"$NEURAL_PYTHON" -B -m examples.native_consumer.benchmark --steps 3 --repeat 3 --output /tmp/consumer-process.json
# Same work through the optional extension; use --variant 5D for the second case.
"$NEURAL_PYTHON" -B -m examples.native_consumer.benchmark --steps 3 --repeat 3 --extension bindings/python/target/release/libanemone_native_consumer.so --output /tmp/consumer-extension.json
# Untimed every-phase graph and ordered-buffer verification.
"$NEURAL_PYTHON" -B -m examples.native_consumer.verify --extension bindings/python/target/release/libanemone_native_consumer.so --output /tmp/consumer-verified.json
# Run each backend in a fresh process for meaningful resident-memory evidence.
"$NEURAL_PYTHON" -B -m examples.native_consumer.memory_probe --backend extension --mode batch --tape /tmp/consumer-extension.json
```

Use the workspace's bounded execution permission and CPU affinity when available.
The benchmark is not an automatic CI suite. `run.py` uses native seeded RNG streams
for an independent runnable trajectory; its throughput is not mixed with controlled
speedups. Recovery tests also exercise arbitrary asymmetric roots, stale/cross-session
responses, malformed snapshots, stale populations, terminal bypass, owned-buffer
lifetime and model replacement refusal/retry. An additional consumer regression builds actual shared positions in both variants,
then verifies increases and decreases reach every distinct parent and survive
recovery. The short timing trajectories have parallel edges but no distinct-parent
shared node; they are not the shared-parent coverage. An untimed verification
compares every one of seven graph stages and all eight ordered feature/prediction
windows bitwise within each inference profile.

The local review receipts are in the existing
`audits/anemone-rust-r7-20261227` workspace directory: `r14-process-5T-final.json`,
`r15-extension-5T-final.json`, `r15-extension-5D-final.json`,
`r15-full-window-control.json`, `r15-memory.jsonl` and
`r14-r15-contracts.xml` and `r14-r15-ordered-verification.json`. Pilot and pre-commit receipts remain separate; final timing receipts record clean
source `79021c1` and executable hashes. Source commits and exact
commands are recorded in `R14_R15_DELIVERY.md`; no new audit hierarchy is required.

## Recommended next steps

**R16 — narrow consumer hardening.** Keep the optional bridge experimental. Promote
its game-specific owner into a small optional consumer module only after its API
is accepted; stop including example files from the binding at that point. Add a
focused optional build/test job and a documented supported Python/platform matrix,
including strict numerical settings and hardware compatibility for production recovery.
Measure/resolve frame reconstruction and codec costs, rather than adding speculative
parallel graph mutation. Keep the generic core independent.

**R17 — explicit Chipiron adoption proposal.** First preserve the separately approved
Python 0.9.1 adoption path. For native use, specify Growth versus Reevaluation
ownership, physical-state export, production model loading and scalar-cache/EMA
observation semantics with C. Choose an explicit numerical policy before batching
accepted scientific predictions. Require a small controlled compatibility test;
no B3 prerequisite, historical migration or Bootstrap rewrite follows from this work.

**R18 — application-scale evidence.** Only after adoption boundaries are approved,
measure realistic graph sizes, larger model/batch distributions, recovery and
accepted end-to-end work. Investigate independent feature work or model batching
before asynchronous search. Releases, optional wheel packaging, native inference
frameworks and scientific campaigns each retain their separate authorization.

## Optional Integer Bootstrap consumer (H6)

The same optional extension also exposes `IntegerSearch`. Its concrete recipe
lives in `rust/examples/support/integer_session.rs`; the independent Rust libraries
still require neither Python nor Torch. Atomheart supplies Integer Reduction rules;
this consumer adds accumulated steps to state identity and uses terminal `-steps`.
It preserves nonzero initial offsets and parallel `half`/`dec1` edges to one child.
Core Anemone supplies Uniform selection, direct/tree/effective values, exact-value
protection, all-parent propagation and versioned settled snapshots.

The existing build command above includes this class. `bindings/python/smoke.py`
checks both game owners without importing Python Anemone, Chipiron or Torch.
The focused independent Rust paths are:

```sh
cargo +1.99.0 test --manifest-path rust/Cargo.toml --offline --locked --test integer_consumer
```

Chipiron's `environments.integer_reduction.bootstrap.native_search` implements
H's existing `SearchBackend`/`SearchFactory` boundary. It loads an explicitly selected
binary via `ANEMONE_INTEGER_NATIVE_EXTENSION`; the runnable two-round command is
`python -m chipiron.environments.integer_reduction.bootstrap --backend rust
--profile deterministic-best-v1 --work-dir NEW_DIRECTORY`. See Chipiron's
`docs/architecture/bootstrap_integer_reduction.md` for the Python control and
receipt comparator. The Python application keeps Dataset, model training,
candidate-specific Adam/RNG, acceptance and whole-application recovery.

The boundary accepts ordered contiguous float64 predictions already scaled by
Chipiron, and accepted direct patches without further arithmetic. Future-only model
switching preserves prior values. Requests carry opaque tokens; patches carry a
public epoch and evaluator generation. Restore allocates a fresh epoch. Small
terminal-birth-generation annotations retain Python export conventions without
pretending terminals were model predictions. The deterministic snapshot fingerprint
excludes transient handle epochs. Native pending evaluations cannot be snapshotted.

This bounded source consumer supports only the named deterministic recommendation
profile, 512 nodes, 256 total edges and 4 MiB snapshots. It does not expose a second
search algorithm or a general application persistence framework. It reports no
invented ancestor recomputation count. Ordinary Python's sampled recommendation
profile remains supported by Python and refuses explicitly on this native consumer.

The local two-round witness at Chipiron `4743d1d4` / Anemone `3e7f7b0` matches
semantic ordering and every compared value exactly (maximum difference `0.0`),
including both candidates' weight/Adam/RNG identities and two independent cold
processes per backend. Adam steps continue `32 → 64` for each candidate. The
following saved update and Growth agree too. This is bounded equivalence evidence,
not production activation, cross-backend checkpoint migration or a performance claim.

### Scientific selective natural rollouts

`opening="all_children"` performs a complete one-ply opening with no allocated
continuation. It is different from `opening="selective_natural"`: Linoo selects
a parent, every legal representative action is opened, one initial action is
allocated uniformly, and random-legal-prefer-openable continuation proceeds to a
natural or resource stop. There is no artificial rollout horizon. Selection,
allocation and continuation have independent streams; `configure` accepts explicit
`seeds` for these three identities or controlled typed tapes. Equal cross-language
seeds do not imply equal trajectories.

The optional bridge's `advance` accepts original remaining node/edge budgets and
an optional per-decision `resource_stop` callback returning `None` or a reason
string. Initial refusal changes neither the graph nor committed streams. Accepted
interruption settles the prefix through the ordinary evaluation/backup protocol.
The 4096-row evaluation window remains an explicit capacity boundary, reported as
such; it is not a scientific horizon. The application still owns deadlines,
acceptance and scientific policy.

The detached `scientific` report retains pre-opening Linoo values, complete initial
inventory, uniform allocation, achieved endpoint/terminal return counters and a
passive K64 observation. K64 records the state after 64 actual continuation
decisions without stopping, evaluating or consuming another random draw. Actions
are projected into retained physical first-discovery frames. No Python graph is
constructed for these reports.

## Bounded direct receipts and compact snapshots

The optional bridge exposes `direct_page(epoch, revision, start, limit)` for
settled direct-slot audits. A page contains at most 4096 records in creation
order. Each record is 26 little-endian bytes: `u32 id`, `u32 depth`, `f64 score`,
`u8 certainty`, `u8 terminal`, `u64 prediction_revision`. Certainty is 0 for an
absent value, 1 for an estimate, 2 for forced evidence and 3 for terminal evidence.
The absent score is ignored. Equal-value writes still invalidate the source fence
and advance prediction revisions. This transports no geometry, adjacency, tree
values or scientific authority; complete inventory/epoch checks remain with the
consumer. Chipiron preflight checks this capability before creating a workspace.

Core snapshot version 3 aliases identical encoded state/identity bytes and interns
exact encoded actions in deterministic first-use order. The consumer appends the
core directly into its bounded envelope, avoiding a second complete graph buffer.
The existing envelope and capacity limits remain explicit. Versions 1 and 2 of
core snapshots remain readable; older readers cannot read version 3. Restoration
still validates game identity, legal order, transitions, proofs and continuation.
See [recovery specification](../specs/recovery-v1.md). No application durability
policy, Python dependency or new compression dependency belongs to the core.

### Observation work guards (2027-01-01)

The existing Native Rust lane runs the Python observation fence test against the
PyO3 library it already built. Both 5T and 5D cases must execute: its JUnit gate
rejects missing cases and skips. The test extra pins NumPy for the Python consumer
transport; this does not add a core runtime dependency or a neural framework.
The ordinary Python lane keeps the extension optional; an absent extension there
is not bridge qualification.

`consumer_observation::selected_observation_work_guard_detects_full_work_bypass`
counts materialized rows inside the actual optional consumer, using test-only
thread-local counters. A scalar selected query must retain complete output/order
while materializing only its requested rows. A test-only caller that first makes
and discards a full legacy observation must fail that same guard, including after
cold restore. Source identities and snapshot bytes remain unchanged. This protects
row materialization, not every internal traversal, physical-frame construction,
allocator cost or end-to-end performance. Keep the existing stale-source, bounds,
refusal and continuation tests; those checks cannot be replaced by a work count.
