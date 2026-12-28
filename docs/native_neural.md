# Native Morpion search with real PyTorch evaluation

This optional example runs **native Anemone search with the actual Chipiron linear,
MLP20 and MLP41 model implementations**. It compares each run against maintained
Python Anemone, using controlled decisions and identical ordered neural inputs.
It also runs native replay of the supplied predictions and native cold continuation.
It uses deterministic test weights; no historical model or scientific run is opened.

Native Anemone itself still builds without Python, Torch, Coral or bindings. The
feature recipe and inference adapter are examples, outside the generic library.
Start with the [native guide](native_rust.md) for ordinary Rust use. The precise
geometry/input contract is [Morpion feature compatibility v1](../specs/morpion-features-v1.md).

For a lighter driver, equivalent-work measurements and the optional contiguous-buffer
binding, continue to the [consumer guide](native_consumer.md).

## Run a small complete comparison

Use the existing sibling Valanga/Atomheart Rust checkouts described in the native
guide. The Python side additionally needs compatible Chipiron/Coral source and an
**already installed** Python/Torch environment. Nothing installs or builds implicitly.
From the Anemone checkout, with `$NEURAL_PYTHON` pointing to that interpreter:

```sh
cargo +1.99.0 build --manifest-path rust/Cargo.toml --offline --locked --release --example neural_morpion
PYTHONPATH=src:../chipiron/src:../coral/src:../atomheart/src:../valanga/src "$NEURAL_PYTHON" -B -m examples.native_neural.run --models linear --variants 5D
```

This prints phase timings and succeeds only when all four complete traces agree.
The tested source profile uses Python 3.14.10, Torch 2.16.0+cpu, Chipiron
`a76f644`, Coral `c5a9d45`, Atomheart `4542e27`, Rust 1.99.0 and one CPU thread.
Adapt `PYTHONPATH` to your sibling checkout paths; using an arbitrary old installed
Chipiron package is not this source profile. The optional module is a source-checkout
demonstration, not part of the published Python package.

Further commands (each independent; no training):

```sh
# All three model families, both variants; additionally restore one Python case.
PYTHONPATH=src:../chipiron/src:../coral/src:../atomheart/src:../valanga/src "$NEURAL_PYTHON" -B -m examples.native_neural.run --python-restore-case linear-5T
# Prefer shared positions for bounded neural reevaluation.
PYTHONPATH=src:../chipiron/src:../coral/src:../atomheart/src:../valanga/src "$NEURAL_PYTHON" -B -m examples.native_neural.run --models linear --variants 5T --shared-refresh
# Actual feature extraction, bundle loading, batch-size and Coral controls.
PYTHONPATH=src:../chipiron/src:../coral/src:../atomheart/src:../valanga/src "$NEURAL_PYTHON" -B -m examples.native_neural.features
PYTHONPATH=src:../chipiron/src:../coral/src:../atomheart/src:../valanga/src "$NEURAL_PYTHON" -B -m examples.native_neural.diagnostics
# These native regressions require no Python or neural framework.
cargo +1.99.0 test --manifest-path rust/Cargo.toml --offline --locked --test morpion_features --test evaluation_frames --test controlled_search --test reevaluation
```

The two inference commands accept `--output FILE` for an exclusive-create JSON
receipt. They do not overwrite existing evidence. The full comparison retains
verbose graph traces in memory and is much heavier than the small demonstration.

## Ownership and the evaluation boundary

`rust/examples/neural_morpion.rs` owns one search and one outstanding native
evaluation batch. It emits ordered feature rows on stdout and waits for one reply
on stdin. `examples/native_neural/run.py` owns that child process and the actual
models. It converts rows to contiguous binary32 tensors and performs real
multi-row inference, in chunks of at most 16. There is no per-node Python callback.

The example reuses the R8 controlled runner and R9 evaluation lifecycle. Anemone
owns selection, expansion, allocation, continuation, direct/tree/effective values,
all-parent backup, proofs and recommendations. Atomheart owns geometry and rules.
Chipiron owns its feature schema, model factory and bundle semantics; Coral owns
the entity Transformer architecture. Only the optional consumer computes the
handcrafted recipe in Rust. No engine trait, checkpoint schema or dependency pin
changes for this example.

Every response echoes a session, graph epoch, request sequence, native batch ID,
evaluator generation and ordered node/revision/generation tickets. Native search
retains the original typed batch; it never manufactures handles from wire IDs.
Wrong identities, order, counts or non-finite scores are refused before application,
and the correct response remains retryable. Previous successful responses are
rejected on later batches, including after restoration. The graph cannot advance
while waiting. The underlying core still atomically validates tickets on `apply`.
New sessions use fresh UUIDs and restored searches get fresh public handles.

This is a trusted local, synchronous, bounded JSON-lines example (16 MiB per line,
60-second response timeout). Malformed JSON aborts it; it is not a network service,
security boundary, concurrent scheduler or application durability system. Models
are explicitly selected by the harness generation recipe. Real deployment also
needs durable model identity/EMA provenance and ownership of pending work.

## Preserve the evaluated frame

The supplied orientation counterexample is confirmed: legal direction counts are
`[10,12,2,2]` in the original frame and `[12,10,2,2]` after canonicalization. Existing
model inputs are not generally D4 invariant. Actual supplied linear weights give
`0.9073706269` versus `0.9063940644` for those two frames; the small Coral model also
distinguishes them. These are fresh test models, not evidence of a historical defect.

`evaluation_frames.rs` preserves Python's first-discovery convention. It derives
each new node's physical frame from its first incoming edge, the parent's retained
frame and the existing rooted symmetry witness. Later incoming parents do not
replace it. The consumer retains one symmetry byte per node, not a feature tensor
cache or second authoritative graph. On cold restore it reconstructs the mapping
from retained ordered edges and binds it to the new graph epoch. Tests cover a
shared-position graph and its subsequent expansion as well as controlled neural
traces. This recipe assumes the example's symmetric initial root, canonical
representatives and current first-edge ordering; it is not a generic arbitrary-root
or graph-pruning recovery API.

The native feature recipe covers all four 5/10/20/41 subsets, 14 geometries and all
eight rooted frames. Binary64 agreement is within `1e-12` absolute; projected
binary32 input bits match exactly. Temporary transformed states avoid persistent
per-node feature storage but add measurable work. A future exact permutation of
the existing directional columns could remove that work without changing the
profile; it needs separate evidence before implementation.

## What equivalence is demonstrated

For all three real model families and both variants, three controlled search steps
compare ordered state/frame identities, raw predictions, selected parents and
ranks, rollout allocations/actions, graphs, values, certainty, optimal actions,
unique PVs and recommendations using the unchanged R8 comparator. The model is
replaced between steps, with at most two ordered reevaluations per step. Duplicate
requests are deduplicated and untouched nodes retain their old prediction origins.
Every native case also restores after the first step and matches the next two.
The `linear-5T` Python case additionally matches its own cold-restored journal.
The shared-refresh control uses the R8 shallow/rank-one decision tape: it reaches
231 nodes and performs two neural refreshes of nodes with distinct parents. The independent
R9 shared-DAG oracle covers increases, decreases and equal-score proof changes.

The main comparison uses the same CPU **batched** model execution on both sides.
Its raw binary32 outputs match exactly. Separate scalar probes found maximum
differences of `1.1641532182693481e-10` for the MLPs (linear was exact). This is not
a weakened search comparator: scalar/batch agreement is separately tested with
`rtol=atol=2e-6`. Scalar and batch execution need not be bit-identical according to
[PyTorch's numerical accuracy contract](https://docs.pytorch.org/docs/2.16/notes/numerical_accuracy.html).
No scalar-driven whole-search equivalence, cross-device bit identity, equal-seed
RNG equivalence or production Bootstrap trajectory is claimed. Near ties can make
even tiny scalar/batch changes consequential; approve a numerical profile before
adoption. The existing R8 depth scaling remains explicit and unchanged.

Model bundles round-trip exact weights through the existing Chipiron save/load
path. Its ordinary scalar evaluator returns the terminal score 68 without a neural
estimate. Native terminal handling and proof propagation remain the existing engine
contracts; nonterminal neural outputs are estimates, never certified records.

## Bounded measurements, 2026-12-28

These are single controlled development probes on CPU 11, one Torch thread and
Rust release builds. The 5T cases end at 184 nodes with 187 predictions; 5D ends
at 116 nodes with 119 predictions. Each uses seven cross-process requests.
They include full trace comparisons and deliberate refusal/retry controls. Native
totals start after configuration input and stop before final trace serialization;
model construction and process startup are excluded. This is diagnostic accounting,
not an end-to-end application stopwatch.

| Phase | 5T, range across three models | 5D, range across three models |
|---|---:|---:|
| Python search **and observation harness** | 18.07–18.93 s | 6.82–8.79 s |
| Native controlled-prediction replay, with observations | 0.549–0.588 s | 0.263–0.271 s |
| Native + actual Torch, with observations | 0.538–0.580 s | 0.266–0.313 s |
| Native search/rollout calls | 8.73–8.76 ms | 4.11–4.14 ms |
| Native frame construction | 28.1–28.4 ms | 11.6–11.7 ms |
| Native handcrafted feature extraction | 40.4–40.9 ms | 21.2–21.6 ms |
| Native projection/JSON-value construction | 1.97–1.99 ms | 1.10–1.13 ms |
| Python tensor conversion for native requests | 0.19–0.32 ms | 0.20–0.24 ms |
| Actual batched Torch forward calls | 1.39–2.05 ms | 1.24–2.02 ms |
| Native prediction application and backup | 0.161–0.166 ms | 0.094–0.114 ms |
| Wire wait **including Python validation/inference** | 63.9–69.2 ms | 37.3–50.2 ms |
| Native snapshot / cold restore | 0.41–0.44 / 10.58–10.68 ms | 0.12 / 2.82–2.85 ms |

The omitted balance is substantial trace construction, geometry checks and other
harness work. Python's feature timer also includes state conversion/canonical-key
construction (0.53–0.58 s for 5T, 0.40–1.08 s for 5D), unlike the narrower native
extractor timer. These totals therefore **do not establish an end-to-end search
speedup**. Full trace export is intentionally diagnostic and should not be copied
into a production adapter. No new search performance claim replaces R5–R7 evidence.

Deliberately refused small messages give roughly 15–94 microseconds per round trip,
including rejection work. Full-request wire time overlaps 24–47 ms of Python
comparison work and neural conversion/inference; it is not a pure IPC measurement.
Two 5D cold runs spent about 0.49 s waiting despite about 2.8 ms actual restore work.
Those observations are retained as variability, not attributed to recovery or
discarded to improve the result. Larger repeated measurements would need a separate
approved allowance and a trace-disabled matched-work runner.

Peak native RSS was about 121 MiB (5T) / 60 MiB (5D), including retained JSON traces,
game payloads and allocator state. The separate Python model/bundle/Transformer
diagnostic peaked at 313 MiB including Torch. These are different processes and
workloads, not comparable graph metadata measurements or production memory budgets.

A separate fixed-input probe measures exactly 128 rows, five retained repeats
after one warm-up, without search or feature extraction:

| Model | Batch 1 | Batch 8 | Batch 32 | Batch 128 |
|---|---:|---:|---:|---:|
| Linear41 | 727 µs | 101 µs | 27 µs | 9 µs |
| MLP20 | 2,678 µs | 377 µs | 101 µs | 33 µs |
| MLP41 | 2,800 µs | 392 µs | 109 µs | 41 µs |

These small models benefit strongly from fewer forward calls; this does not predict
overall search speed. A useful next probe is batches 8/16/32/64 on identical saved
inputs, with conversion and wait latency included. Batch population and scheduling
must not silently change the search decisions to obtain throughput.

## Transformer and integration recommendation

The bounded control uses Chipiron's actual entity-token converter and Coral's
`EntityTokenTransformerValueNet` (16-dimensional model, two heads, one layer,
dropout zero). Two 94×25 token inputs from equivalent orientations differ and yield
different predictions. Scalar versus two-row batched outputs matched in this probe.
It does **not** implement a native token encoder or Transformer-guided search, and
does not validate padding for heterogeneous sequence lengths or relational profiles.

The smallest next Transformer path is to send retained physical geometry in the
existing ordered request and reuse the Python converter first. Establish shared
token/mask/position/relationship fixtures for every named representation profile
before implementing a native encoder. Do not copy Coral attention layers into Rust.

Keep the current process adapter as a runnable conformance example. A permanent
IPC service would add scheduling and recovery ownership without current evidence.
[PyO3](https://pyo3.rs/) with a small optional binding can later remove JSON copies
and share ordered arrays, but adds interpreter/ABI, ownership and wheel-maintenance
work; it is not necessary for this milestone. Maturin can package that future bridge.
An embedding approach also couples process/interpreter lifecycle more tightly.
Native tensor runtimes require another model-format/numerical/deployment contract
and are deferred. In every option, reuse `pending_inputs`/typed response application;
do not implement a third search or bring Torch into the base crates.

## R14–R16: proposed path to Chipiron adoption

| Phase | Small deliverable and acceptance boundary |
|---|---|
| R14 — Consumer/numerical contract | With H/C, specify model/EMA generation identity, first-discovery frames for arbitrary roots, bounded pending work and settled graph/model recovery. Add heterogeneous entity-token fixtures and a scalar/batch near-tie decision control. Run an approved trace-disabled matched-work comparison with memory separated from observations; decide whether an in-process bridge is justified. No live backend switch. |
| R15 — Optional application adapter | Implement one thin optional bridge only after that decision. Reuse the native graph and existing Python/Coral converters/models; test stale work, replacement, cancellation, pause/restore and selected learning observations against a frozen small synthetic consumer. Keep Python Anemone as the independent oracle/alternative. No Bootstrap orchestration rewrite. |
| R16 — Reviewed shadow integration | After H/C contract agreement and separate authorization, exercise an isolated Chipiron backend in shadow mode on supplied deterministic fixtures, then approved bounded consumer workloads. Establish packaging, failure recovery and matched numerical policy before any production activation. Explicitly approve scientific changes, launches and migration separately. |

The reviewed Anemone 0.9.1 Python release candidate remains independently releasable;
R12/R13 introduces no adoption prerequisite for it or B3. This work does not edit
Chipiron/Coral production code, runtime pins, historical artifacts or active experiments.
