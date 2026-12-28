# Native consumer readiness: R16–R17

The native engine can run Morpion search with the actual Chipiron/Coral entity
and relational Transformers, while Python retains model ownership. R16 adds an
explicit compatible direct-prediction refresh policy and hardens the experimental
bridge. R17 reuses Python converters; it does not duplicate token encoding or attention.

R14–R15 was integrated through [PR115](https://github.com/victorgabillon/anemone/pull/115)
at `c4a4885`, preserving the reviewed commits. Python/type, native/bridge and Sphinx
CI passed. R16–R17 is a local proposal. Python production, package versions, the
separate Python 0.9.1 candidate, Chipiron, Coral and B3 remain unchanged.

## Run the supported examples

Use existing compatible tools and sibling repositories. The reviewed source profile
is Rust1.99, CPython3.14.10, CPU Torch2.16.0, NumPy2.5.5, Chipiron production
`bd463c67` (identical `src` to checkout `a76f644`), Coral `c5a9d45`,
Atomheart `4542e27`, Valanga `957f9c0`. H's Integer Bootstrap assessment was checked
at `3c436fe` and its `e32b263` reconciliation; no live artifact was opened.

```sh
# Fully native; no Python, model framework or binding needed.
cargo +1.99.0 run --manifest-path rust/Cargo.toml --offline --example direct_refresh

# NEURAL_PYTHON names an existing compatible CPU interpreter; no installation.
export PYTHONPATH=src:../chipiron/src:../coral/src:../atomheart/src:../valanga/src
PYO3_PYTHON="$NEURAL_PYTHON" cargo +1.99.0 build --manifest-path bindings/python/Cargo.toml --release --offline --locked
"$NEURAL_PYTHON" -B -m examples.native_consumer.run --extension bindings/python/target/release/libanemone_native_consumer.so --variant 5T --model transformer
"$NEURAL_PYTHON" -B -m examples.native_consumer.run --extension bindings/python/target/release/libanemone_native_consumer.so --variant 5D --model relational
```

Each neural example does actual search, model replacement, bounded refresh and two
subsequent expansions after cold restoration. Supplied weights are deterministic
synthetic weights of the real model classes, never historical or trained models.
The small architecture is width16, two heads, two layers, FF32, dropout0. Production
architecture dimensions are not silently substituted in an existing model bundle.

## Compatibility with the application

The table distinguishes native capabilities from application policy still owned by
Chipiron. References below are source contracts, not evidence of production adoption.

| Contract | Supported behavior and remaining boundary |
|---|---|
| Graph identity | Native exact `(depth, variant, canonical lines, points)`; shared nodes and parallel action edges remain distinct. Python comparison uses maintained reachable-fixed-start identities and an explicit matched action ordering. |
| First orientation | Native stores canonical geometry; the consumer reconstructs the first physical discovery through first-parent witnesses, retaining an arbitrary root's inverse symmetry. Later transpositions cannot replace it. |
| Arbitrary starts | Native accepts validated custom geometry without claiming historical reachability; supplied-frame export and cold recovery are tested. Cross-language performance comparisons cover the standard cross and reachable states, not every custom root. |
| Value slots | Direct, tree and effective values remain separate, with independent certainty. Neural output is denormalized once; the consumer applies Python's nonterminal depth factor once in binary64. |
| Completeness/proofs | Old native exact-effective protection remains the default. Explicit direct-slot policy matches Chipiron's model-write protection; see the discriminator below. |
| All parents | Existing propagation handles increases/decreases, equal-score certainty/PV changes, shared parents and parallel edges. R16 adds proved-direct refresh tests; R14's actual Morpion shared-parent test remains relevant. |
| Model activation | Native generation invalidates pending tickets; replacement with identical weights still advances generation. Model-content identity and accepted scientific activation remain application-owned. |
| Refresh population | Ordered caller handles, deduplication, bounded admission and stale-epoch refusal exist. Core `All`/`Leaves` use depth order; `Frontier` is Linoo's index, not Python's recursive branch-frontier. Fixed-population selection/cursors/ranking stay with the consumer. |
| EMA/repeated observations | Native stores prediction revision/generation, not an EMA ledger. Chipiron blends the prior **direct** slot and suppresses repeated inference observations. No bridge adoption may equate generation with model/observation identity. |
| Training observations | Core exposes each slot/certainty, completeness, semantic state and revisions. The example graph export covers topology/value inspection; it is not an immutable, authenticated production training window. Existing legacy direct-target/node-exactness behavior must be retained explicitly. |
| Randomness | Three separate selection/allocation/continuation streams and restored cursors. Cross-language checks use controlled draws, not equal language seeds. |
| Records/replay | Native action edges and frame witnesses support legal state transitions; current record replay/examples remain available. No Chipiron certified-record acceptance, persistence or historical replay migration is implemented. |
| Recovery | Settled native topology, values, evidence, objective, selector/RNG continuation and revisions survive restore. Public handles/session epochs are fresh. Application model/Adam/queue/source closure remains Chipiron's responsibility. |
| Pending/cancellation | Outstanding responses are atomic and retryable; cancelled response tokens cannot be reused. Admitted graph work remains pending until reevaluated. No pending snapshot or claim of whole-step rollback after admission. |

Authoritative application sources:
[model-write protection](https://github.com/victorgabillon/chipiron/blob/bd463c67b263367b8e873eaf586a3cbcfa44a166/src/chipiron/environments/morpion/bootstrap/runtime/reevaluation_patching.py),
[prediction provenance](https://github.com/victorgabillon/chipiron/blob/bd463c67b263367b8e873eaf586a3cbcfa44a166/src/chipiron/environments/morpion/bootstrap/prediction_origin_tracking.py),
[scalar reevaluation and cache qualification](https://github.com/victorgabillon/chipiron/blob/bd463c67b263367b8e873eaf586a3cbcfa44a166/src/chipiron/environments/morpion/bootstrap/reevaluation_worker.py),
[live observation source validation](https://github.com/victorgabillon/chipiron/blob/bd463c67b263367b8e873eaf586a3cbcfa44a166/src/chipiron/environments/morpion/bootstrap/live_inputs.py),
[live recovery](https://github.com/victorgabillon/chipiron/blob/bd463c67b263367b8e873eaf586a3cbcfa44a166/src/chipiron/environments/morpion/bootstrap/live_recovery.py).

### The exact-tree/direct-estimate discriminator

A fully opened IntegerReduction(2) root has direct9 Estimate and tree/effective1
Forced. The previous native methods refuse direct refresh because the effective
value is exact. Chipiron permits direct−3 Estimate: tree/effective remain1 Forced.
This changes training observations, EMA operands and provenance even though the
recommendation and proof do not change. Skipping it is therefore not a harmless
search-only optimization.

`EstimatePolicy::RefreshEstimatedDirect`, passed to
`request_reevaluation_with_policy` or `patch_estimates_with_policy`, permits this
operation. It still protects direct Forced/Terminal values and exact **incomplete**
trees, including an exact tree hidden by a larger effective estimate. Existing
methods retain `ProtectExactEffective`. Accepted equal-score writes advance the
prediction revision and generation. All methods use the existing installer/backup;
there is no second propagation implementation. The example consumer opts in using
`refresh_policy="estimated_direct"`; its historical default population is unchanged.

Tests use real Python Anemone/Chipiron protection and blending, native shared DAGs,
terminal refusals and cold restore. Native persistence already stores the separate
slots; no core checkpoint migration is needed. Application provenance must still
record the accepted new observation and enforce predecessor/depth/model bindings.

## Numerical identity and Transformers

Chipiron's recomputable cache currently uses strict deterministic CPU evaluation,
1/1 threads and matching weights/config/execution profile. Its window path executes
scalar predictions. R17 comparisons explicitly enter that same `strict_math` scope;
batched inference remains a separate consumer policy, not production cache parity.

Consumer identity additionally records ordered feature schema, frame convention,
scalar versus original-order chunks, chunk size, padding, output transformation,
CPU capability/model/microcode/flags, Torch build and mutable MKLDNN state. Exact
identity is a conservative refusal boundary, **not proof** of cross-machine bitwise
reproducibility. Runtime drift, autocast, training mode and supported parameter
mutation are rejected. Private `.data` mutation bypassing Torch version counters is
outside the model-owner contract. Transformer predictions are uncached; handcrafted
cache misses still recompute their original whole chunk. Shape-compacting misses
cannot inherit the scalar cache's recomputation guarantee.

Actual converter/model coverage:

| Input | Coverage |
|---|---|
| Modern entity25 | Drawn geometry, normalized coordinates, directional/window features, validity column24 and learned value token |
| Global extent26 | Existing `normalization_extent` converter/model arguments |
| Prospective edges25 | Existing `drawn_and_prospective`; insufficient token capacity refuses |
| Promoted windows26 | Existing `promoted_only` |
| Promoted/blocked28 | Both historical v3 and corrected v4 remain distinct schemas |
| Relations | Ordered `(query,key,type)` triples, types1–15; type0 padding; nonzero directed biases, empty relations and invalid/padded indices tested |
| Padding | Independently zero-pad each positional tensor in the original window order; validity masks hide padded entities; no cross-position renumbering |
| Position/direction | Existing normalized coordinates and direction channels; no invented RoPE/sinusoidal mode. Orientation is observably meaningful. |

Extensions are mutually exclusive according to the existing converter contract.
The production relational supervised collator hardcodes width25; this consumer uses
the supported direct positional model calls with padding for widths25/26/28.
Historical `graph_tokens_v1` is a distinct legacy representation and is not aliased
to the modern entity path.

The relation table is initialized with a nonzero synthetic pattern (type0 remains
zero). With value-token pooling, one layer cannot bring entity-to-entity relation
effects into the value token; two small layers make this regression meaningful.
Input preparation is bounded to16MiB, token capacity1536 and chunks≤16. The padded
attention/bias estimate must be≤64MiB per chunk; this is not a bound on total Torch
allocator RSS. No Rust encoder or per-node tensor cache is added.

Near-tied real-model predictions can pass a numerical tolerance and still reverse
Anemone's actual backed-up principal variation when evaluation frames are swapped.
Scalar/batch observations therefore report topology/selections and rounding
separately. Exact input/raw-output matching within each profile is checked before
comparing graphs with the existing binary64 depth-scaling tolerance.

## Bridge ownership and deployment

One `Session` owns native search for both experimental transports. PyO3 copies
bounded scores before graph mutation and returns independently owned buffers;
Python tensor views never borrow the graph. Every reply includes an opaque token
and the original ordered node labels. Wrong shapes/dtypes/nonfinite values, foreign,
stale, reordered, duplicate or already consumed replies refuse atomically. Labels
cannot detect a client deliberately mislabelling score contents; inference ownership
remains a trusted local contract.

`cancel_inference()` rejects the previous reply and reissues the same pending
population with a fresh token. Model exceptions leave pending work retryable.
`advance(stop_after=0)` refuses before admission without consuming RNG; larger
limits interrupt after admitted work, which must still be evaluated. This is a
bounded synchronous cancellation interface, not an asynchronous interrupt service.

PyO3's mutable borrow keeps one mutation owner. Heavy request/advance/apply/snapshot/
restore work releases the GIL. The Send-only measured game is wrapped in a Mutex
accessed exclusively through `get_mut`: no lock acquisition or callback per node.
This allows safe sequential transfer/destruction on another Python thread, avoiding
`unsendable`'s wrong-thread destructor retention. Independent searches can run in
threads; overlapping access to one owner is refused by PyO3. No parallel graph
mutation or algorithm change is implied.

| Transport | Recommendation |
|---|---|
| PyO3 | Preferred candidate for an **isolated R18 shadow**: direct buffers, owned bytes for snapshots, normal Python exception handling, less recovery transport overhead. Native crashes share the Python process; ABI/wheel support needs explicit packaging work. |
| Local process | Keep as development reference/failure-isolation probe, not a second production backend or permanent service. JSON copies and byte-array recovery are costlier; lifecycle/timeouts/pipes add maintenance. |

R14 measured only a1.2% Growth difference between transports, within variation;
that is not a performance reason to maintain both in production. Its parent-plus-
child RSS and recovery results remain in the [R14–R15 guide](native_consumer.md).
The ordinary Python distribution still needs no Rust; the Rust library needs no
Python/Torch/PyO3. The binding is a separate unpublished Cargo leaf.

Smallest isolated deployment, using an already built binary and only standard
library facilities:

```sh
"$NEURAL_PYTHON" -I bindings/python/stage.py bindings/python/target/release/libanemone_native_consumer.so /tmp/anemone-isolated-NEW
"$NEURAL_PYTHON" -I -S bindings/python/smoke.py bindings/python/target/release/libanemone_native_consumer.so --retention
```

Staging refuses an existing destination, copies the ABI-named binary and smoke,
and runs with `-I -S`, no site packages/source path and no Cargo on PATH. It records
binary digest, ABI/platform, size and result. This demonstrates local Linux x86-64
CPython3.14 installation without new tools/dependencies; it is not a wheel,
manylinux certification or a promise for Windows/macOS/free-threaded Python.
For eventual packaging use one optional leaf wheel (PyO3/Maturin), preserving the
ordinary Anemone wheel; tool installation and public publication remain separate.

## Measurements and evidence

R17 uses the R14 actual-search harness, two Growth decisions,32-row/16-row refresh,
replacement, cold restore and two subsequent expansions. Correctness exports and
ordered tensor hashing run separately from timed search. Within each profile both
engines consume identical model parameters, geometry, masks, ordered raw predictions
and controlled decisions. Scalar/batch trajectories are observed independently.
The existing counters are nested: `transport_call_s` includes native work; feature
preparation is in the bank and Python's evaluator timer; these columns must not be
summed as independent phases. Fresh-process memory is measured before graph export.

```sh
"$NEURAL_PYTHON" -B -m examples.native_consumer.transformer_compare --model relational --variant 5T --output /tmp/transformer-NEW.json
"$NEURAL_PYTHON" -B -m examples.native_consumer.memory_probe --backend extension --model relational --strict --tape /tmp/transformer-NEW.json
```

Final measured tables and source-qualified receipts accompany this local proposal.
No observation here is an end-to-end Bootstrap speed claim.

## R18 proposal: isolated Chipiron shadow, approval required

Implement one narrow consumer adapter against a newly constructed tiny synthetic
search. Keep the existing Python engine authoritative. Feed both engines immutable,
ordered first-frame observations and controlled decisions; compare graph/value slots,
proofs, refresh populations and next decisions. Start with **scalar strict CPU** and
the complete-tree/direct-estimate discriminator, then actual small Transformer input.
Do not read, resume or write a B3 run or historical model.

The first boundary should exchange semantic state/depth, opening completeness,
separate value/certainty slots, prediction revision and authenticated source revision.
Chipiron continues to own model activation, fixed refresh populations/cursors,
EMA/repeated-observation ledger, training targets, records, accepted checkpoints and
model/Adam/queue closure. Anemone owns tickets, generation fencing and graph mutation.
Preserve the legacy direct-target/node-exactness convention explicitly in comparisons.

Completion: ordinary and refused/stale windows, same-observation suppression,
equal-score provenance, model replacement, source-change refusal, settled cold
recovery and subsequent decisions match under the named scalar profile. Select one
optional in-process bridge only after that evidence; batching scientific acceptance,
wheel matrix, production switching and any larger measurements require their own
review. No Bootstrap rewrite, historical migration or live-runtime prerequisite.
