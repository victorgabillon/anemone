# Native consumer readiness: R16–R17

The native engine can run Morpion search with the actual Chipiron/Coral entity
and relational Transformers, while Python retains model ownership. R16 adds an
explicit compatible direct-prediction refresh policy and hardens the experimental
bridge. R17 reuses Python converters; it does not duplicate token encoding or attention.

R14–R15 was integrated through [PR115](https://github.com/victorgabillon/anemone/pull/115)
at `c4a4885`, preserving the reviewed commits. Python/type, native/bridge and Sphinx
CI passed. R16–R17 subsequently merged through [PR117](https://github.com/victorgabillon/anemone/pull/117)
at `a197710`; required checks also passed on main. The
[R18–R20 shadow review](native_readiness.md) describes the current local follow-up.
Python production, package versions, the separate Python 0.9.1 candidate, Coral
and B3 remain unchanged.

## Run the supported examples

Use existing compatible tools and sibling repositories. The reviewed source profile
is Rust1.99, CPython3.14.10, CPU Torch2.16.0, NumPy2.5.5, Chipiron production
`bd463c67` (identical `src` to checkout `a76f644`), Coral `c5a9d45`,
Atomheart `4542e27`, Valanga `957f9c0`. H's Integer Bootstrap assessment was checked
at `3c436fe` and its `e32b263` reconciliation; the detached `SearchBackend` contract
was rechecked at `9005e7e4`. No live artifact was opened.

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
The standalone runner observes the current Torch profile; the comparison command
enters `strict_math`. Neither changes production defaults.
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
CPU capability/model/microcode/flags, Torch build and mutable MKLDNN state. Source
qualification remains separate: this identity alone does not authenticate converter
or application code. Cross-source restore requires a matching source receipt or an
explicit application compatibility decision. Exact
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

R14 measured only a 1.2% Growth difference between transports, within variation;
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

Final Growth medians, two repeats per numerical profile, CPU11 / strict math /
1 intra-op and1 inter-op thread (milliseconds; initialization excluded):

| Actual model | Variant | Python scalar | Rust scalar | Python batch | Rust batch | Batch ratio |
|---|---|---:|---:|---:|---:|---:|
| Entity Transformer | 5T | 516.7 | 431.1 | 502.8 | 433.9 | 1.16× |
| Entity Transformer | 5D | 279.2 | 241.0 | 261.1 | 225.4 | 1.16× |
| Relational Transformer | 5T | 613.1 | 531.9 | 641.0 | 559.9 | 1.14× |
| Relational Transformer | 5D | 334.0 | 297.6 | 315.9 | 279.0 | 1.13× |

These are a different model/input path from R14's approximately 8× handcrafted
result. Both engines now spend most time in the **same Python converter and Torch**.
No native token encoder was added to chase the previous ratio.

For relational5T batching, component medians are:

| Phase, ms | Python | Rust/PyO3 |
|---|---:|---:|
| Selection | 2.54 | included in advance |
| Expansion / native advance including game+graph | 105.13 | 6.14 |
| Backup / native apply+backup | 8.51 | 0.11 |
| Existing Python entity/relation conversion | 291.11 | 289.94 |
| Native frame reconstruction | in Python state ownership | 17.62 |
| Native geometry → Python state conversion | in evaluator preparation | 27.02 |
| Padding/tensor/output conversion | 1.99 | 1.93 |
| Actual Torch inference | 216.61 | 204.67 |
| All bridge calls, including native work | — | 26.69 |

The bridge/other-work residual after native advance/apply/frame/export is about
2.3ms; this subtraction is **not** an isolated FFI measurement. Python's feature
wrapper includes another approximately10ms of state wrapping; counters overlap.
A Rust encoder could target approximately290ms here, but would need complete
schema/relational conformance and continuing maintenance. R18 compatibility remains
the priority over that separate optimization.

Batching is not uniformly faster: relational5T is slower than scalar. Its padded
attention visits about 1.27× as many query/key position pairs as the unpadded scalar
inputs, with dense directed bias work; this supports investigating shape-aware
batching later, not changing scientific ordering now. Native first refresh was
83.8ms versus86.4ms Python; the16-row follow-up52.2 versus50.7ms. Native cold recovery
was33.2ms versus23.2ms Python. Faster graph mutation does not imply faster recovery
or inference.

An initial native scalar outlier was localized to geometry conversion (260ms
versus24ms), with native search, feature conversion and Torch timings essentially
unchanged. The new comparison loop had omitted R14's pre-run `gc.collect()`;
restoring it excludes disposal of earlier cyclic Python graphs from the next
backend's clock. Natural collection remains enabled within runs. Original results
are retained; the final table uses this corrected methodology. This correction and
phase localization do not establish that GC caused every observed variance.

Each of the eight variant/model/mode profiles matched seven ordered input/raw-score
windows and six graph stages, including replacement, two refreshes and cold future
work. Scalar/batch observed selections and topology matched in these short traces,
while graph scores differed by up to 9.54e-7. 5T ended at277 nodes/279 edges, 5D at160/161.
That is evidence for this corpus, not universal scalar/batch decision equivalence.

Fresh-process resident high-water after **Growth only**, before exports:

| Model / variant | Python MiB | PyO3 MiB | Growth nodes/edges |
|---|---:|---:|---:|
| Entity /5T | 399.1 | 402.6 | 141/142 |
| Entity /5D | 384.7 | 387.3 | 98/99 |
| Relational /5T | 428.8 | 432.0 | 141/142 |
| Relational /5D | 405.4 | 407.9 | 98/99 |

Relational5T process transport used430.1MiB parent plus5.7MiB child high-water;
these are separate process maxima, not a simultaneous peak sum. Startup/model
high-water was approximately346.5/352–354MiB. Imports and padded attention dominate;
these small graphs cannot establish large-graph memory scaling. The standalone
bridge retained approximately16.65MiB RSS across 40 create/destroy cycles, increasing
only 16KiB between the first and fourth ten-cycle samples. This is a bounded
retention probe, not proof against every lifetime leak.

Validation:38 unique focused Python cases,17 native unit/reevaluation cases and
the native consumer shared-parent test passed, as did whole pinned Ruff,
native/bridge Clippy and formatting, actual CLI examples and standard-library
isolated deployment. During the original local review, exact documentation
qualification remained incomplete because Furo was unavailable. Parsing and alternate-theme HTML completed with older
MyST5.1.0/Sphinx9.2.0, but warnings-as-errors failed on two unchanged cross-references
(`build_your_game` → `getting_started#install`, `recovery` → the API refresh
section); the alternate theme also rejected Furo options. No new guide warning
was reported. No theme or package was installed. Exact hosted R16/R17 HTML/CI
qualification uses the ordinary pinned documentation workflow. At integration,
the two links were corrected to explicit Sphinx references; the available local
source/reference build now passes without suppressing warnings or changing pins.

Implementation commits: `3b49a3c` (explicit policy), `54aaef0` (bridge), `aae3450`
(Transformer path); `7214e11` restores the R14 measurement lifecycle. Exact timing
receipts use clean source `7214e11`; unchanged-code tensor/trajectory verification
uses `a64ee81`. Artifact digests and model contracts match. Evidence stays in the
existing workspace `audits/anemone-rust-r7-20261227`: `r17-*-gc-isolated.json`,
`r17-*-final.json`, `r17-memory.jsonl`, `r16-r17-contracts.xml`,
`r16-r17-validation.jsonl`, and `r16-isolated-cp314/receipt.json`. The focused
remeasurement script verifies that only the benchmark lifecycle changed, reuses
verified tapes/contracts and compares final graphs again. Original failures and
pre-correction timings remain labelled and retained. No observation here is an
end-to-end Bootstrap speed claim.

At handoff, default Anemone is `c3df076` after P's independent test-only Parsley
adoption. This proposal retains reviewed base `c4a4885`; the two intervening
dependency declaration lines are outside its changes and should be reconciled at
authorized integration. Python 0.9.1 candidate `9932549` remains unchanged.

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

H's `SearchBackend` already supplies the application boundary; reuse it rather
than inventing another backend registry. Its Integer learning task is **not**
exposed by the current Morpion-only bridge. The smallest additional consumer
would wrap Atomheart integer transitions with application state `(value, steps)`,
terminal return `-steps`, and the existing depth transformation. Both fields must
participate in identity. Expose bounded growth, detached ordered observations,
atomic accepted predictions, future-only replacement, settled recovery and actual
recommendations through the same native engine. The distinguishing fixtures are
the two paths4→2→1 versus4→3→2→1, parallel2→1 actions, nonzero starting steps and
cold continuation. This is a proposed R18 delivery boundary for H, not claimed
R16/R17 Integer interoperability or a prerequisite for H's Python work.

Completion: ordinary and refused/stale windows, same-observation suppression,
equal-score provenance, model replacement, source-change refusal, settled cold
recovery and subsequent decisions match under the named scalar profile. Select one
optional in-process bridge only after that evidence; batching scientific acceptance,
wheel matrix, production switching and any larger measurements require their own
review. No Bootstrap rewrite, historical migration or live-runtime prerequisite.


## Lazy audited Python public-ID registry

Tracked Chipiron reevaluation asks for the public-ID lookup before Anemone applies
updates, for direct and blended paths. `Descendants` now lazily retains that map;
existing registration/removal maintains it, bulk replacement invalidates it, and
checkpoint restore starts cold. `TreeExploration._nodes_by_public_id` returns a
read-only borrowed mapping under exclusive owner execution. Its iteration is not
a scientific traversal-order contract, and it is not an immutable snapshot.

Public node IDs and nested registries remain mutable, so every request still audits
all resident nodes with a visited-ID set, including unrequested nodes and balanced
aliases. Mismatch reconstructs atomically, duplicates refuse with the existing
error, and interrupted audits clear the map. Missing-depth refusal remains before
ID validation. Warm calls eliminate full dictionary/node-list reconstruction; they
do not become O(requested IDs). Retained map and transient audit set are O(N).
`tests/test_public_node_lookup.py` exercises actual growth, removal/replacement,
public corruption and interruption. The paired Chipiron consumer test protects
complete outputs and rejects the old two-build behavior; cold recovery remains an
independent check. Candidate source is not a released dependency.

Native `Search` already has private ID-indexed node storage and graph-fenced handles;
its existing selected observation API and PR125 work guards remain unchanged.
They protect K materialized rows, not all physical-frame or internal work. No new
native registry, sampler, mutation journal, wire format or scheduling policy is
introduced by the Python lookup reuse.


### Explicit strict public-ID ownership

`runtime.tree.descendants.enable_strict_public_ids()` is optional owner-only
admission. It performs a complete audit, detaches escaped layer/count dictionaries,
checks supported concrete bindings and seals node ID/depth plus wrapper binding.
Queries then borrow the existing map without an N-node audit. Public registry
views expose `Mapping`; legacy runtime dictionaries remain mutable and audited.
Custom nodes/registry subclasses refuse strict admission rather than claiming an
unproved fast capability. Scientific values and physical handles remain independent.

Existing registration/removal maintains membership; Growth preflights duplicate
IDs before publishing links. Interrupted membership or endpoint writes refuse fast
reads until the owner is discarded/restored. A failed partial seal never enables
the capability. Cold restore independently validates IDs and bulk-populates its
fresh owner before optional admission; no trusted warm flag is serialized and
admission does not materialize lazy physical states. Direct strict bulk replacement
refuses; a fresh validated owner is required. Private reflective mutation is outside
this capability and is not claimed to be detected in O(K).

`tests/test_strict_public_node_lookup.py` protects 100-ID requests at several N,
ID-read/traversal bounds, aliases, rebinding, custom/duplicate refusal, transpositions
and interruptions. Both full-audit and missing-interceptor test-only bypasses must
fail their respective guards. Chipiron retains actual direct/EMA and complete
Dataset-byte/cold-recovery comparisons. Native indexed/selected observations are
unchanged. Measure cold/maintenance/memory and total consumer cost before adopting
a default; fewer ID visits alone are not end-to-end speed evidence.


### Strict registry cost boundaries

The bounded engineering comparison used CPython 3.14.10, one CPU and two fresh
observations per registry arm. The prior arm is the audited registry before strict
ownership; the candidate is measured both audited and explicitly admitted strict.
Each fixture contains concrete nodes, state handles, small tag-bearing states,
ID strings and registry containers. It is not a full game/search graph.

| Nodes | Candidate strict admission CPU | 20 warm requests of 100 IDs: audited / strict CPU | Complete admitted traced fixture |
| --- | ---: | ---: | ---: |
| 10,000 | 0.0044 s | 0.048 / 0.0002 s | 5.68 MB |
| 100,000 | 0.054 s | 0.706 / 0.0002 s | 60.65 MB |
| 500,000 | 0.306 s | 4.593 / 0.0003 s | 296.92 MB |

The strict request visits no population entries; a test-only complete-audit bypass
returns the same IDs but fails that work bound. Register/remove/reinsert operations
maintain the same map. Allocation tracing runs separately from timing and starts
before constructing the complete fixture. At 500,000 nodes, uninstrumented strict
admitted RSS is about 365 MB; tracing raises peak RSS to about 866 MB. Neither the
extra identity slot nor a shallow container sum estimates full application memory.

There is a default-mode cost: the extra slot adds eight bytes per structural node,
and write guards run even before strict admission. At 500,000 nodes, construction
CPU is about 1.31 s in the prior arm versus 2.04 s in candidate audited mode; traced
retained allocation rises by about 4 MB. Warm lookup savings do not erase this
cold cost for workloads that never use the capability. No global strict activation,
throughput claim or larger game-graph admission follows from these measurements.


A separate installed consumer comparison grew a legal 10,018-node Morpion graph
(693 settled steps, including 13 steps without births), saved it, independently
restored it and applied 100 actual CPU-model predictions through the tracked direct
and EMA consumers. Two observations per arm and blend mode preserved complete
checkpoint, value/provenance and selected Dataset bytes. The old/audited arms visit
20,036 registry entries per apply; strict visits zero. Mean apply CPU across both
modes is about 85 ms versus 78 ms, while the complete process remains about
50.6–51.2 s CPU across arms. Growth takes about 21.5 s, the complete reevaluation
producer about 6.35 s and Dataset derivation about 12.4 s. Peak RSS is about 734 MB.
This supports the lookup work bound, not an end-to-end throughput improvement.

The consumer composition includes the real independent indexed reader, model and
backup algorithm; it excludes managed queue admission, acknowledgement and a live
scientific launch. A retained value-only checkpoint could be restored, but its
Growth continuation correctly refused missing managed resource/outcome authority;
that refusal was preserved. The ordinary fixture explicitly raises only its branch
budget, without bypassing admission on the retained source. Real application sizes
100,000 and 500,000 were not admitted. Timing candidates include previously held,
disabled mutation-receipt/sampler work; isolated integration needs its own source
and installed correctness checks. Native scale performance is unmeasured.


### Opt-in population positions and direct-write observation

An explicit strict Python owner may call
`Descendants.enable_population_cursor(capacity=...)`. Cold admission traverses its
existing ID map once and retains a bounded ordered list of identifier/weak-reference
slots. This is traversal bookkeeping, not a second ID map. `PopulationCursor`
returns immutable pages and advances only on a matching ACK; cancellation advances
nothing. A fixed high-water pass finishes independently of later births and hot
lookups. Removals/replacements consume absent positions, and transposition links
are not births. Overflow refuses pages without stopping scientific Growth; explicit
readmission creates a new epoch. Cold restoration never inherits cursor authority.
No accepted Dataset or persistent event protocol is introduced.

The concrete evaluation can separately bind one direct-value observer. Supported
assignments notify before mutation; structural and wrapper rebinding/deletion then
refuse. This grants no permission to alter values and changes no evaluator or backup
algorithm. The consumer must decide whether a notified write is scientifically
accounted for. Failed registry notification invalidates strict reuse. Custom types,
private reflective mutation and other scientific fields are outside this capability;
consumers retain full validation unless their complete write boundary is established.
Chipiron uses the observer for an opt-in dirty-provenance check against a complete
shadow oracle. Default nodes have no bound observer.

The new Python cursor is not a native engine feature. Rust already owns indexed
nodes and revision-fenced selected observations; its independent cold validation
and existing consumer tests remain required. See `tests/test_population_cursor.py`
for bounded pages, cold/gap/ACK refusal, real transpositions and a full-scan negative
control. Capacity is a hard slot count, with Python-object overhead measured
separately; no large-application or throughput gain is inferred.
