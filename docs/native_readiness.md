# Chipiron shadow readiness: R18–R20

Native Anemone now exercises actual Chipiron Morpion Growth through the optional
bridge. Python owns scientific observation identity, EMA and acceptance. The
native implementation owns its graph, transitions, selection and backup. This
is a locally reviewed experimental path; it does not activate a production backend.

R16–R17 merged in [Anemone PR117](https://github.com/victorgabillon/anemone/pull/117),
commit `a197710`. Required Python/type, native/bridge and documentation checks
passed before and after the merge. Explicit Sphinx labels fixed the documentation
qualification issues without suppressing warnings. The independent Python 0.9.1
candidate remains `9932549`; no package version, tag or release changed.

## The application boundary

The isolated Chipiron example is `examples/native_shadow/`. Its construction-only
`ControlledRunner` subclasses the existing Morpion runner to supply a 5T/5D root,
controlled branch order and recorded random streams. Growth, model activation,
reevaluation application, codecs and rollout resource handling remain the actual
production implementations. There is no second Bootstrap loop.

| Responsibility | Owner |
|---|---|
| Weights, real linear/MLP/Transformer models, scalar/batch numerical profile | Chipiron/Coral |
| First-discovery physical evaluation frame | Graph discovery; preserved across the bridge |
| Observation identity, repeat suppression, stale rejection, EMA alpha 0.1 | Chipiron `GrowthPredictionOrigins`, reevaluation and EMA machinery |
| Accepted direct update | Already depth-scaled binary64 operand; native bridge does not blend or rescale it |
| Graph topology, shared parents, direct/tree/effective values, propagation | Each independent Anemone implementation |
| Native ticket/handle lifetime | Native epoch, evaluator generation and ordered request token |
| Scientific publication, accepted model and recovery authority | Application; never exercised by this shadow |

The adapter reads current Growth, runner, `reevaluation_patching`,
`prediction_origin_tracking`, `prediction_ema`, `live_growth`, activation and
recovery paths. The production provenance guard correctly rejects a development
source overlay that differs from its qualified installed package set. The example
therefore records **unaccepted shadow events**, reusing the existing origin
constructor and receipt/EMA validators. It never pretends that a source comparison
qualifies scientific publication or a complete Bootstrap recovery cut.

The cold shadow envelope retains the real graph checkpoint, observer fields,
model digest and all three RNG states. Native recovery retains graph state and
draw cursors, allocates a fresh public epoch and rejects old handles. Model-only
activation changes future evaluation and generation without rewriting stored values.

## What is demonstrated

The focused matrix passes 14 geometry cases and three additional buffered cases:

- 5T and 5D; actual loaded linear, MLP and entity Transformer models; all-child
  opening and one natural value-only selective rollout.
- Original physical frames, canonical identities, incoming parents and ordered
  action edges. Linear 5T includes genuinely shared positions.
- Nonzero EMA 0.1, mandatory decreases for linear/MLP, repeated-observation
  suppression and stale model rejection. Every graph value slot is compared.
- Exact terminal protection, estimated-direct refresh beneath a complete proved
  tree, and propagation through every shared parent.
- Paired uninterrupted/cold continuation through two subsequent decisions,
  including RNG event histories, physical states and stale native handles.
- Owned handcrafted/entity/relational buffers fed to the same actual scalar
  regressor, with graph values matching the existing binary64 comparison contract.

These are **controlled comparisons**, using canonical-parent representative birth
order and typed tapes from the actual Python trajectory. ONE_PLY's LIFO consumption
requires reversing its comparison inventory; selective opening uses its ordinary
forward inventory. This does not claim that independent seeds yield identical
trajectories, or that production ordering was changed. Topology, identities, decisions, ordering and
certainty compare exactly; cross-language binary64 scores use the existing R8
absolute tolerance of 1e-12 (zero relative tolerance). Input tensors and raw
prediction windows compare exactly. Accepted EMA operands are forwarded unchanged;
within-owner checkpoint digests are exact. A score tolerance never excuses a
changed decision or proof. Broader independent trajectory evidence remains separately identified in earlier reviews.

## Why Transformer speed was limited

R17 accelerated the graph but reconstructed Python geometry and used Python token
conversion for every evaluated position. That work dominated these small models.
R19 implements only the existing default entity25 and directed-relations-v1 input
recipes beside the optional consumer, not in the generic engine or Coral.

The encoder preserves binary64 feature arithmetic followed by one binary32 cast,
GLOBAL/DOT/EDGE/MOVE order, raw legal moves, sorted unique relation triples,
validity column 24 and deterministic token truncation. It returns owned contiguous
float32/int64 buffers plus row offsets. Torch views those buffers; the same model,
masks, padding and chunk recipe still perform inference. No graph borrow crosses
the boundary and no handwritten unsafe code is introduced.

The default-schema differential checked 178 cases, 22,306 entity rows and 57,716
relation triples, including both variants, all eight symmetries, custom/empty and
terminal states and truncation. All tested float32 bits and relation order matched.
Four maintained bridge cases additionally compare scalar and batch input/prediction
windows, whole graphs, cold continuation and buffer lifetime after graph changes.
Nondefault schemas remain on the existing Python geometry path; buffered mode
refuses them explicitly. Model identity is unchanged only because identical input
and invocation contracts are preserved, not merely because values are close.

## Controlled R19 measurements

One timed sample per row on CPU11, Torch strict-math 1/1 threads, synthetic weights,
cache disabled. Before timing, every implementation independently verified exact
ordered inputs/predictions and complete graphs on the same within-profile tape.
Growth is one selective decision; complete totals additionally include refreshes,
snapshot/restore, two subsequent decisions, model setup, graph export and cleanup.
Scalar and batch are separate contracts and are never compared as equal traces.

| Model / variant / profile | Python Growth ms | Native geometry ms | Native buffers ms | Python / buffers | Complete total ratio |
|---|---:|---:|---:|---:|---:|
| Entity / 5T / scalar | 229.3 | 193.4 | 81.5 | 2.81× | 2.69× |
| Entity / 5T / batch | 224.4 | 189.5 | 84.4 | 2.66× | 2.36× |
| Entity / 5D / scalar | 60.0 | 47.8 | 18.9 | 3.17× | 2.19× |
| Entity / 5D / batch | 54.3 | 42.9 | 13.7 | 3.97× | 2.25× |
| Relational / 5T / scalar | 279.6 | 246.3 | 98.4 | 2.84× | 2.62× |
| Relational / 5T / batch | 298.3 | 265.3 | 121.4 | 2.46× | 2.44× |
| Relational / 5D / scalar | 68.9 | 56.7 | 23.5 | 2.93× | 2.12× |
| Relational / 5D / batch | 64.1 | 52.2 | 18.3 | 3.50× | 2.15× |

For relational 5T scalar, Python token conversion took 127.7 ms and native
geometry still spent 130.5 ms in that converter. Native buffers reduced encoding
to 5.53 ms and decoding/views to 0.19 ms. Native physical-frame reconstruction was
8.13 ms, search advance 2.72 ms, backup 0.039 ms, and actual Torch inference
78.4 ms. Boundary timing includes native computation; it is not pure crossing
overhead. Nested counters must not be added together.

After this change, inference accounts for roughly 80% of that 98.4 ms Growth.
The former roughly eightfold handcrafted-model result is therefore not a sensible
Transformer target without changing another dominant cost. Relational batching
here is slower than scalar (101.8 versus 78.4 ms inference): larger padded dense
attention shapes outweigh fewer calls. This evidence does not justify replacing
Coral or silently changing batching/numerical contracts.

Finalization is material: explicit cyclic GC alone took about 0.18–0.20 seconds in
this small harness. It is included in complete totals. These single samples and
small graphs establish a bottleneck and a concrete improvement, not a universal
speedup or production Bootstrap throughput guarantee. A preliminary contended
sample is retained but excluded from the table.

## R20 scale and bounded recovery

The matched scale driver uses actual Chipiron Growth, scalar real linear/MLP
models, native buffers, 512 proposed reevaluations and two cold continuation
decisions. Every accepted update changed its score downward (505 for the selective
MLP case, with seven exact nodes protected; 512 in each linear case). Full canonical
graphs, selected node/depth, cumulative edges and within-owner cold checkpoints
matched under that explicit contract. Source and extension identities remained stable during each run.

| Workload / attained nodes before continuation | Python Growth s | Native Growth s | Ratio | Native snapshot MiB | Full two-owner witness s |
|---|---:|---:|---:|---:|---:|
| 5T linear all-child / 1,012 | 2.788 | 0.247 | 11.28× | 1.41 | 9.13 |
| 5D linear all-child / 1,003 | 2.918 | 0.314 | 9.28× | 1.47 | 9.76 |
| 5T MLP natural rollout / 1,000 | 5.689 | 0.475 | 11.97× | 2.28 | 17.43 |
| 5T linear all-child / 10,004 | 39.096 | 3.616 | 10.81× | 19.25 | 101.27 |
| 5D linear all-child / 10,004 | 38.266 | 3.275 | 11.68× | 17.77 | 94.35 |

These are pre-lazy-frame R20 measurements (`40e5f5e` / Chipiron `a992cfd1`). At
10k, Growth produced about 256/261 new nodes per second in Python and 2,767/3,054
in native execution for 5T/5D. Python Growth includes actual application observation
tracking; native timing includes graph/feature/inference work, but not a second
scientific ledger. The ratio is not a prediction of complete Bootstrap acceleration.

At 10k, Python evaluation took 26.1/25.8 seconds, expansion 5.46/4.88, propagation
4.31/4.56 and selection 2.64/2.62. Native handcrafted encoding cost 1.87/1.72 seconds;
frame work 0.95/0.78, advance 0.46/0.42 and backup 0.014/0.011. Counters are nested.
Model-only activation took 39/33 ms in Python and 1.6/1.5 ms in native execution.
Native application of the already accepted 512-value patch took about 2 ms; Python
prediction plus EMA/sealing is different work and must not be used as its speed ratio.

Recovery and finalization were measured, not hidden. Python graph/observer save
cost 4.45/3.62 seconds; native binary serialization about 32/33 ms. Python cold
restore took 2.23/2.18 seconds versus native 1.69/1.52. The native graph is uncompressed;
Python uses compressed graph JSON plus a separate observer. File sizes are therefore
not equivalent representations. Whole-witness peaks reached 783 MiB, including
Torch, retained Python conformance output and both owners at different phases.
This does not establish a per-backend memory ratio.

The first two native post-restore decisions initially took 0.827/0.668 seconds,
versus Python 0.165/0.138. Native counters attributed 0.815/0.657 seconds to eagerly
reconstructing every physical-frame mapping. The bounded follow-up replaces that
scan with iterative reconstruction along only requested first-parent discovery
chains. The existing per-node frame cache becomes optional; no second authoritative
state or persistent cache is introduced. Shared-parent/physical-frame recovery and
a focused no-sibling-reconstruction regression pass.

The post-change 10k 5T witness (`f5cef75`) again matched every selected decision,
accepted EMA operand, complete graph and both post-restore expansions. Frame work
on cold continuation fell from 815 ms to 10.3 ms; the two decisions fell from
827 ms to 22.7 ms. Cold restore itself remained 1.66 seconds: its validation still
checks all states/transitions. Warm native Growth measured 3.95 seconds versus
3.62 before, with several phase counters higher; this single pair cannot separate
cache/allocation effects from host variation. Do not claim a warm-speed improvement.
The complete two-owner witness changed from 101.27 to 99.30 seconds, illustrating
why a large phase improvement need not dominate total application work.

The complete witness additionally includes every comparison export/hash, actual
checkpoint IO, shadow seals and cleanup. Shadow seals alone took about 13.0/12.2
seconds at 10k because this experimental evidence path hashes the whole canonical
graph. That cost is reported, not confused with production durable-publication cost.
The paired 100k witness was not admitted: conservative extrapolations from complete
10k cases were 1,563/1,460 seconds, above the 600-second per-case bound. This is a
measurement-harness bound, not proof that native 100k Growth is infeasible.

A separately labelled **independent native** linear 5T probe used native ChaCha
streams seeded with `[23; 32]`; it is not a Python speed comparison. It progressed
through 1,003 and 10,005 nodes to **99,993 nodes / 131,248 edges** in 43.36 seconds.
The next complete opening correctly returned `InitialBatchRefused` at the 100,000
node bound. That is near-100k capacity evidence, not an exact 100k attainment claim.

Its uncompressed snapshot was 216,033,381 bytes (206.0 MiB), serialized in 0.447
seconds; validated cold restore took 18.27 seconds. Settled and restored graph
digests matched exactly. At capacity, both warm and cold subsequent calls refused
identically; these are **refusal continuations**, not two admitted expansions.
The paired 10k cases supply the admitted continuation evidence.

Native Growth RSS was about 935 MiB including Torch and the actual model. The
complete validation witness peaked at 3.15 GiB process RSS (3.16 GiB sampled
combined RSS), because full JSON graph export/hash materializes Python objects.
Four full graph digests consumed roughly 77 seconds; the complete witness took
140.43 seconds excluding interpreter import/startup. This points to a detached,
bounded inspection interface before large production adoption, not to dropping
recovery validation. Snapshot capacity and restore work are already material.

Two retained capacity-probe attempts corrected harness interpretations: a valid
opening containing only transpositions was initially mistaken for exhaustion, and
the expected `InitialBatchRefused` capacity response was initially unclassified.
Neither is treated as completed 100k evidence. The final attempt handles both
explicitly and preserves all earlier receipts.

All measurement attempts, including the initial metrics-property error, remain
preserved. One supervisor owns the operation and checks CPU11 affinity, a ten-minute
case limit, thirty-minute aggregate allowance, 6 GiB combined sampled RSS and
2 GiB aggregate output. No correctness failure is followed by an automatic larger
case. The initial paired programme used 255 seconds including the failed attempt
and retained 57.8 MiB. Including every follow-up and harness correction, total use
was **554.5 seconds and 292.7 MiB**, within the same allowance. All owned
measurement processes completed; CPU11 is released.

The consumer retains explicit defaults of 10,000 nodes, 30,000 edges and 16 MiB
snapshots. Reviewed opt-ins allow at most 100,000 nodes, one million edges and
256 MiB snapshots. Requests remain at most 4,096 positions; entity/relational input
buffers are capped at 16 MiB and token capacity at 1,536. Existing attention and
batch input guards remain in the Python evaluator. Capacity is a bound, not a
promise that every machine or application can use it efficiently.

The version-2 consumer envelope is `ANMCNS02`, a little-endian metadata length,
bounded JSON metadata and the unchanged binary native graph. This avoids JSON
integer arrays around every graph byte. The version-1 reader remains bounded to
16 MiB. Restore checks model/numerical identity, envelope/core capacity agreement,
codec, topology and game transitions; validation was not removed for speed.
Focused tests cover malformed/truncated/trailing data, incompatible capacity and
legacy reads. This is native settled recovery, not Chipiron's durability system.

## Run the examples

Use the existing compatible development environment and explicit sibling sources.
Ordinary Python installation remains independent of Rust. Build the optional
extension using the [existing offline instructions](native_interop.md); no package
installation or publication is part of this proposal.

From the isolated Chipiron source, with `PYTHONPATH` containing its `src` and the
Anemone, Atomheart, Valanga and Coral source directories:

```sh
python -B -m examples.native_shadow.run \
  --anemone-source /path/to/anemone \
  --extension /path/to/libanemone_native_consumer.so \
  --output /new/shadow-case --variant 5D \
  --model transformer --opening selective_natural
```

The output must be new; only synthetic model bundles are created. The scale driver
uses the same options plus `--target 1000|10000|100000` and `--max-seconds`, supports
linear/MLP, and enables native buffers by default. It requires external resource
supervision; its logical deadline alone does not enforce RSS or total allowance.
Do not treat the example command as permission for a scientific run.

From Anemone, reproduce the small buffer comparison with:

```sh
python -B -m examples.native_consumer.buffer_compare \
  --model relational --variant 5T --steps 1 --repeats 1 \
  --extension /path/to/libanemone_native_consumer.so --output /new/result.json
```

## Recommended adoption sequence

1. Review the local Anemone commits for accepted binary64 patching, bounded binary
   recovery and default-schema buffers. Integrate with ordinary targeted native,
   optional-bridge and documentation CI when authorized. Preserve the independently
   releasable Python 0.9.1 candidate; its publication remains deferred.
2. Review the isolated Chipiron example against the resulting C/H main. Its only
   changes are experimental examples and opt-in tests. No production imports,
   package pins, runner defaults, B3 paths or scientific artifacts change.
3. Before a selectable backend, expose the real observation planner's smallest
   detached-node view: logical identity, depth, direct/tree/effective slots,
   certainty, physical frame, generation and ordered parents/edges. Today its
   attachment to Python node objects is a genuine integration constraint. Adapt
   that seam once; do not copy the EMA ledger or invent native scientific policy.
4. Add an explicitly experimental backend choice at the existing search construction
   boundary, defaulting to Python. Reuse H's `SearchBackend` operation shape where
   applicable: grow, detached observe, activate evaluator, apply accepted updates,
   same-backend save/restore. Internally the native adapter drains evaluation
   requests. Missing optional extension or unsupported feature profiles fail clearly;
   ordinary Python users never import it. Native snapshots remain backend-specific.
5. Qualify actual installed producer identity, application acceptance and complete
   recovery before any production activation. Preserve optimizer/model/application
   authority in Chipiron. A separately authorized acceptance witness is needed;
   the unaccepted shadow cannot substitute for it.

Recommend this narrow observation/backend seam as the next scope. Keep Integer
integration coordinated with H as a separate consumer; it is not delivered here.
Defer another inference framework, concurrent graph mutation, broad feature caches
and a second Bootstrap implementation. Address the measured scale limits before
claiming 100k-node application readiness.

The final read-only Chipiron main check was `ffb40b3c` (a documentation-only
successor of the tested `ff0fde05` base); the relevant production source was
identical. C/H changes beyond that identity need their own reconciliation. Do not
promote the experimental shadow event envelope into production or relax the
installed-producer guard: production must use the existing accepted closure.

## Reviewable local changes

Anemone implementation commits are `f42e72d` (accepted binary64 patches),
`7d9b4ce` (bounded binary envelope/capacities), `45bbf12` (entity buffers) and
`f5cef75` (lazy recovery frames). `40e5f5e` reconciles the already merged R16–R17
main without rewriting reviewed identities. Chipiron commits are `591451ad`
(actual shadow), `768b2d74` (scale driver) and `a992cfd1` (metrics/progress receipt
correction). Later documentation commits consolidate this review. Both feature
branches remain local and independently reviewable; no production adoption is implied.

## Evidence and limits

R18 tests are opt-in and need explicit source/extension paths; they skip on ordinary
Python-only installations. Rust formatting/Clippy, focused bridge/refusal/recovery
checks, entity differential checks and source Ruff checks passed. These local
checks are not installed package qualification or future integration CI.

Portable source receipts record actual imported paths, revisions, dirty-diff hashes,
extension hash, models, numerical profile, typed tapes and complete graph comparisons.
Retained local evidence is under `audits/anemone-rust-r7-20261227/`:
`r18-shadow-{matrix,buffers}.log`, `r19-entity-differential.log`,
`r19-final-{transformer,relational}-{5T,5D}.json`, native/envelope check logs and
`r20-scale-approved*/receipt.json`. Failed attempts remain preserved and count
against the allowance. The shared coordination handoff records ownership and holders.

No package release, Chipiron publication, production activation, B3 access,
historical migration, training or scientific launch occurred. Native Valanga,
Atomheart and Anemone remain independently usable without Python or Torch.


## Bounded scientific observations (R21)

The optional development bridge exposes `source()`,
`observation_page(epoch, revision, start, limit, ...)` and
`observation_nodes(epoch, revision, ids, ...)`. These read the existing native
arena; they never create a second graph. Page order is creation ID; selected
queries preserve the requested order. Each response repeats its source fence.
Callers must reject a changed source before using a prepared cohort.

Rows carry depth, separate direct/tree/effective values and certainty, effective
source, opening completeness, terminal evidence, prediction/evaluator/PV
revisions, and ordered incoming/outgoing edges. Parallel edges remain distinct.
`include_edges=False` omits adjacency and skips its traversal. State geometry,
first-discovery physical geometry and principal variations are independently
optional; scalar-only reads do not reconstruct those payloads. Application
Dataset ordering and scientific provenance remain consumer responsibilities.

A page is limited to 4,096 rows and 16 MiB. Requested PVs have a separate 4,096
edge limit. A wide response fails rather than silently truncating evidence.
Queries require settled evaluation and the exact epoch/revision. Mutation
attempts conservatively invalidate a fence. Equal-score prediction writes still
advance each node's prediction revision. Model-only activation preserves old
values and their evaluator identities. Cold restoration preserves those node
revisions and allocates a fresh public epoch; consumers must supply a fresh
session namespace across processes (for example a UUID).

These are experimental Morpion bridge DTOs, not a production scientific
acceptance protocol. The independent Rust search API remains unchanged and
requires neither Python nor Torch. `consumer_observation` covers native bounded
reads/fences; `test_native_observation.py` additionally exercises the actual
optional PyO3 transport when `ANEMONE_NATIVE_EXTENSION` is explicitly supplied.

## Real learning-cycle comparison (R22–R23)

The local Chipiron `examples/native_shadow/learning_cycle.py` and
`learning_compare.py` now compose actual Growth, the compact canonical Dataset
sampler, descendant-derived D supervision, two-candidate PyTorch Training,
held-out incumbent comparison, model-only activation, EMA 0.1, backup, another
Growth phase and cold continuation. They reuse the application computations;
they do not implement a second production Bootstrap scheduler. The runnable
commands and source-environment requirements are in that example's README.

Each backend owns one graph. The Python baseline uses its real runner and origin
hooks. Native search supplies bounded detached observations and persistent direct
write receipts; Chipiron retains EMA, model/optimizer ownership and provenance.
The shared Dataset reads all scalar contracts and only reconstructs selected
training states. Certificate extraction still traverses physical state payloads;
that separate cost is included below, not hidden as diagnostic work.

### Verified bounded work

Two controlled cases use eight Growth operations, two actual learning rounds and
four intervening Growth operations. The two linear candidates each retain their
own Adam history (`0 → 6 → 12` optimizer steps), including the losing candidate.
A settled checkpoint after round one retains all candidate bundles, optimizer
files, Dataset, certificates, origins and RNG policy. A separate process restores
it and repeats the next Growth and learning interaction. Python and native each
pass this cold comparison. Morpion's existing per-round/candidate seed reset is
unchanged; it is not Integer's continuing candidate RNG policy.

| Controlled case | Final nodes | Terminal certificates, rounds 1 → 2 | EMA stores changed, rounds 1 → 2 |
|---|---:|---:|---:|
| 5T, all children | 241 | 0 → 0 | 128 → 0 (repeat suppression) |
| 5D, selective natural rollout | 679 | 8 → 12 | 125 → 125 |

The 5D first refresh includes a decrease. Both cases match graph topology,
parallel edges, physical Dataset frames, values/certainty, descendant labels,
ordered samples, held-out membership, decisions, candidate weight and Adam file
hashes, certificates and subsequent selections. Maximum observed difference in
graph scores and Dataset targets is **0.0**; the inherited R8 comparison ceiling
remains absolute `1e-12`. These are shared typed decision tapes, not independently
seeded trajectory claims. Earlier R22 5T counterfactual evidence also shows that
learned activation/reevaluation changes subsequent selection from the same saved
RNG state; a finite 5D counterfactual did not change its next four choices.

The 5D second validation-population hash differs for a valid representational
reason: its target-confidence payload contains interned origin indices. Old and
new `growth_birth` origins occupy opposite table slots because their actual
artifact/evidence hashes differ. Each original Dataset extraction hash and
validation-population hash is verified against its own full payload. Comparison
then resolves the origin index to kind, exact model-weight identity and numerical
recipe, and compares exact held-out indices and the full scientific row content.
Original provenance and receipts are retained; they are not rewritten to force
identical hashes. Cross-backend checkpoint migration is still unsupported.

### Measurements and limits

One sample per case, CPU 11, one Torch intra/inter-op thread, strict CPU numerical
profile, existing CPython 3.14.10 / Torch 2.16.0+cpu, optional native release bridge.
Training uses 64 rows, two epochs and batch size 16. These are inexpensive
functional measurements, not confidence intervals or application-scale promises.

| Measurement | 5T Python | 5T native | 5D selective Python | 5D selective native |
|---|---:|---:|---:|---:|
| Growth, both phases, seconds | 0.450 | 0.056 | 3.004 | 0.286 |
| Dataset, seconds | 0.202 | 0.178 | 1.961 | 1.390 |
| Training, seconds | 1.215 | 1.214 | 2.065 | 2.063 |
| Reevaluation + finalization, seconds | 0.397 | 0.434 | 0.663 | 0.762 |
| Certificate extraction, seconds | 0.036 | 0.060 | 0.689 | 0.870 |
| Settled checkpoint closure, seconds | 0.204 | 0.007 | 0.397 | 0.015 |
| Cold restoration, seconds | 0.232 | 0.073 | 0.316 | 0.145 |
| Complete computational stages + cut/restore, wall seconds | 3.069 | 2.191 | 9.559 | 5.839 |
| Same stages, CPU seconds | 3.067 | 2.181 | 9.553 | 5.827 |
| Growth nodes/second | 534 | 4,285 | 226 | 2,369 |
| Peak process RSS, MiB | 377.2 | 381.9 | 412.3 | 411.6 |
| Checkpoint closure bytes | 240,498 | 430,701 | 521,116 | 1,291,178 |

The computational total also includes construction, incumbent comparison,
activation and certificate writing. It excludes imports and full conformance
graph diagnostics, whose timings are retained separately. The complete warm and
cold worker processes, including imports/output/diagnostics and the repeated
second learning round, take **11.10 versus 10.00 seconds** for 5T and **21.37
versus 15.91 seconds** for 5D. That is a different, explicitly repeated workload.

Growth improves **8.03× / 10.49×**; the computational cycle improves only
**1.40× / 1.64×**. Identical Torch learning remains dominant. Native reevaluation
and certificate projection are slightly slower here: application identity and
physical reconstruction costs remain. Peak RSS is dominated by the shared Python
and Torch process; these tiny graphs demonstrate no memory reduction. Native
cuts are larger: the experimental native graph/receipt closure and the compressed
Python checkpoint are different formats. Faster serialization does not imply
smaller output or production durability qualification.

Exact workload source is Chipiron `8798b524` and Anemone `ef801cf`, with the
later comparison-only correction for interned validation identities. Existing
local receipts are `r23-8798b524-5t-all`, `r23-8798b524-5d-selective` and
`r23-verified-comparisons.log` in the R audit holder. Both original comparison
failures were retained. No Training or Growth was repeated merely to recheck the
corrected identity comparison. Two focused actual-codec recovery/refusal cases
also pass after the shared finalization refactor.

### Adoption recommendation

Keep the current Python backend default. Integrate the reviewed R18–R20 example
in its reserved Chipiron slot; review the local R21–R23 source separately. The
independent Python 0.9.1 candidate remains untouched, and no package publication
is part of this proposal.

The smallest eventual production change is a factory-selected implementation of
H's existing search operations, plus bounded scientific observation access for
Morpion's population consumers. Search owns its graph, backup, evaluator requests
and backend-specific snapshot; Chipiron owns observation acceptance, EMA, candidate
training and application recovery. Keep the optional bridge import inside native
construction. Do not copy the Growth scheduler, export a full graph per operation,
or reproduce Python node objects around the Rust arena.

Before production adoption, reconcile with C/H's merged runner and source-fencing
contracts, qualify actual installed producer identities, and exercise the real
continuous acceptance/publication/recovery path. Current witnesses deliberately
use experimental source identities and a small explicit learning manifest; they
do not qualify leases, live-ledger acceptance, crash durability or B3. Learning
parity here covers linear candidates; actual Transformer inference is covered by
R18–R20, but Transformer training-cycle parity and larger learning populations
remain unmeasured. Remove unnecessary certificate state reconstruction before
considering an additional cache or another inference framework.

H6 Integer Reduction is now R's subsequent milestone, anchored to H's preserved
`search_backend.py` and Python fixtures at `27aa4f79`. It must preserve the
application objective, accumulated steps, parallel actions and nonzero offsets,
then demonstrate two learning rounds, individual Adam histories and cold next
learning. This transfer does not expand the Morpion parity claim above.
