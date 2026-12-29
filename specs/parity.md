# Bilingual support and contributor map

Python and Rust are versioned independently. Use the tables here for the current
support boundary. Subsequent R sections record evidence at each milestone.
A capability in a consumer does not imply the same API in the generic engine.

| Feature | Native 0.1 | Fixture/test |
|---|---|---|
| Immutable generic game integration | Supported; Valanga contracts | Integer integration, non-Clone example states |
| Layered exact identity, parallel edges, all parents | Supported | `search_contract`, diamond/parallel fixtures |
| Max direct/tree/effective values, decreases/completeness | Supported | Seven exact fixture, recomputation oracle |
| Terminal/forced certainty, best-path propagation | Supported; terminal outcome stays with game state | Exact tie/PV tests, terminal root tests |
| Uniform whole-layer proposals + ordinary branch limits | Supported named Python profile | `python-uniform.json`, both adapters |
| Complete initial admission | Supported for Python no-priority Uniform and native Uniform | Native refusal/retry and Python capability regression |
| Explicit node openings | Supported control interface | Exact seven-position trace |
| Deterministic best-action recommendation | Supported | Fixture action comparisons |
| AlmostEqualLogistic/softmax random recommendation | Unsupported | Python remains independently maintained |
| Ordered external predictions/native heuristic driver | Supported native protocol | Atomic response and driver-equivalence tests |
| Future-only evaluator replacement/explicit estimate patches | Supported subset | Provenance, stale-result and diamond tests |
| Two-player fixed-perspective minimax, Nim | Supported | Shared Nim optimal-set oracle; early wins, complete losses, PV/evidence tests |
| General multiplayer/non-zero-sum objectives | Unsupported | No implied multi-agent payoff contract |
| Ordered bounded reevaluation | Supported for the explicit refresh policies | [Dynamic evaluation](dynamic-evaluation-v1.md), generation and stale-reply refusal |
| Full prepared Python transactions | Python only | Native tickets have a narrower contract |
| Linoo: inverse/opened-count/alternating, effective priorities | Supported for single-agent maximum | Shared controlled-draw fixtures; incremental-vs-recompute oracle |
| Selective ALL_CHILDREN rollouts, uniform count allocation | Supported; natural or finite continuation, interruption | Stochastic graph tests, three independent RNG streams |
| RecurZipf/Sequool and other rollout allocators | Unsupported | No implied algorithm parity |
| Settled native snapshot/restore | Supported for codec-enabled games; integer reduction, Nim and Morpion supplied | Multiple-expansion continuation, fresh handles, malformed input |
| Python historical checkpoints/cold states/pruning/re-rooting | Unsupported | Native recovery is a separate format |
| Morpion 5T/5D, rooted canonical graph, raw/representative modes | Supported native Atomheart integration | Shared Atomheart rules fixture; every-parent replay, interior PV and recovery tests |
| Chess/Checkers | Unsupported native games | Atomheart-owned later work |
| Actor training and scientific publication | Outside the core | Application-owned |
| Parallel search | Unsupported | Serial deterministic graph owner |

## Optional consumers

| Surface | Shared behavior | Boundary |
|---|---|---|
| PyO3 | Ordered requests, labelled replies, cancellation and settled continuation | Optional [bridge](../docs/native_interop.md). Native core has no Python dependency. |
| Morpion model inputs | 5/10/20/41 handcrafted features and default entity25 buffers with supported relations | Keep the first physical discovery frame. Other supported schemas use Python conversion. [Input contract](morpion-features-v1.md) |
| Chipiron | Bounded learning, replacement, EMA, four-worker lifecycle and same-backend restoration | Python is default. Installed wheels and native pins have distinct identities. [Application support](https://github.com/victorgabillon/chipiron/blob/3433d364d0fd9364966ec5ca194e55a2539a4a1e/docs/architecture/native_morpion_backend.md) |
| Reproducibility | Matched typed draws, input order, action choices and evidence in controlled profiles | Production RNGs and snapshot encodings remain backend-specific. Equal integer seeds give no trajectory guarantee. |

## One feature, one coherent change

For search changes, review `src/anemone/`'s actual caller and nearest regression,
`rust/src/search.rs`, the [behavior specification](search-v1.md), this inventory,
the owned fixture and both fixture adapters. Update a shared fixture once, then
run both adapters. Preserve source-specific tests for capabilities that differ.
For game-rule changes follow Atomheart's ownership map; for vocabulary follow
Valanga's. Do not copy their specifications into Anemone.

Maintained features should normally update both supported implementations in one
repository feature PR. An explicitly experimental Python feature may stay Python
only; during native catch-up, record an unsupported row rather than silently
claiming parity or blocking the Python feature. Cross-repository contract changes
need a coordinated logical task and linked integration, not forced equal versions.

The [capability inventory](capabilities.json) is authoritative for Anemone.
It maps actual discovered extension points to support decisions, owners, reasons,
follow-ups, domains, numerical limits and evidence. `scripts/check_capabilities.py`
scans Python enums, literal aliases, scientific protocols, factories and public
entry exports, native enum/search/evaluation/RNG interfaces, and PyO3 methods.
Guarded signatures bind parameter/default/annotation/generic/decorator changes to
an explicit support decision, including new arguments on an existing method. New modules participate in
discovery; additions/removals require an explicit decision. Private implementation
changes and mathematical behavior still require regression tests and review.
See [contributor guidance](../CONTRIBUTING.md) for lane/input identities.

For each PR identify the affected contract and cite the comparison or the
documented exception. Updating an implementation that already passes the new
contract is unnecessary. The native job compares full search and evaluator traces
on relevant changes in either language. Chipiron exercises the optional model
and bridge tests at the revision it actually consumes. Verify that pin when
changing a consumer interface before claiming installed support.

On disagreement, retain the smallest case, classify numerical/profile/API differences
first, and compare the independent oracle and mathematical invariant. Correct an
error explicitly; do not mirror an unexplained Python defect to make tests pass.

R1 identified that Python Uniform lacked complete-admission rollback. The separate
integration fix adds `prepare_selection_rollback` for its depth cursor through the
existing protocol. Sufficient capacity accepts the entire ordered layer; refusal
restores selection before graph mutation. Both adapters now consume complete-batch
cases in `python-uniform.json`. Ordinary reversed trimming and existing Linoo
rollback remain unchanged; other selectors still require their own capability.

Routine evidence is targeted language tests and both small fixture adapters when
shared behavior changes. Native CI definitions pin exact compatible sibling commits;
publish those dependencies before integrating a dependent change. Existing Python
CI already discovers these tests. R1 validated locally and did not launch CI.
Do not introduce a mandatory performance suite, release qualification or three-way
release train for an ordinary behavior change.


R2 maintenance: `rust/src/objective.rs`, `search.rs` and `tests/minimax.rs` implement
fixed-perspective search; `tests/test_native_nim.py` consumes its shared search
fixture through Python's existing minimax stack. Compare Python proof/ordering
policies before changing evidence rules. Native ties intentionally differ in path
length preference; compare optimal sets where no shared tie rule is claimed.

Recovery changes require `rust/src/search/recovery.rs`, `rust/tests/recovery.rs`
and `recovery-v1.md`. Its state-codec producers live in Atomheart; the optional
trait lives in Valanga. No Python format compatibility or exact-evidence replacement
API is claimed. Shared search semantics still require both fixture adapters.

R3 adds game integration, not a second search engine. Atomheart owns geometry,
raw inventories, rooted symmetry, action witnesses, codecs and the bilingual
`morpion-v1.json` fixture. Anemone's `rust/tests/morpion.rs` checks raw and canonical
layer counts, parallel action edges, every incoming parent's legal witness,
original-frame PV replay and three-expansion restored continuation. A canonical
graph stores canonical successor geometry; a canonical key on an untransformed
state would be insufficient. The lines-count example uses a symmetry-invariant
evaluation profile. No equivalence to a coordinate-sensitive evaluator, Python's
representative string ordering, Python-seeded trajectories or scientific Bootstrap is
claimed. Valanga and generic Anemone source contracts are unchanged.

R4 adds single-agent Linoo and selective rollouts through the existing graph,
materialization and ordered evaluation protocol. See [stochastic contracts](stochastic-v1.md).
The shared `python-r4-policies.json` records actual Python policy populations and
unit/integer decisions; both adapters check 18 cases, including a numerical Zipf
boundary. Native differential tests independently rebuild and sort frontier
records; graph regressions cover patches, decreases, opening counts, certainty,
all parents, complete refusal, interruptions and restored next decisions.

Python production behavior is unchanged in R4; its Linoo introduction now correctly
names effective priorities. Python Uniform's previously fixed complete-admission
limitation remains covered by the R1 shared fixture. Native Linoo is single-agent
only; minimax still uses Uniform or explicit-node selection. Equal seeds do not
imply equal cross-language trajectories. Native numeric action order, Python repr
order and Morpion coordinate frames need an explicit shared ordering adapter before
claiming exact stochastic Morpion traces.


R6 changes Python Linoo's derived storage and candidate maintenance without
changing the shared policy contract. A single frontier-reference index replaces
per-selection whole-graph ID reconstruction; linear candidate validation and one
sort replace heap draining/reconstruction. Shared policy fixtures retain the
same controlled decisions, floating-point Zipf boundary and RNG semantics.
Checkpoint records remain ID-based and version-compatible. Refusal still drops
derived caches and restores the cursor and RNG before retry. Native code and
public Python objective, evaluation and selection semantics are unchanged.

R7 removes Python's transient complete-child context from child-local lookups.
Absent links and empty slots still return no child; parallel edges and shared
children retain their branch identity and ordering. The existing optional
state-free objective projection avoids lazy state resolution when supported.
This changes work performed, not values, proof rules, PV ties or random draws;
Rust remains independently implemented.

The parent backup runtime refresh reuses one existing complete decision ordering
for its best and second-best branches. It preserves generic comparator behavior,
including stable ties; it does not require a stronger ordering contract or alter
the all-parent dirty-ancestor scheduler and full-child fallback boundary.

## R8 controlled cross-language behavior

[Controlled search v1](controlled-search-v1.md) adds explicit source-only adapters
and a runnable paired comparison, reusing R4 typed tapes and Atomheart geometry.
Four 5T/5D cases compare ordered Linoo populations, complete initial batches, one
allocated natural continuation, actual path decisions/record witnesses, ordered
predictions, depth-qualified topology, all values/evidence and shared-child patches.
Each checks two subsequent steps after independent native/typed cold restoration.
Parallel-edge/existing-traversal, Integer Reduction and both-starter fixed-perspective
Nim cases use the existing game/fixture machinery. Compact expectations run in the
ordinary language CIs; the explicit paired command compares full transient traces.

Numerical score differences use a named binary64 tolerance. Equal optimal PV path
preferences, stored D4 frames and terminal raw opening flags are mathematical
compatibility classes, not silently imposed identical defaults. Unique optimal PVs
are exact and all cached PVs are checked for legality/optimality. Equal seeds,
shared historical snapshots, custom policies, minimax Linoo, dynamic evaluator
replacement and scientific Bootstrap are not newly claimed. No Python/Rust engine
source, default RNG, permanent index or binding is added by R8.

## R9 evaluator lifecycle

[Dynamic evaluation v1](dynamic-evaluation-v1.md) adds native bounded ordered
reevaluation through existing tickets, generation/revision fences and all-parent
propagation. Future-only replacement remains O(1) without pending work. Exact
nodes are preserved, malformed responses are atomic and retryable, and existing
snapshot v2 carries the required settled state unchanged. R8 adapters compare the
shared diamond and dynamic 5T/5D traces, including later selection and recovery.
Native frontier order, strict effective-exact filtering and revision tokens are
explicitly distinguished from Python's broader refresh/prepared-context contracts.

## R10 learning observations

[Learning interfaces v1](learning-interfaces-v1.md) reuse native node views and
ordered tickets, adding borrowed pending inputs and local parent/child iterators.
Selected observations and feature windows require no graph export, state cloning,
new index, Python callback or neural dependency. Response construction retains one
ordered prediction vector and bounds source consumption. Full atomic validation
still needs O(batch) storage; windowed feature memory is a separate bound. Features,
model identity, target selection and EMA remain application responsibilities.

## R11 independent learning application

The runnable [learning Morpion guide](../docs/native_rust.md#learn-reevaluate-and-continue-a-morpion-search)
connects the actual native engine to a tiny deterministic example-owned learner.

| Supported behavior | Evidence / boundary |
|---|---|
| 5T/5D canonical representative search | Complete initial openings; alternating Linoo; one natural continuation through existing edges |
| Four model/search interactions, then two after restoration | Ordered native predictions, bounded frontier refresh, unchanged activation and matching subsequent graph/model bytes |
| At most 8 rollout observations and 32 reevaluated positions per interaction | Borrowed three-feature recipe, actual remaining-return targets; no optimality claim |
| Changed search behavior | Controlled same-stream/rank intervention changes selected parent 4 → 1 in both variants |
| Physical record preservation | Independent reference replay, separate JSON actions/count; not a cached PV or estimate |
| Settled model + graph recovery | Example-owned versioned envelope; fresh public handles; native snapshot format unchanged |

The learner/feature recipe and envelope are examples, not additional base `Game`
requirements or Python learning parity. Historical model archives, asynchronous
training/EMA, neural inference, scientific publication and bindings remain
application/future work. No Chipiron, Coral or Python production source is changed.

## R12 real handcrafted inputs

[Morpion feature compatibility v1](morpion-features-v1.md) reproduces the existing
5/10/20/41 feature subsets outside the core engine. Fourteen positions, eight
rooted frames, both variants and exact binary32 inputs are shared fixtures.
Raw/canonical feature equality is explicitly **not** claimed: width/height and
directional channels transform. Core5 is invariant; other subsets and entity-token
inputs require an evaluation-frame policy. First-discovery frames preserve current
Python semantics; scientific canonicalization/averaging remains a separate choice.

## R13 actual neural-guided search

The optional [native neural guide](../docs/native_neural.md) runs existing Chipiron
linear41/MLP20/MLP41 models with deterministic supplied weights and real CPU Torch
inference. Both variants compare actual Python search, controlled native prediction
replay, actual batched native/Python inference and cold native continuation through
the unchanged R8 comparator. It also checks ordered first-discovery frames, evaluator
replacement, bounded refresh, shared parents and stale-response refusal/retry.

| Claim | Exact boundary |
|---|---|
| Feature order and binary32 inputs | All four handcrafted subsets; 14 geometries × 8 rooted frames; raw geometry is not silently canonicalized |
| Matched batched outputs | Exact on the tested Torch 2.16 CPU profile with identical weights, order and chunk size |
| Scalar/batch numerical agreement | Separate `2e-6` relative/absolute test; observed MLP difference up to `1.2e-10`; no scalar whole-trajectory equivalence claim |
| Dynamic/cold traces | Controlled decision tapes, native epochs and response tickets; model recipe and tapes remain example-owned |
| Proof correctness | Existing independent shared-DAG oracle and terminal contracts, not neural estimates treated as exact evidence |
| Coral Transformer | Actual two-position entity-token forward control; native encoding, heterogeneous padding and Transformer search remain future work |

Anemone core has no neural dependency or new game requirement. The process example
is not a public bindings API, a production Bootstrap backend or an interoperable
historical checkpoint format. Python R6/R7 production behavior remains unchanged.

### R14–R15 optional consumer (integrated examples)

The [consumer guide](../docs/native_consumer.md) defines first-discovery frame
retention including asymmetric roots, explicit model/numerical identities, ordered
owned buffers, generation and graph-epoch fencing, terminal bypass, bounded
partial-cache recomputation and cold continuation. Equivalent-work CPU measurements
compare maintained Python scalar/batch search with native scalar/batch search.
Scalar inference remains the compatibility baseline; observed numerical closeness
does not authorize cache/EMA identity reuse or a scientific default change.

The PyO3 crate is an optional transport over the same native owner, not a third
search implementation. Core APIs/dependencies and Python publications are unchanged.
No production Chipiron, Coral, Bootstrap, EMA or neural-framework integration is
claimed. Source-level optional regressions skip without the explicitly configured
consumer environment; they do not silently install one.

### R16–R17 consumer compatibility

The [interop review](../docs/native_interop.md) supersedes the earlier future-work
items for bridge hardening and Transformer search. Existing Python production
behavior remains unchanged. Native default exact-effective protection is retained;
explicit `EstimatePolicy::RefreshEstimatedDirect` matches Chipiron's estimated-direct
write protection, including complete exact-tree refresh and hidden partial proofs.

The optional bridge returns owned inputs and requires the original ordered node
labels with every score buffer. Cancellation invalidates an issued reply, retains
admitted pending work and requires fresh evaluation before checkpoint/continuation.
PyO3 serializes mutation and releases the GIL for expensive native phases; independent
searches and safe transfer/destruction are supported, concurrent mutation is refused.

Actual Chipiron entity/relational converters and Coral Transformers run in Python
on ordered first-discovery geometry from native search. Modern 25/26/28-column
schemas, heterogeneous padding/validity masks, relation biases, scalar/batch profiles,
replacement and cold continuation have focused coverage. R17 did not include native
token encoding; the R19 addition below supersedes that limitation. Legacy graph-token
adaptation, production training/EMA/provenance adoption and cross-machine bitwise
inference remain outside the claim. A tolerance does not establish decision equivalence.

### R18–R20 application shadow and default native entity inputs

The [current review](../docs/native_readiness.md) separates experimental application
semantics from scientific acceptance. Actual Chipiron Growth, model-only activation,
EMA 0.1, repeat/stale protection and two cold subsequent decisions have a 5T/5D
linear/MLP/Transformer matrix. Python owns the observation ledger and accepted
binary64 patch operands; native Anemone owns backup and generation/epoch fences.
The explicitly unaccepted shadow namespace is not qualified production provenance.

| Feature | Supported scope | Evidence |
|---|---|---|
| Native entity25 / directed relations v1 | Default drawn-only schema; first physical frame; owned f32/i64 buffers | Encoder differential; `test_native_entity_buffers.py`; actual loaded Chipiron regressors |
| Numerical parity | Exact tensor/prediction windows, topology, certainty and decisions; binary64 graph scores use absolute 1e-12 tolerance | Existing R8 comparator; scalar/batch profiles separate |
| Accepted application patch | Ordered finite binary64 direct operands; exact-value policy; all parents and decreases | Optional bridge refusal tests and real Chipiron shadow |
| Recovery | Version-2 bounded binary consumer envelope; version-1 reader; fresh handles; lazy requested discovery chains | Envelope regressions; frame complexity test; matched 10k continuation |
| Scale | Paired 5T/5D about 10k; independent 5T with 99,993 nodes at complete-admission capacity | Bounded R20 receipts, including full export/finalization costs |

Nondefault entity schemas use Python conversion. Native feature buffers do not
change masks, ordering, target scaling, inference framework or model identity.
Near-capacity warm/cold refusals are not counted as admitted expansions. Native
scientific publication, B3 adoption and cross-backend checkpoint migration are
not implemented or qualified. The independent Python 0.9.1 candidate is preserved.


### R21 bounded observation projection

Native bridge observations preserve creation IDs, depth, parallel incoming and
outgoing edges, separate values/certainty/evaluator revisions and optional PVs.
Physical first-discovery frames remain distinct from canonical state identity.
A settled source fence is mandatory; restoration changes public epoch, not
persistent prediction-write receipts. Equal-value writes are observable.
Python and native application projections compare detached training records and
value contracts on both Morpion variants. Python's legacy terminal-birth
`all_branches_generated=False` is normalized by the application projection;
native structural opening completeness is true for terminal states. No scientific
acceptance or complete learning-cycle parity is implied by these DTO tests.

### R22–R23 real application learning (experimental)

Chipiron's controlled two-round examples compare native and Python graph owners
through the same Dataset, D supervision, real PyTorch candidate Training,
comparison, model activation and EMA functions. 5T all-child and 5D selective
profiles match ordered scientific rows, descendant labels, exact held-out
membership, candidate weight/Adam hashes, terminal certificates and cold next
learning. Candidate optimizer steps continue independently `0 → 6 → 12`.
Observed graph-score/target difference is zero; comparison tolerance remains
absolute `1e-12`. Random choices use shared typed tapes.

Artifact identities remain backend-specific. Original Dataset and population
hashes are authenticated before resolving interned origin indices to their
scientific meanings. This is not a relaxation of installed-producer identity or
authorization for production acceptance. Full continuous-ledger recovery,
Transformer training cycles and cross-backend checkpoint migration are outside
this bounded claim. See [measurements and adoption limits](../docs/native_readiness.md#real-learning-cycle-comparison-r22r23).

### H6 Integer application objective and learning continuation

The optional Integer consumer wraps Atomheart state with accumulated steps and
maximizes `-total_steps`; the constant-reward reference game example is unchanged.
Identity includes steps; depth zero preserves a nonzero offset. Independent root
`(4,7)` witnesses retain returns −9/−10 and both actions at value two. Native and
Python observations match all value slots, exactness, ordering, parallel edges,
model generations and shared-parent decreases. Malformed/exact patches refuse
atomically; settled restore refreshes public epochs and preserves continuation.

H's unchanged `27aa4f79` search-backend contract and comparison fixtures drive two
actual Integer learning rounds through the same Chipiron application. The local
paired witness matches scientific rows, validation populations, both candidates'
weights/Adam/RNG, promotion, nonzero learned reevaluation, complete same-backend
cold recovery and the next saved-update/Growth interaction, with maximum numerical
difference zero. Both candidate Adam histories continue 32→64 steps. Explicit
`deterministic-best-v1` consumes no recommendation RNG; ordinary Python sampled
policy remains separate and is unsupported by this bounded native adapter.

Native/ Python checkpoint encodings and fingerprints remain distinct. No
cross-backend migration, large-population qualification or production Bootstrap
activation is claimed. See the [consumer contract](../docs/native_consumer.md#optional-integer-bootstrap-consumer-h6).


### R24–R26 optional Morpion application owner

Chipiron can explicitly select a native all-child Morpion runner through its
existing factory; Python remains default and its omitted configuration bytes stay
unchanged. Both runners expose source-fenced scientific observations to the same
compact sampler. Reevaluation reads physical states without adjacency. Dataset,
EMA, candidate-specific Adam, model acceptance, independent records and complete
recovery remain application-owned; no Python node graph is manufactured.

Native settled snapshots retain direct-write revisions and random continuation;
accepted cut sidecars authenticate those revisions, and cold restore issues a
fresh graph epoch. Constructor seed differences do not reseed restored streams.
The optional bridge also binds the actual Python ABI and accepts an explicit
model/input replacement without refreshing old values. Exact shared tapes and
independent native seeds remain different comparison contracts.

The local application witness is bounded 5T/all-child scalar learning with two
linear candidates, nonzero EMA after activation, a clean complete cut and cold
Growth in a fresh process. Four-role process-death/refusal checks and optional
packaging qualification are tracked in Chipiron's native backend guide. No claim
of production activation, selective scientific outcome parity, historical or
cross-backend migration, or full platform/model-matrix qualification follows.

Scientific native consumer reporting now distinguishes one-ply all-child opening
from one-path selective natural rollout. The latter exposes pre-opening Linoo
selection, actual allocation/continuation, physical representative actions, passive
K64 and original resource reasons through the optional bridge. Core refusal,
all-parent decreases and restored independent random streams retain their existing
contracts. Application-owned scientific acceptance and installed qualification
remain Chipiron responsibilities.

### Compact native recovery and direct observation transport

Native core snapshots now write version 3 with exact-byte aliases and action
interning; versions 1/2 remain readable. This is native serialization evolution,
not Python checkpoint interoperability or historical migration. Bounded append
encoding preserves caller prefixes on refusal. Shared search/value semantics,
parent/edge ordering and independent RNG continuation remain unchanged. The
optional consumer's direct-slot binary pages agree with its JSON observation
oracle and retain stale/equal-write fencing; application EMA and origins remain
in Chipiron.
