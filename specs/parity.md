# Bilingual support and contributor map

Python 0.9.0 and native 0.1.0 have independent versions. This table records the
native subset; it does not claim full API parity or block Python research.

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
| Full/scoped reevaluation and prepared transactions | Unsupported beyond explicit estimate patches | No borrowed Python API claim |
| RecurZipf/Sequool/Linoo, RNG streams, rollouts | Unsupported | Deferred later selector milestone |
| Settled native snapshot/restore | Supported for codec-enabled games; integer reduction, Nim and Morpion supplied | Multiple-expansion continuation, fresh handles, malformed input |
| Python historical checkpoints/cold states/pruning/re-rooting | Unsupported | Native recovery is a separate format |
| Morpion 5T/5D, rooted canonical graph, raw/representative modes | Supported native Atomheart integration | Shared Atomheart rules fixture; every-parent replay, interior PV and recovery tests |
| Chess/Checkers | Unsupported native games | Atomheart-owned later work |
| Training export, actor/neural adapters, bindings | Unsupported | Inspection is not scientific export |
| Parallel search | Unsupported | Serial deterministic graph owner |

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
representative string ordering, stochastic selectors or scientific Bootstrap is
claimed. Valanga and generic Anemone source contracts are unchanged.
