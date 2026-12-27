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
| Minimax/multiplayer objectives, Nim | Deferred R2 | No implicit score negation |
| Full/scoped reevaluation and prepared transactions | Unsupported beyond explicit estimate patches | No borrowed Python API claim |
| RecurZipf/Sequool/Linoo, RNG streams, rollouts | Unsupported | Deferred later selector milestone |
| Recovery/checkpoints/cold states/pruning/re-rooting | Unsupported | R2 starts with settled native recovery |
| Morpion/Chess/Checkers | Unsupported native games | Atomheart-owned later work |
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
