# Changelog

## 0.6.0

### Added

- Public `anemone.evidence` API for opt-in recursive statistical estimates:
  `StatisticalInput`, `StatisticalEstimate`, `StatisticalSource`,
  `reduce_statistical` and `recursive_estimates`. Immutable results carry
  pessimistic and optimistic endpoints and explicit computation provenance.
- Pure local reduction and a read-only bottom-up DAG adapter with independently
  supplied node facts, whole-pair coordinate conversion and aggregation.
  Represented actions retain multiplicity; topology is validated, and
  authoritative exact inputs take precedence.
- Player-relative coordinates support adversarial minimax estimates, including
  same-player continuations and transpositions. Perspective changes transform
  `(L, U)` to `(-U, -L)`; they are not inferred from depth.

### Interpretation and preserved behavior

- These estimates are statistical hypotheses, not certified bounds or a
  confidence interval. The fixed-frontier minimax sandwich uses the same
  frontier evaluations and exact cutoffs; it makes no guarantee about unknown
  true leaf values. Direct seeds are not independent training targets.
- Search defaults, evidence witnesses, checkpoint formats and incremental
  propagation are unchanged. `best_reachable` retains its existing batch loop.
  No training loss or downstream activation is included.
- The reducer's qualified source passed 1,995 tests with zero skips, including
  independent fixed-perspective minimax oracles. Release CI separately checks
  the integrated versioned package.

## 0.5.0

### Added

- Public `anemone.evidence` API for on-demand reachable observations with
  explicit MAX/MIN order and deterministic source witnesses. `best_reachable`
  and the single-node `reduce_reachable` share the same reduction semantics.
- Optional `ReachableEvidencePropagator` reuses the native ancestor scheduler
  and maintains observations without materializing positions. Consumers must
  report changed local facts and reconstruct after runtime replacement, cold
  restoration, rollback or failed mutation. No automatic search hook is added.

### Preserved behavior and scope

- Reachable observations are not minimax guarantees or FORCED certificates.
  Search selection, value backup, scientific proof rules and checkpoint formats
  are unchanged. Disabled searches acquire no evidence fields or hooks.
- Incremental maintenance can help frequent consumers, but synthetic workloads
  also show substantial regressions. On-demand computation remains the initial
  recommendation for downstream Dataset preparation; no bootstrap speedup is
  claimed and no downstream activation is included.
- PR #83 passed 1,913 installed-package tests. Its focused local validation and
  synthetic measurements include parity of 24 checkpoints from a small fixed-
  budget Morpion pilot. This does not qualify an entire scientific bootstrap.

### Fixed

- Re-export the legacy `BranchSortValueGetter` alias explicitly, preserving its
  public identity without a constant assignment rejected by Pylint.

## 0.4.1

### Fixed

- Propagate effective-value changes caused by structural opening to incoming
  parents even when the local tree value and principal variation do not change.
  Retain conservative backups for all structurally touched parents.
- No API, checkpoint-schema or numerical-policy changes. Existing stale
  checkpoints are not automatically repaired. Corrected priorities can change
  future search trajectories.

## 0.4.0

### Added

- Native prepared evaluation through `anemone.prepared_evaluator`: immutable
  source freezing, detached evaluator preparation, and staged installation into
  an exclusively owned runtime restored from the same checkpoint.
- Canonical null indexes and `MIN_GLOBAL_CHANGE` indexes in the supported
  single-agent max/proof, noop/Linoo recipe. Admission binds source, evaluator,
  codec, owner and recipe identities; unsupported or inconsistent inputs refuse.
- Generic owned-inline codec capabilities, with explicit reconstruction and
  ownership requirements independent of any particular game.
- Complete typed materialization of both `node_records` and `split` checkpoints
  through `load_sharded_search_checkpoint`, with optional explicit
  `ShardedCheckpointReadLimits` for input sizes, work deadlines and cancellation.
  Prepared consumers must supply limits.

### Preserved behavior

- Ordinary node reevaluation, partial refresh and incremental value propagation
  remain available. Full evaluator refresh uses one shared canonical kernel.
- `SearchRuntimeCheckpointPayload` remains the canonical runtime schema at
  version 3; sharded manifests remain version 1. Streaming restoration remains
  available without routing through full materialization.
- A runtime invalidated by a partially applied prepared installation refuses
  further searching and checkpoint publication; discard it and restore again.
- Python 3.14 or higher and `valanga==0.3.0` remain required. No application
  smoothing policy, automatic activation or scientific search recipe is added.

### Packaging

- Declare the Python `graphviz` package as a runtime dependency because public
  imports require it. The `debug` extra remains accepted; the system Graphviz
  executable is still needed only for rendering.

### Validation and scope

- Independent architecture review and 721 affected tests passed in each of two
  dependency environments, with no failures or skips.
- Installed-package checks cover public imports, bounded SPLIT materialization,
  both supported index recipes, prepared installation and exact checkpoint
  parity after subsequent Growth.
- This release adds a bounded capability; it does not establish a production
  performance improvement or enable it in Chipiron. Downstream dependency
  changes and activation remain separate integration decisions.
