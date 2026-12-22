# Selective rollout allocation — Anemone P1 / Chipiron P2

This opt-in strategy opens the requested initial batch, allocates distinct actions
per parent, and runs one continuation per allocated action. The complete batch
then enters the existing direct evaluation, backup, depth propagation and index
refresh phases. There is no preliminary evaluator pass and no Linoo change.

## Inspection and architecture

The branch starts at verified main `fce3308f73971b11192b73bf6ca61eb34dcdbed8`
(tree `35988f04474cda2ade798965f1a1e74b2f5e14a3`). GitHub main was checked on
2026-12-22; its tree equals released 0.6.0 (`be31840063ba041dd27ff1d37f3c59e7cf2f2a49`).
The local checkout was clean. Other branches, worktrees, environments and
historical experiments were preserved.

Reviewed the executor, selectors, reports, branch-opening service, expansion
factory, tree manager, `TreeExploration.step`, Linoo/ALL_CHILDREN, state handles,
and checkpoint RNG paths. Relevant upstream history includes
[PR 74](https://github.com/victorgabillon/anemone/pull/74) (independent rollout
RNG recovery), PR 75 (Linoo checkpoint cache freshness), and the still-open
[PR 78](https://github.com/victorgabillon/anemone/pull/78) (live checkpoint adoption).
This implementation does not incorporate the open adoption branch.

Chipiron's `environments/morpion/bootstrap/runtime/rollout_logging.py` currently
constructs `RolloutExpansionConfig` and consumes the existing summary/path fields.
Its existing configurations remain legacy interleaved expansion. No Chipiron
source or production configuration was changed.

Responsibilities remain narrow:

- `BranchOpeningService` owns each actual structural opening and native bookkeeping.
- `RolloutAllocator(context, random_generator)` returns a tuple of distinct actions.
  The frozen context borrows the parent for one call and supplies an ordered
  candidate tuple and count. It requires no evaluated child values.
- The existing `RolloutActionSelector.choose_action` decides continuation actions.
  Both execution strategies share one continuation loop, now seeded by a node
  and its creation provenance rather than requiring an opening operation.
- Frozen allocation/path/edge observations retain identifiers and branch keys,
  never nodes, state copies, model objects or scores.

Uniform allocation uses `Random.sample`. `ZipfRolloutAllocator` calls an external
score provider once, ranks larger scores first, and samples fixed weights
`1/rank` without replacement. Each equal-score group is shuffled using the
checkpointed allocation RNG before ranks are assigned. Distinct scores consume
no tie-breaking draws. When all scores are equal, uniform rank permutations make
action selection exchangeable; the later execution-order shuffle alone would
not remove a subset-selection bias. Scores must be finite and cover exactly the
candidates; a consumer scoring all legal actions in one inference call filters
its returned mapping to the candidates.

Existing `zipf_picks_random` and Linoo draw one action; repeatedly invoking them
on a shrinking list would renumber ranks. The new small sampler beside the
existing Zipf utilities removes the chosen weight along with the action, keeping
original ranks. Existing Zipf routines and their RNG consumption are unchanged.

## Consumer configuration

```python
from anemone.rollouts import RolloutAllocationConfig
from anemone.tree_manager import (
    OpeningExpansionConfig, OpeningExpansionKind,
    RolloutActionSelectorKind, RolloutExpansionConfig,
)

search_args.opening_expansion = OpeningExpansionConfig(
    kind=OpeningExpansionKind.ROLLOUT,
    rollout=RolloutExpansionConfig(
        max_extra_steps=128,
        action_selector_kind=RolloutActionSelectorKind.RANDOM_LEGAL_PREFER_OPENABLE,
        random_seed=17,                  # Continuation stream; never reseed per action.
        stop_on_existing_node=False,
        allocation=RolloutAllocationConfig(count=2, random_seed=23),
    ),
)
```

Keep the consumer's Linoo and ALL_CHILDREN settings. Omitting `allocation` preserves
legacy interleaving and its RNG stream. Count two is only consumer configuration;
zero and larger counts are supported. Built-ins select `min(count, candidates)`;
injected allocators may intentionally select fewer.

This example follows the updated Morpion integration recommendation: uniform count
two, at most 128 extra decisions and continuation through existing nodes, subject
to the native budget and normal stop conditions. Chipiron's scientific activation
and unique-node protections require a finite limit; this does not change library
defaults. Retain incomplete evidence, exclude it from initial actor training,
and measure the completed-comparison fraction alongside interruption counts and
usable comparisons per hour.
Excluding incomplete comparisons can bias training against long trajectories;
P2 owns that acceptance rule and the later actor's proposed 10% exploration.

For ranked allocation, pass `rollout_allocator=ZipfRolloutAllocator(action_scores)`
to the public search constructor. For actor continuation, independently pass
`rollout_action_selector=actor_selector`. The preferred constructors, compatibility
wrappers, lower-level factories, typed checkpoint loader and streaming loader
accept these runtime overrides. A supplied allocator requires explicit opt-in.

Both selected actions use the same selector object. P2 must pin its model snapshot
for the whole synchronous expansion call. Random draws advance a single
continuation stream, with a separate allocation/order stream; trajectories are
not reseeded or given the same random draws. Custom allocators must use the
supplied RNG for recoverable stochastic choices and must not mutate the graph.

## Boundaries, budgets and evidence

Candidates are actions **actually opened by this batch**, including newly
connected existing children. Native instruction order and pre-trimming remain
in force. Previously opened actions are excluded by ALL_CHILDREN; explicitly
requesting an already-open edge fails before selective expansion mutates anything.
This task does not schedule repeat continuations on existing branches.

All initial openings across all parents precede allocation and continuation.
Each requested parent has one `allocation_reports` entry, including parents
whose candidates are empty because the runtime budget ran out. An empty instruction
batch has no allocation events. The entire set of allocator outputs is validated
before any continuation: wrong return type, duplicate/unknown actions and excess
count are rejected. An invalid callback can leave the already-opened initial
batch in the graph; it is an error, not an atomic rollback API. No stale successful
report is exposed. Discard/recover a failed search according to the caller's
normal exception policy rather than resuming it without evaluation and backup.

Opening completeness is synchronized before allocation and after continuation.
All materialized edges, including connections to existing nodes, consume the same
native branch budget. Traversals consume decisions, not materialized-edge budget.
There is no reserved continuation budget: initial openings may consume it all.
Every selected action still receives an outcome, including budget-stopped ones.
The executor shuffles execution order within each parent using the allocation RNG.
This removes a fixed rank advantage, but does not equalize budgets. Parents retain
instruction encounter order, so earlier parents can exhaust a shared batch budget.
No fair-share scheduler is introduced.

`path_count` counts allocated outcomes in selective mode; `initial_edge_count`
counts every initial opening, including unallocated ones. Do not equate these
counts. `allocation_reports[index]` contains the original parent ID, actual
candidate actions, selected actions in execution order, requested initial count,
and an initial-budget interruption flag. The requested count is after any native
pre-trimming; it does not pretend to describe instructions the executor never saw.

In selective mode, `stop_reason_counts` is exactly the histogram of
`path_reports`, and its sum equals `path_count`. Initial-budget interruption is
reported only by each affected allocation's `initial_budget_exhausted` flag,
including events with no candidates or no selected paths. Aggregate it separately
(for example, affected parents and requested-minus-actual initial openings).
Legacy accounting is preserved, including an additional budget stop if the next
initial opening is blocked.

Each path adds `parent_node_id`, `initial_action`, `allocation_index`, and
`continuation_executed`. Its existing `start_node_id` identifies the initial child.
`continuation_executed` means at least one edge was opened or traversed after that
child; a terminal initial action has a meaningful completed outcome with this
flag false. `continuation_edges` records ordered parent/action/child IDs and flags
for materialization and creation. Initial-edge identity is already explicit in
the path; it is not duplicated in this tuple. Legacy paths do not collect traces.

Distinct actions reaching one child remain distinct reports. Outcomes are captured
immediately after each continuation, before later continuations, direct evaluation
or backup can change the graph's values. Later continuations deliberately observe
the graph produced by earlier ones. Existing-node stopping semantics remain in
place, including collisions during a continuation and explicit traversal behavior.
Selective mode recognizes state-terminal initial children even with zero additional
steps or exhausted budget, and recognizes a terminal newly created endpoint at the
exact decision limit. The legacy stop ordering is unchanged.

`TERMINAL` is completed; budget, decision-limit, selector-stop, no-legal-actions and
existing-node outcomes remain separate. A collision can have `end_is_terminal=True`
while its stop reason remains `EXISTING_NODE`. Terminality and exactness are separate
observations. `end_is_exact` describes the pre-evaluation node, not a promise that a
terminal endpoint has already received a certified evaluator score. P2 must define
its acceptance/authentication rule, extract any domain outcome, and handle missing
or interrupted observations explicitly. Reports contain no scores; backed-up tree
values must not be relabeled as achieved rollout outcomes.

The allocation index is local to the enclosing report, not a globally persistent
ID. P2 must retain `(search/run identity, observation/step identity, allocation_index)`
and the pinned policy identity together with each report. `latest_rollout_report`
is an ephemeral observation, not a historical archive; debug delegates continue
exposing it through the existing surface. Node IDs are scoped to that search.

## Recovery and compatibility

The optional `allocation_rng_state` field stores the executor-owned allocation,
tie-breaking and execution-order RNG in typed, JSON, sharded and streaming paths.
Old checkpoints default it to `None`; old search and rollout RNG behavior remains.
Selective checkpoints require selective runtime configuration and their saved RNG
state. Missing state or disabling allocation is rejected rather than silently
restarting/migrating that stream. A selective runtime with a stochastic continuation
selector also requires saved `rollout_rng_state`; missing or null state is rejected.
The check uses the live selector, including overrides. Deterministic selectors
legitimately have no continuation RNG and need no such saved state. Existing
non-selective legacy missing-rollout-state fallback is unchanged. Restore must use
the same count, seeds/configuration and runtime policies; the checkpoint does not
authenticate these external identities. Random tie-breaking changes the sequence
for tied Zipf scores from the first P1 candidate; retain source identity with
checkpoint provenance and qualify the revised source before use.

Injected allocators and selectors must be supplied again on restore. The existing
`selector.random_generator: Random` convention captures a custom continuation
selector's RNG; hidden custom mutable state remains the consumer's responsibility.
P2's custom JSON payload decoder must preserve `allocation_rng_state`. Downgrading
selective checkpoints into old library versions is unsupported. No format version
was bumped; legacy sharded metadata retains its original keys when allocation is
absent. No allocation observations are added to checkpointed nodes or datasets.

Prepared-evaluator v1 has an explicitly admitted two-RNG layout and no allocation
fingerprint. It therefore refuses selective configurations/payloads and live
selective overrides. Existing prepared-evaluator configurations keep working.
P2 must either use the ordinary evaluator-refresh path or separately qualify a
prepared-evaluator recipe that captures the new stream; do not bypass admission.
This is the principal integration limitation of this candidate.
The supplied review found ordinary `apply_node_value_updates()` reevaluation in
Chipiron main `51a3f4fe363acea285a7d2c06828b57016c37637`. P2 still needs to confirm
the actual local bootstrap candidate, including its queued reevaluation changes.

The ordinary one-ply executor is unchanged. Legacy rollout expansion retains its
opening/continuation order, node-creation conditions, selector calls and RNG draws.
Only selective mode allocates, shuffles, records edge traces and consults state
terminality for stopping. There are no new dependencies or per-node histories.
State access goes through existing node handles, so lazy eviction/rematerialization
remains the owner of state lifetime. Performance has not been measured.

## Future policy refresh

A future driver can supply existing `(parent, action, child)` seeds to the shared
node-based continuation primitive without reopening initial edges. It will need an
explicit policy for starting from existing nodes and initial-edge accounting;
this patch deliberately does not relax the transposition stop rule. Allocation,
continuation and reporting stay separate, so P2 can bind a newer policy snapshot
and retain another event alongside earlier observations. Model identity, datasets,
authentication, losses and refresh scheduling stay in Chipiron. No replay worker,
actor training, neural dependency or evaluator objective change is included here.

## External validation gates

Tests are prepared, not executed by Codex. The small real-tree integration case
opens 20 initial children, continues two injected actions, asserts no child is
prematurely evaluated, checks the complete batch reaches evaluation and backup,
and checks that an **unallocated** child can determine the root's backed-up value.
Other focused cases cover count boundaries, fixed-rank Zipf, randomized ties, invalid
outputs, budgets, terminal initial actions, shared children/endpoints, traversals,
multiple parents, native pre-trimming, opening completeness, legacy order, and
checkpoint continuation with a zero-capacity decoded-state cache. Tie symmetry is
checked by exhaustive permutations of four actions for every two-rank draw, with
no statistical threshold; seed and advanced-state reproducibility are also covered.
Recovery cases cover typed, JSON, both sharded layouts and both streaming layouts:
uniform/distinct/tied ranking, absent/null continuation state rejection, allocation
state/configuration mismatch, deterministic selectors and injected policies.
Materialized split loading rejects an absent continuation-state key at its existing
metadata-completeness check; other missing-state cases reach runtime RNG validation.
Existing legacy fallback tests remain in the focused gate. Budget cases check the
selective path histogram, zero-path and multiple-parent interruptions, and legacy
initial-budget stop accounting.

The owner-run `focused-02` gate on commit `940577e4c0ee8d74d45808b4eb44880122ecee93`
completed with 367 passing tests and three failing assertions. The revised tests
account for existing nonterminal depth scaling and the earlier split-schema
rejection described above. Production code is unchanged by these corrections.
Retain `focused-02` as failure evidence; the revised candidate needs a new focused
PASS before FULL qualification.

The subsequent owner-run `focused-04` gate on commit
`22e8a0796844903753115aed56cfe21f1b7d9d68` passed all 370 tests without skips.
`full-04` passed environment checks, Ruff, formatting and Pylint, then stopped on
three mypy errors. The manager factory now preserves the concrete state type
through policy injection and its return type. The allocator's defensive tuple
check explicitly views the callback result as an object, retaining rejection of
malformed untyped callbacks without an unreachable typed branch. These changes
preserve rollout behavior; the new positive type contract checks state preservation.
Mypy, Pyright and the existing negative type contracts now run in the focused gate
as well as FULL. Preserve all earlier evidence; the changed source needs a new
focused PASS before FULL.

`focused-05` on commit `e6f692c02d498211d4f9aa9fcfd24dcb3c9f45e0` passed mypy
for all 305 checked files. Pyright then flagged the defensive integer check on
the annotated allocation count. That check now explicitly views the input as an
object, preserving runtime rejection of non-integers, booleans and negative
counts. The existing invalid-count tests remain in the focused gate. Negative
type contracts and pytest were not reached in this run.

Reuse the existing Python 3.14.10 test/tool environments at
`/home/pompote/oldata/victor/audits/anemone-recursive-estimates-20261217/{test-env,tool-env}`.
Their installed package versions and dependency direct URLs were inspected.
The runner records versions, distribution RECORD hashes and URLs again, and refuses
version drift. It never installs dependencies, creates environments or calls a downloader.
These are reused qualified dependencies, not a fresh environment qualification.

There are **two new validation output directories**, one for each gate; allow
**2 GiB total retention**, with a 2 GiB free-space preflight before each run.
Focused active-time cap: **300 seconds**. FULL cap: **1,800 seconds**, plus up to
five seconds to terminate a timed-out process group. These are validation runs,
not scientific trajectories. Preserve failed evidence and do not rerun successful
gates without a source change or new concern.

From the clean committed candidate checkout:

```bash
cd /home/pompote/oldata/victor/anemone
validation_python=/home/pompote/oldata/victor/audits/anemone-recursive-estimates-20261217/test-env/bin/python
validation_root=/home/pompote/oldata/victor/audits/anemone-selective-rollout-20261222
candidate_commit=$(git rev-parse HEAD)
"$validation_python" -I -B scripts/validate_selective_rollouts.py focused \
  --commit "$candidate_commit" --output "$validation_root/focused-06"
printf 'Focused exit code: %s\n' "$?"
```

Stop here and review `focused-06/RESULT.json`, the type-check logs, `pytest.log`
and `junit.xml` (if the gate reached pytest).
Return failures for analysis. Only after an exact-source PASS, run the single FULL
qualification (all tests on an extracted built wheel, branch coverage, strict
lint/type contracts, offline wheel/sdist build and strict package metadata):

```bash
"$validation_python" -I -B scripts/validate_selective_rollouts.py full \
  --commit "$candidate_commit" --focused "$validation_root/focused-06/RESULT.json" \
  --output "$validation_root/full-06"
printf 'FULL exit code: %s\n' "$?"
```

Success requires process exit zero and `status: PASS`, with the intended commit
and tree in `RESULT.json`. Commands, elapsed times, individual exit codes, logs,
JUnit and coverage remain under the output directory. Output paths must be new.
Missing dependencies stop the gate; request approval before any download.
No benchmarks or experiments are launched. No push, merge, release or production
activation is authorized by these commands.
