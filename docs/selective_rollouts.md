# Selective rollout allocation

This opt-in strategy opens the requested initial batch, allocates distinct actions
per parent, and runs one continuation per allocated action. The complete batch
then enters the existing direct evaluation, backup, depth propagation and index
refresh phases. There is no preliminary evaluator pass and no Linoo change.

## Architecture

For an executable introduction, [open both first moves and continue one](rollouts.md#try-selective-rollouts).
This reference describes library behavior; consumer training and acceptance rules
remain separate. [Original inspection provenance](#inspection-and-architecture)
is retained below with the release evidence.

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
    OpeningExpansionConfig,
    OpeningExpansionKind,
    RolloutActionSelectorKind,
    RolloutExpansionConfig,
)

opening_expansion = OpeningExpansionConfig(
    kind=OpeningExpansionKind.ROLLOUT,
    rollout=RolloutExpansionConfig(
        max_extra_steps=128,
        action_selector_kind=RolloutActionSelectorKind.RANDOM_LEGAL_PREFER_OPENABLE,
        random_seed=17,  # Continuation stream; never reseed per action.
        stop_on_existing_node=False,
        allocation=RolloutAllocationConfig(count=2, random_seed=23),
    ),
)
```

Pass `opening_expansion` as the `SearchArgs.opening_expansion` field.
Keep the consumer's Linoo and ALL_CHILDREN settings. Omitting `allocation` preserves
legacy interleaving and its RNG stream. Count two is only consumer configuration;
zero and larger counts are supported. Built-ins select `min(count, candidates)`;
injected allocators may intentionally select fewer.

The fragment configures two paths and a finite 128-decision horizon; these are
example values, not library defaults. The consumer defines eligibility for
training and tracks incomplete outcomes. Excluding them can bias a dataset
against long trajectories. See the [historical integration note](#original-consumer-integration-note)
for the earlier Morpion recommendation and its scientific context.

For ranked allocation, pass `rollout_allocator=ZipfRolloutAllocator(action_scores)`
to the public search constructor. For actor continuation, independently pass
`rollout_action_selector=actor_selector`. The preferred constructors, compatibility
wrappers, lower-level factories, typed checkpoint loader and streaming loader
accept these runtime overrides. A supplied allocator requires explicit opt-in.

Allocated actions use the same selector object. The consumer must pin its model snapshot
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
terminal endpoint has already received a certified evaluator score. The consumer must define
its acceptance/authentication rule, extract any domain outcome, and handle missing
or interrupted observations explicitly. Reports contain no scores; backed-up tree
values must not be relabeled as achieved rollout outcomes.

The allocation index is local to the enclosing report, not a globally persistent
ID. The consumer must retain `(search/run identity, observation/step identity, allocation_index)`
and the pinned policy identity together with each report. `latest_rollout_report`
is an ephemeral observation, not a historical archive; debug delegates continue
exposing it through the existing surface. Node IDs are scoped to that search.

## Recovery and compatibility

### Complete admission and natural continuations

The Anemone 0.9.0 native `step(expansion_budget=...)` interface accepts an
`OpeningExpansionBudget` with `require_complete_initial_batch=True`. It bypasses
partial initial pre-trimming, intersects the consumer's branch capacity with the
native limit, and refuses the complete batch before opening anything when it
cannot fit. The no-priority composed Linoo selector supports refusal rollback:
search RNG, parity and previous selection report are restored; derived frontier
caches are invalidated rather than copied. No-priority composed Uniform also
supports rollback: refusal restores its depth cursor, while sufficient capacity
accepts the whole eligible layer in proposal order. Its ordinary partial trimming
keeps its existing reverse order. Unsupported selectors are refused.
Catch `InitialExpansionRejectedError` at the consumer's stop/publication boundary;
its `reason` distinguishes initial node capacity, branch capacity and resources.

`remaining_new_nodes` is a nonnegative integer (booleans are rejected) and requires
complete admission. Initial admission conservatively allows one new node per
requested action; actual charges count creations only. Transpositions and
existing-edge traversal do not consume new-node slots. At zero remaining nodes,
continuation conservatively stops even if an existing-edge-only suffix might
still be traversable. This can leave spare capacity after conservative refusal;
it must not be reported as proof that the graph exactly reached its node cap.

An optional `resource_stop: Callable[[], str | None]` runs before initial
admission and before every further continuation decision, including traversal.
Use a deadline, cancellation flag or cached accounting, never a global scan per
edge. Actual terminality takes precedence at a reached endpoint. The admitted
initial batch is atomic with respect to cooperative stops; hard failure still
requires recovery from the consumer's last authoritative commit.

Set the existing rollout `max_extra_steps=None` for natural-terminal continuation.
`resource_interrupted` plus `resource_stop_reason` describes an incomplete outcome,
not an achieved terminal return. The executor returns the entire materialized
prefix through ordinary evaluation and all-parent backup. A completed step can
therefore contain an incomplete path. Cold resume starts the next normal selection;
there is no pending-rollout journal. Consumers must bind resource controls again
after restore without renewing their original global allowances, reserve time and
space for finalization, and commit graph, RNGs and observations atomically.

### Compact observations

`retain_continuation_edges=False` omits optional per-edge traces while preserving
initial action, child, endpoint, allocation and scalar cost/outcome reports.
`created_node_count` on each path includes its initial child when newly created;
it excludes unallocated siblings. Aggregate initial/creation counts still cover
the entire batch. Connected edges can be derived as materialized edges minus
created nodes; traversals remain separate.

`observe_k64=True` records one `k64_observation` after exactly 64 **extra**
decisions: node ID, depth and actual terminality. The path's ordinary final fields
give its eventual outcome and work. A terminal initial consumes its allocation
with zero decisions and has no K64 observation. A path stopped before 64 also has
none. This marker never stops play, draws RNG, evaluates a state or changes values.
It adds one scalar observation per allocated path, not a trajectory copy. The
same marker can identify terminal-at-64 paths, later terminal discoveries, and
paths still incomplete at a resource stop. Do not assign a terminal return to the
last category.

Linoo's report also retains `selected_node_candidate_source` at decision time,
beside its existing direct/candidate scores, rank, frontier count and ordinal.
Evaluator identity, prediction origins, publication provenance and domain terminal
scores remain consumer-owned. Uniform allocation over native candidate actions
has probability `1 / candidate_count` for count one; transposed child IDs must not
collapse distinct action candidates. These reports do not require comparative
actor evidence. The consumer must retain compact singleton outcomes explicitly.

The additions are opt-in. Existing finite-horizon, legacy interleaved and
comparative trace behavior is preserved when the new controls are omitted.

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
A consumer-owned JSON payload decoder must preserve `allocation_rng_state`. Downgrading
selective checkpoints into old library versions is unsupported. No format version
was bumped; legacy sharded metadata retains its original keys when allocation is
absent. No allocation observations are added to checkpointed nodes or datasets.

Prepared-evaluator v1 has an explicitly admitted two-RNG layout and no allocation
fingerprint. It therefore refuses selective configurations/payloads and live
selective overrides. Existing prepared-evaluator configurations keep working.
The consumer must either use the ordinary evaluator-refresh path or separately qualify a
prepared-evaluator recipe that captures the new stream; do not bypass admission.
This is a limitation of prepared-evaluator v1, not of ordinary reevaluation.
Consumers must verify their own activation and queued-reevaluation paths against
the exact installed versions; a library release does not qualify an experiment.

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
the current contract deliberately does not relax the transposition stop rule. Allocation,
continuation and reporting stay separate, so a consumer can bind a newer policy snapshot
and retain another event alongside earlier observations. Model identity, datasets,
authentication, losses and refresh scheduling stay in Chipiron. No replay worker,
actor training, neural dependency or evaluator objective change is included here.

## Inspection and architecture

The original P1 review started at verified main `fce3308f73971b11192b73bf6ca61eb34dcdbed8`
(tree `35988f04474cda2ade798965f1a1e74b2f5e14a3`). GitHub main was checked on
2026-12-22; its tree equals released 0.6.0 (`be31840063ba041dd27ff1d37f3c59e7cf2f2a49`).
The local checkout was clean. Other branches, worktrees, environments and
historical experiments were preserved.

Reviewed the executor, selectors, reports, branch-opening service, expansion
factory, tree manager, `TreeExploration.step`, Linoo/ALL_CHILDREN, state handles,
and checkpoint RNG paths. Relevant upstream history includes
[PR 74](https://github.com/victorgabillon/anemone/pull/74) (independent rollout
RNG recovery), PR 75 (Linoo checkpoint cache freshness) and
[PR 78](https://github.com/victorgabillon/anemone/pull/78) (live checkpoint adoption).
PR 78 was closed without merging. Selective rollout recovery does not require it.

At the time of the P1 review, Chipiron used interleaved expansion. For a specific
run, inspect the saved allocation configuration and its producer revision.
Availability of selective allocation in the library alone cannot establish
that an experiment collected comparisons.

### Original consumer integration note

The following paragraph records the earlier integration recommendation; it does
not establish which configuration a later experiment activated.

This example follows the updated Morpion integration recommendation: uniform count
two, at most 128 extra decisions and continuation through existing nodes, subject
to the native budget and normal stop conditions. Chipiron's scientific activation
and unique-node protections require a finite limit; this does not change library
defaults. Retain incomplete evidence, exclude it from initial actor training,
and measure the completed-comparison fraction alongside interruption counts and
usable comparisons per hour.
Excluding incomplete comparisons can bias training against long trajectories;
The consumer owns that acceptance rule and any exploration policy.

## Validation and release history

The 0.7.0 implementation passed 2,131 installed-package tests with no failures or
skips, plus static and packaging checks; see the [changelog](../CHANGELOG.md).
Earlier P1 review notes and unsuccessful intermediate qualification attempts remain
in Git history and their retained external receipts. They are historical evidence,
not instructions to rerun an already qualified release.

For changes, start with [allocator cases](../tests/test_selective_rollouts.py),
[the complete search fixture](../tests/test_selective_rollout_integration.py) and
[rollout RNG recovery](../tests/test_checkpoint_rollout_rng.py). The repository's
[Tox configuration](../pyproject.toml) and [CI](../.github/workflows/ci.yaml) define
broader validation. The existing [qualification runner](../scripts/validate_selective_rollouts.py)
records exact source, commands, results and package evidence when that gate is
required. Follow applicable execution policies and use new evidence destinations;
never overwrite earlier results or modify a frozen validation environment.
