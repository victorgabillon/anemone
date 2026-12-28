---
name: anemone-design
description: "Review one consequential Anemone choice about a search interface, algorithm composition, state ownership, deterministic recovery or Python and Rust behavior. Skip routine implementation and debugging."
---

# Decide where one search rule belongs

Trace one caller to the decision, state owner and behavioral test. Start with
`create_search` in `src/anemone/factory.py` and `TreeExploration.step` in
`src/anemone/tree_exploration.py`, or the affected `Search` operation in
`rust/src/search.rs`. Read the relevant contract or history; name the changed
constraint before reversing a deliberate choice.

Compare today's mechanism with one materially different, simpler alternative at
the real call site. Show both calls and one likely next variation. Count caller
knowledge about ordering, failure, cost and cleanup. If deleting a layer simplifies
both sides, omit it; keep wrappers that enforce a guarantee. Keep the existing
design when it fits.

Separate construction from the consumer's capability. Prefer functions for one
operation, narrow Protocols/traits for shared capabilities, and objects for state
invariants or lifetimes. Compose independent behaviors; inheritance needs genuine
substitutability. Choose Rust enums, generics or dynamic dispatch for actual
openness and borrowing requirements.

- In `src/anemone/rollouts/allocation.py`, `RolloutAllocationConfig.count` is data.
  Compare `ZipfRolloutAllocator(action_scores)` with a callable `RolloutAllocator`
  for initial ranking; preserve candidate order and supplied RNG. Later actions
  belong to `RolloutActionSelector` in `src/anemone/rollouts/action_selector.py`.
  Use `tests/test_selective_rollout_integration.py`; a new executor needs evidence.
- `ComposedNodeSelector` in
  `src/anemone/node_selector/composed/composed_node_selector.py` preserves base
  fallback when priority declines. Inspect invalidation, reports and checkpoint
  forwarding; reversible selection requires `NoPriorityCheck` and a reversible
  base. Game features enter through `src/anemone/hooks/search_hooks.py`.
- Distinguish direct, backed-up and effective values, certainty and achieved
  terminal return with a small counterexample. Keep distinct action edges even
  when they reach one state.
- `docs/selective_rollouts.md` distinguishes refusal before mutation from admitted
  work stopped by resources, which still needs evaluation and backup. Check
  remaining budgets, parent order and subsequent cold-restored steps/RNG against
  uninterrupted execution, using `tests/test_checkpoint_ordered_continuation.py`
  and `tests/test_checkpoint_rollout_rng.py`.
- Check `specs/parity.md` and `specs/search-v1.md` against current Rust. `Search::apply`
  validates the whole reply before writes; malformed replies are retryable and
  successful tickets consumed. Use `rust/tests/search_contract.rs`. Compare shared
  fixtures only for claimed behavior; equal seeds do not imply equal language RNGs.

Recommend one solution, its cost, success/refusal checks and unverified claims.
Settled implementation proceeds without another design approval. Update the nearest
contract for lasting changes. Revise this guidance only when relevant work exposes
a concrete misleading rule or successful simplification; replace stale advice,
keep trivial tasks easy, and put checkable invariants in tests.
