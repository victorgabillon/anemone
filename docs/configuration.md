# Configure a search

Start from the runnable [first-search configuration](getting_started.md#configure-the-search)
and change one responsibility at a time. `SearchArgs` is the public alias of
`TreeAndValuePlayerArgs`; it does not infer your objective or domain adapters.

| Field | Default / requirement | Meaning |
|---|---|---|
| `node_selector` | Required | Where expansion begins; may compose a priority check and base selector. |
| `opening_type` | Required | Which initial actions are requested, such as `ALL_CHILDREN`. |
| `stopping_criterion` | Required | Exploration-level stopping, such as materialized-branch count. |
| `recommender_rule` | Required | The distribution/rule used for the returned root action. |
| `index_computation` | `None` | No-op index manager unless a supported mode is selected. |
| `opening_expansion` | `OpeningExpansionConfig()` | One-ply opening by default; rollouts are opt-in. |

## Bound work in the appropriate unit

`TreeBranchLimitArgs` counts materialized branches, including connections to
existing nodes. `DepthLimitArgs` depends on a selector implementing the required
depth interface; it is not universally interchangeable with branch limits.
A runtime `step(expansion_budget=...)` can additionally use the native expansion
budget. A branch allowance is not a wall-clock, memory or evaluator-cost limit.

For full initial-batch admission and resource-aware rollout interruption, follow
[the precise contract](selective_rollouts.md#complete-admission-and-natural-continuations).
Do not treat an interrupted path as a completed terminal comparison.

## Open all initial actions; continue one

The following is a **configuration fragment** to use as
`SearchArgs.opening_expansion` with compatible selector/domain wiring:

```{code-block} python
:class: code-fragment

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
        max_extra_steps=4,
        action_selector_kind=RolloutActionSelectorKind.RANDOM_LEGAL_PREFER_OPENABLE,
        random_seed=17,
        stop_on_existing_node=False,
        allocation=RolloutAllocationConfig(count=1, random_seed=23),
    ),
)
```

Initial edges are opened before at most one eligible action per parent is allocated.
The four-step cap is a maximum number of extra decisions, not a guarantee of four
new nodes. All newly created positions are evaluated and backed up.
Separate seeds preserve separate continuation and allocation/order streams.

Pass a custom `rollout_action_selector` or `rollout_allocator` through the public
constructor only with the corresponding explicit configuration. Custom allocators
must return distinct valid candidate actions and use the supplied RNG; invalid
callbacks are errors, not an automatic rollback API.

## Choose a recommendation rule

`AlmostEqualLogistic` selects best-equivalent branches, uniformly on ties.
`SoftmaxRule` samples according to child scores and temperature under its
supported White/Black convention. A sampled action need not be the highest-scoring
one. The recommendation's `evaluation` is the root value, not a newly observed
return for that sampled branch.

Consult {source}`configuration definitions <src/anemone/factory.py>`,
{source}`stopping criteria <src/anemone/progress_monitor/progress_monitor.py>` and
{source}`recommendation rules <src/anemone/recommender_rule/recommender_rule.py>`
for accepted types and exact behavior. [Exploration](exploration.md) explains
selector and index choices without promising unsupported search guarantees.

## Sparse application inputs

When composing these dataclasses with Parsley, incomplete inputs should be nested
mappings. Include required selector discriminators even when changing just one
nested field; a supplied mapping uses that nested schema's defaults rather than
calling the parent's factory. The [README example](../README.md#development)
parses a Linoo override and optionally explains CLI/programmatic origins without
creating a search. Public partial-class helpers retain compatibility tests.
Parsley remains a development dependency, separate from ordinary search and
scientific continuation policy.
