# Opening, allocation and rollouts

**Can I inspect every first move but continue only one?** Yes: selective rollout
allocation first opens the requested initial batch, then chooses distinct initial
actions for continuation. It does not replace node selection or reduce the batch
to the number of allocated paths.

## Three different decisions

```{figure} _static/diagrams/selective.svg
:alt: Open initial actions A, B and C. Allocate B only. Continue B through two additional edges. Evaluate all newly created positions, including unallocated A and C.

Opening three children and allocating one path still gives all three children a
role in evaluation and backup.
```

1. **Opening:** materialize the requested initial actions, connecting existing
   positions where appropriate.
2. **Allocation:** select distinct opened actions per parent. Built-in allocation
   supports uniform selection or fixed original Zipf weights without replacement.
3. **Continuation:** use the continuation policy to choose each subsequent action.

All initial openings across the batch precede selective allocation and
continuation. Afterwards the whole expansion batch enters ordinary evaluation
and backup. There is no preliminary evaluation of the new children before
allocation. An injected ranker supplies its own action scores.

With no allocation configuration, the legacy rollout strategy interleaves initial
opening and continuation. Both strategies use the same continuation loop. They
can consume a shared budget differently; do not compare them as identical traces.

## Follow a path, and name its stopping reason

```{figure} _static/diagrams/rollout.svg
:alt: One initial edge is followed by continuation decisions. A path can finish at a natural terminal state, stop at a finite horizon, or stop early at a resource boundary. Only the terminal outcome establishes an achieved terminal return.

A continuation decision and a newly materialized edge are different units.
```

`max_extra_steps` limits extra decisions after the initial edge. Zero means no
extra decisions. `None` removes this artificial horizon, but terminal, resource,
action-selector, existing-node and native budget stops still apply. It is not a
wall-clock or memory guarantee.

Initial and continuation edges consume the same materialized-branch allowance.
Traversing an existing edge uses a decision but no new-edge allowance. A
transposition does not create another node. Initial opening can use all available
budget before continuation begins.

## Complete, interrupted and observed are different

A terminal initial child can produce a completed outcome with zero continuation
decisions. A resource interruption after admission preserves the materialized
prefix, evaluates it and propagates its values in the ordinary step; that path
remains incomplete. Cold restoration starts the next normal selection, not a
resumption of a pending path.

`path_count` counts allocated outcomes, not successful terminals. In the existing
integration fixture, 20 initial edges plus two allocated paths with one extra edge
each produce 22 expansions; all are evaluated and backed up. An **unallocated**
initial action can still become the recommended action.

Path reports identify the action, endpoint, costs and stop reason. They do not
contain a domain reward. `end_is_terminal`, `end_is_exact` and `stop_reason`
answer different questions, and observations precede ordinary evaluation/backup.
`observe_k64` records the point after exactly 64 extra decisions; it does not stop
the path or authenticate a model or return.

## Resource boundaries belong in the consumer contract

The consumer supplies resource limits and `resource_stop: Callable[[], str | None]`,
which returns `None` to continue or a reason string to stop,
and must enforce actual process/time/memory policy. Bind this callback again after restoration. A finite path horizon alone
cannot bound expensive evaluator calls or the whole application.
Complete-initial-batch admission conservatively reserves one possible node per
action; it may refuse even when capacity would have sufficed after transpositions.
`InitialExpansionRejectedError` is a pre-mutation refusal, distinct from a normal
partial path. Selector rollback support is deliberately restricted to the
supported no-priority composed Linoo configuration, not arbitrary selectors.

Start with [configuration](configuration.md), then use the authoritative
[selective allocation and resource contract](selective_rollouts.md) for the
precise admission rules, stop reasons and recovery cases. This functionality is
in the 0.9.0 source and published package. Availability does not imply that any
particular experiment used it or accepted its incomplete evidence.
