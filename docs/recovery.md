# Save, restore and continue search

**Why is saving the graph not enough?** The next choice depends on graph structure,
values, selector state and random streams. A plausible-looking graph can still
continue differently after a partial restoration.

```{figure} _static/diagrams/recovery.svg
:alt: Save graph and values, ordered parents, selector counters and random states. Restore with compatible caller-supplied dynamics, evaluator and codec. Continue at the next normal selection; an interrupted rollout is not a pending path to resume.

Checkpoint restoration reconstructs search state. The caller supplies and verifies
its domain and evaluator identities.
```

## What must travel together

| State | Why it matters |
|---|---|
| Graph, values and indices | Preserve the explored information and priorities. |
| Ordered incoming parents | Preserve propagation and continuation ordering. |
| Selector-private state | Preserve policies such as Linoo's alternating counter. |
| Search RNG | Preserve stochastic search choices. |
| Continuation RNG | Preserve stochastic actions within rollouts. |
| Allocation RNG | Preserve selective allocation, ties and execution order. |
| Caller-owned policies and evaluator | Their behavior is not reconstructed from a numeric version alone. |

Not every configuration uses three independent streams. Selective restoration
rejects missing required streams and an enabled/disabled selective-mode mismatch.
Allocation count, seeds and custom policy identities still require caller verification. Legacy
nonselective fallback behavior is not a general exact-continuation guarantee.

## Use the supported checkpoint entry points

The [API reference](api.rst#checkpoints-and-evaluator-refresh) links the typed
loader and payload functions. Serialization needs a domain codec appropriate to
your state; a generic copy-paste loader cannot supply that contract for every game.
Read [rollout RNG recovery](checkpoint_rollout_rng.md) and
[typed sharded materialization](sharded_checkpoint_materialization.md) for its
complete in-memory payload path. For streaming runtime restoration, consult
{source}`load_search_from_sharded_checkpoint <src/anemone/checkpoints/sharded_restore.py>`.

Restoration does not reevaluate all saved nodes or eagerly materialize every
state. It retains the supplied evaluator for future expansions or explicit
reevaluation. Model weights, preprocessing, domain rules, codec and custom policy
state remain caller responsibilities. A version counter does not authenticate
weights or establish scientific compatibility.

## Interrupt at a defined boundary

A normally finalized resource-interrupted rollout retains and evaluates its
materialized prefix, while its outcome remains incomplete. A cold restore then
continues with the next normal selection. It does not retain an unfinished path
as an instruction to continue that same rollout.

A callback failure is different from a normal resource stop. Invalid allocation
can leave already-opened initial edges; refresh failures can leave partial state.
Use the documented discard/reload policy rather than assuming every exception
is an atomic rollback. Consumer process supervision, time limits, durable file
publication and scientific acceptance remain outside the generic search loop.

## A useful reproducibility check

On a small fixed domain, compare uninterrupted continuation with checkpoint →
restore → continuation using the same evaluator, configuration and compatible
codec. Compare ordered structure, value/evidence fields, selector counters and
random states, not only the final root score. Existing
{source}`ordered continuation regressions <tests/test_checkpoint_ordered_continuation.py>`
show why a repeated round trip is a stronger check than loading once.
