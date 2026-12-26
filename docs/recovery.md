# Save, restore and continue search

**Why is saving the graph not enough?** The next choice depends on graph structure,
values, selector state and random streams. A plausible-looking graph can still
continue differently after a partial restoration.

<figure>
  <picture>
    <source media="(max-width: 600px)" srcset="../_static/diagrams/recovery-mobile.svg">
    <img src="../_static/diagrams/recovery.svg" alt="Save graph and values, ordered parents, selector counters and random states. Restore with compatible caller-supplied dynamics, evaluator and codec. Continue at the next normal selection; an interrupted rollout is not a pending path to resume.">
  </picture>
  <figcaption>Checkpoint restoration reconstructs search state. The caller supplies and verifies
its domain and evaluator identities.</figcaption>
</figure>

## Try a disk round trip

Save {download}`first_search.py <examples/first_search.py>` and
{download}`checkpoint_search.py <examples/checkpoint_search.py>` side by side.
Run with Python 3.14 and Anemone 0.9.0:

```bash
python checkpoint_search.py
```

The companion creates a new temporary directory and removes only that directory
on exit. It prints these final lines, alongside normal search logging:

```text
restored fields and RNG match before and after continuation
continued: action=B, root value=6.0, nodes=7, edges=6
```

It uses the same seven-position game, but selects **Linoo** so that the example
exercises restoration of a stochastic selector's RNG. Uniform would not provide
that RNG-restoration check. One initial step opens A and B; the remaining four
terminal edges are explored after the checkpoint.

The excerpts below explain parts of the complete companion; they share its
imports and local variables and are not separate executable programs.

### Save, load and supply compatible collaborators

```{literalinclude} examples/checkpoint_search.py
:language: python
:class: code-fragment
:start-after: begin-checkpoint
:end-before: end-checkpoint
:dedent: 4
```

The deliberately different seed `999` is replaced by the saved search state.
The public sharded writer stores plain JSONL files; its typed loader reconstructs
the complete checkpoint payload before runtime restoration. This is a tiny disk
example, **not streaming runtime restoration** or a large-memory demonstration.
No handwritten checkpoint decoder is needed.

### Encode the domain, not the search algorithm

The existing toy adapters have no checkpoint codec. The companion provides four
small methods implementing the public incremental codec contract. They store a
known position ID or a legal action label and delegate transitions to `ToyDynamics`:

```{literalinclude} examples/checkpoint_search.py
:language: python
:class: code-fragment
:start-after: begin-codec
:end-before: end-codec
```

This codec assumes the unchanged, single-agent `GAME` and its fixed turn convention.
It is not a codec for arbitrary games, a serialization of model weights, or an
identity check on the scenario definition. Production consumers must bind those
identities explicitly. See {source}`checkpoint entry points
<src/anemone/checkpoints/__init__.py>` for the public entry points.

### Verify continuation, not just the final score

```{literalinclude} examples/checkpoint_search.py
:language: python
:class: code-fragment
:start-after: begin-compare
:end-before: end-compare
:dedent: 4
```

The companion uses explicit `require(...)` checks that raise `RuntimeError` on a
mismatch. All seven checks remain active under `python -O checkpoint_search.py`;
the success message is printed only after they pass. `require` is defined in the
complete file, not supplied by Anemone.

The normalized exported fields compare ordered graph structure, values, selector
state and RNG state before and after continuation. Timing is excluded. Both the
uninterrupted and restored runtimes recommend B with root value 6. This verifies the exact example configuration. Test your own codec, selector and
evaluator together before depending on identical continuation.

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
