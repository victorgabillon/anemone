# Trees, transpositions and shared updates

Start with five stones and White to move, as in [the subtraction game](build_your_game.md).
White takes one and Black takes two; two stones remain, with White to move again.
Taking two and then one reaches exactly the same situation after the same number
of moves.

Anemone can store this position once and reuse its search results along both
paths. This shared position is called a **transposition**. A tree would store a
separate occurrence for each path; a **directed acyclic graph** can connect both
paths to one stored node. The diagram calls the shared position S.

<figure>
  <picture>
    <source media="(max-width: 600px)" srcset="../_static/diagrams/transposition-mobile.svg">
    <img src="../_static/diagrams/transposition.svg" alt="Root branches A and B both connect to a single position S. S has two incoming edges and one stored value, rather than a duplicated value for each path.">
  </picture>
  <figcaption>Two paths, one shared position. State identity must represent genuinely equivalent
positions under the domain and search contracts.</figcaption>
</figure>

Distinct actions can connect to the same child. Their action identities still
matter for allocation and recommendation; a shared node is not a reason to
collapse every incoming action into one action. DAG support alone does not imply
that arbitrary cycles or every game's repetition rules are handled automatically.
The current tree manager reuses a node by **(tree depth, state tag)**. The same
tag at a different depth need not share one node. Your domain must provide the
appropriate state identity and transition semantics.

## Both parents must be reconsidered

Suppose shared child S changes from `0.4` to `0.6`. Max parent A also has a child
worth `0.5`; min parent B has another child worth `0.2`.

<figure>
  <picture>
    <source media="(max-width: 600px)" srcset="../_static/diagrams/propagation-mobile.svg">
    <img src="../_static/diagrams/propagation.svg" alt="Shared S rises from 0.4 to 0.6. A maximizes with sibling 0.5 and changes from 0.5 to 0.6. B minimizes with sibling 0.2 and stays 0.2. Both parents are recomputed.">
  </picture>
  <figcaption>Affected does not mean changed. B is checked even though its value stays the same.</figcaption>
</figure>

- A: `max(0.5, 0.4) = 0.5` becomes `max(0.5, 0.6) = 0.6`.
- B: `min(0.2, 0.4) = 0.2` remains `min(0.2, 0.6) = 0.2`.

### Try an increase and a decrease

The diagram above shows an increase. Switch the shared value below to see why a
fall can matter too, and why recomputing a parent need not change its value.

```{raw} html
:file: _includes/backup.html
```

Anemone schedules all incoming parents, processes dirty ancestors in descending
depth waves, and recomputes each against its current child snapshot. Further
propagation follows parent-relevant value or best-continuation changes. Index
refresh is a separate phase. This example uses stored scalar estimates under the
stated max/min objectives; it is not a claim that arbitrary nodes mix objectives
without explicit configuration.

See {source}`ancestor waves <src/anemone/updates/ancestor_wave.py>`,
{source}`value propagation <src/anemone/updates/value_propagator.py>` and
{source}`the two-parent regression cases <tests/test_value_propagator.py>`.

## Recovery also needs the incoming structure

Saving node values alone loses the incoming-edge information needed to propagate
later changes. Parent ordering can also affect deterministic continuation. The
checkpoint contract preserves ordered incoming structure and distinguishes a
representative graph parent from the parent used for codec reconstruction.
Continue with [saving and restoring search](recovery.md).
