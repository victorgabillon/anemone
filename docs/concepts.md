(concepts-and-ownership)=

(concepts)=

# From a position to a recommendation

**Which action should I take, given the search I can afford?** Anemone builds
information about possible continuations, propagates values through the graph,
and applies a recommendation rule when exploration stops.

The game supplies legal actions, transitions and terminal outcomes. An evaluator
predicts values where an outcome is not yet known. Search decides where to spend
work; it does not define the game or train the evaluator.

## One iteration, six responsibilities

<figure>
  <picture>
    <source media="(max-width: 600px)" srcset="../_static/diagrams/iteration-mobile.svg">
    <img src="../_static/diagrams/iteration.svg" alt="Select a frontier; open requested initial actions; optionally allocate and continue rollouts; evaluate new positions; propagate values to ancestors; refresh indices before the next selection.">
  </picture>
  <figcaption>Recommendation happens after exploration, not at every structural opening.
These are responsibilities: legacy nonselective rollouts interleave opening and
continuation; selective mode opens the full initial batch before continuation.</figcaption>
</figure>

1. **Select** eligible nodes and branches using the configured selector.
2. **Open** the requested actions, creating positions or connecting existing ones.
3. **Continue**, if configured, beyond initial children. In selective mode,
   allocation chooses which initial actions receive a continuation.
4. **Evaluate** new positions, distinguishing predictions from terminal outcomes.
5. **Propagate** changed values and best continuations through affected ancestors.
6. **Refresh indices** used by subsequent exploration, where configured.

`runtime.step()` performs one growth iteration and returns a report.
`runtime.explore(rng)` repeats exploration under its stopping criterion and then
returns the graph plus a branch recommendation. See the
[phase and ownership contract](source/search_iteration_architecture.rst).

## Follow one real iteration

In [the tutorial](getting_started.md), the first Uniform selection opens the root's
A and B edges. The evaluator supplies predictions approximately 9 and 5. Max backup
selects 9. With a branch budget of two, exploration ends and the recommendation is A.

With budget six, the next depth layer opens both children's terminal alternatives.
A backs up `max(1, 0) = 1`; B backs up `max(6, 4) = 6`; the root backs up
`max(1, 6) = 6`. B is now the recommended action. The selector determined where to
explore; the recommendation rule determined what to return.

## The vocabulary that keeps the decisions separate

| Term | Question it answers |
|---|---|
| State / position | What situation does the game represent? |
| Node / edge | What position and action connection does the search store? |
| Selection | Where should the next expansion begin? |
| Opening | Which requested initial actions become graph edges? |
| Allocation | Which newly opened initial actions receive a continuation? |
| Continuation | Which action follows at each later rollout step? |
| Backup | How do current child values affect their ancestors? |
| Recommendation | Which root action is returned after exploration? |

A [transposition](graphs.md) lets several action sequences share one stored
position. A [rollout](rollouts.md) adds a path beyond an initial edge. Neither
changes the ownership of game rules.

## What the library does not establish

A larger predicted value is not proof of a larger achievable reward. A completed
search step is not proof that all requested rollouts completed. An experiment's
scientific acceptance, model training and activation are consumer responsibilities.
Read [values and evidence](values.md) before interpreting search output, and
[recovery](recovery.md) before depending on reproducible continuation.
