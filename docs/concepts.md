(concepts-and-ownership)=

(concepts)=

# From a position to a recommendation

In [the first tutorial](getting_started.md), A initially looks better because
its estimated score is 9 rather than B's 5. After looking at the endings,
Anemone recommends B: its best ending scores 6, while A's best scores only 1.
How does it get from those first guesses to that answer?

## Follow one real iteration

First, Anemone looks one move ahead and obtains estimates for A and B. If it
stops here, it recommends A. Looking one move further finds the final scores.
A's best is `max(1, 0) = 1`; B's best is `max(6, 4) = 6`. Comparing those
results gives `max(1, 6) = 6`, so it recommends B.

Carrying these results back toward the starting position is called **backup**.
Choosing where to look next is **selection**; choosing the move to return is
**recommendation**. A stored position is a **node**, and a move connecting two
positions is an **edge**. A **graph** stores those nodes and their connections.

In this example, the Uniform selector explores one depth layer at a time.
A limit of two edges stops after A and B; a limit of six includes all four
endings. The selector determines where to explore; the recommendation rule
uses the resulting information to choose a move.

The game supplies legal moves and final scores. An evaluator predicts scores
where an outcome is not yet known. Search decides where to spend work; it does
not define the game or train the evaluator.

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

1. **Select** where to look next: eligible positions and moves, using the
   configured selector.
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
