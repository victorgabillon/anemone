# Choosing where to search

**Why expand this node next?** A selector chooses an exploration frontier.
An exploration index supplies a heuristic quantity used by some policies.
The final recommendation is another decision, made after exploration.

(supported-selector-families)=

## Choose a starting policy

Use **Uniform** while checking a new, small game: its layer-by-layer expansion is
easy to inspect. Choose a policy that focuses the frontier only after you know
what a correct result looks like. Selectors differ in their unit of work as well
as their priorities, so one selector step is not a fair common work budget.

| Selector | What the implementation chooses | Useful when / limitation |
|---|---|---|
| {source}`Uniform <src/anemone/node_selector/uniform/uniform.py>` | A batch of unresolved nodes at the next depth layer, ordered under the root objective. It is not uniform random sampling. | Small domains and a clear baseline. A whole layer can be large; the branch allowance can truncate its requested batch. |
| {source}`RecurZipfBase <src/anemone/node_selector/recurzipf/recur_zipf_base.py>` | A path through ranked frontier branches, sampling with reciprocal-rank weights at each choice, then one frontier's openings. | You want to follow promising branches while retaining chances for lower-ranked ones. Rankings can follow misleading values. |
| Sequool | A depth, then the candidate with the smallest exploration index (shallower depth breaks index ties). Nonrecursive and recursive modes choose depths differently. | You want to control depth coverage separately from the index. The index must be meaningful for your domain; the policy name alone supplies no guarantee. |
| {source}`Linoo <src/anemone/node_selector/linoo/linoo.py>` | An eligible single-agent depth, then reciprocal-rank sampling of candidates by effective value. | Single-agent search with explicit depth policies and checkpointed counters. Its stochastic choices need the appropriate saved RNG state. |

Selectors can be composed with a priority check, which can override the base
choice. The examples here use **no priority override**, `ALL_CHILDREN`, and no
rollout continuation. Selection chooses a frontier; opening still determines
which actions to materialize, and recommendation is a later decision.

## See all four on one graph

Reuse the [seven-position graph](getting_started.md#the-game-trust-a-prediction-or-look-further):
A predicts 9 with rewards 1 and 0; B predicts 5 with rewards 6 and 4.
Save {download}`first_search.py <examples/first_search.py>` and
{download}`compare_selectors.py <examples/compare_selectors.py>` together, then run:

```bash
python compare_selectors.py
```

This executable companion uses Anemone 0.9.0. It opens the root, then performs
**one further step** with each selector, from a fresh runtime with seed 0:

```text
Uniform: parents=a,b, edges=6, root=6.0
RecurZipfBase: parents=b, edges=4, root=9.0
Sequool: parents=a, edges=4, root=5.0
Linoo: parents=b, edges=4, root=9.0
```

| After opening A and B | Second step | What the root now knows |
|---|---|---|
| Uniform | Opens both A and B's terminal children (four more edges). | Both predictions are replaced; root value is 6. |
| RecurZipfBase, seed 0 | Opens B's two terminal children. | B is worth 6, but A still predicts 9; root value stays near 9. |
| Sequool, nonrecursive, global-change index | Opens A's two terminal children. | A is worth 1, but B still predicts 5; root value is near 5. |
| Linoo, inverse depth, seed 0 | Opens B's two terminal children. | As with this RecurZipf draw, A's optimistic prediction remains. |

Values are displayed to one decimal place; nonterminal predictions have the
[tiny depth scaling](values.md) used by Anemone. The random policies can choose
differently with another seed. Uniform spent more edges in its second step;
this trace is **not a performance comparison or evidence of superiority**.
Sequool uses `index_computation=IndexComputationType.MIN_GLOBAL_CHANGE`; the
other three need no index manager for this example. The exact selector arguments
are in the companion, not inferred from family names.

## Sequool: schedule depths, then minimize an index

The current implementation separates **where in depth to look** from **which
candidate has the most attractive index**. A smaller index wins; this is not
simply "take the largest predicted reward". After the first opening in the common
graph, max backup has moved the root value
to approximately 9. The refreshed global-change path ranges are approximately
`[9, 9]` for A and `[5, 9]` for B. Half their widths gives indices **0 for A**
and **2 for B**, so nonrecursive Sequool selects A at their common depth.
Recompute these quantities after backup; the root's original estimate of zero
is no longer the path's current value.

### Nonrecursive mode: choose among unopened nodes

With `recursive_selection_on_all_nodes=False`, Sequool tracks nodes not yet
selected for opening. New depth counters start at **1**. For eligible absolute
depth {math}`d`, let {math}`d_{min}` be the shallowest eligible depth,
{math}`r=d-d_{min}+1`, and {math}`c_d` its visit count. It picks the depth with
smallest weight, then increments that depth's counter:

```{math}
w_d = c_d\,r\,[\ln(e r)]^2 + 0.0001
```

This is a **deterministic minimum**, not a random draw from those weights. Depths
1 and 3 with counts 2 and 1 have weights approximately `2.0001` and `13.2126`;
depth 1 wins. At counts 14 and 1, depth 3 wins instead. The intuition is to favor
shallower eligible work while increasing its cost as it is repeatedly selected.
Spacing in actual depth matters: depths 1 and 3 get shifted ranks 1 and 3,
not the dense ranks 1 and 2. Equal weights retain the first encountered depth.

`consider_all_lesser_tree_depth=False` restricts candidates to the selected depth.
When true, candidates at **all eligible depths up to and including** that depth
compete. Among candidates, the minimum `(index, tree_depth)` wins; a remaining
exact tie retains encounter order. The selected node is removed from this mode's
unopened registry before it is opened.

### Recursive mode: sample a relative depth inside a subtree

With `recursive_selection_on_all_nodes=True`, the factory switches to
`RandomAllSelector` and a subtree traversal. It samples a relative depth from
`1` through the stored maximum descendant depth, using weights `1, 1/2, 1/3, …`.
For a relative range 1–3, the probabilities are `6/11`, `3/11`, `2/11`.
If no descendant depth is recorded, it uses the current node's depth.
Candidates through that depth compete by index; if the winner is already opened,
selection recurses into it. This mode needs the factory's descendant-depth index
data as well as a compatible exploration index.

### Configuration details and limits

- Set an actual exploration-index strategy: `None` leaves indices without a
  meaningful ranking. The comparison explicitly uses `MIN_GLOBAL_CHANGE`.
- `random_depth_pick` is retained in `SequoolArgs` and on the selector, but is
  **not read by depth selection**. Setting it true does not randomize the
  nonrecursive schedule. The recursive mode is stochastic independently of it.
- In recursive mode, `consider_all_lesser_tree_depth` does not switch the factory
  away from its subtree candidate traversal. Use the actual mode's behavior.
- This implementation is not an automatic UCT/MCTS configuration. It does not
  attach confidence intervals or a published regret guarantee to its indices.
  Check terminal/frontier handling and checkpoint continuation on your domain
  rather than extrapolating from this tiny two-step trace.

See the exact {source}`Sequool factory <src/anemone/node_selector/sequool/factory.py>`,
{source}`depth/candidate selection <src/anemone/node_selector/sequool/sequool.py>` and
{source}`weight helpers <src/anemone/node_selector/notations_and_statics.py>`.

## A worked Linoo choice

Linoo's default `inverse_depth` policy assigns active depth `d` weight `1/(d+1)`.
For depths 1 and 3, the weights are `1/2` and `1/4`; normalized probabilities are
`2/3` and `1/3`.

```{math}
p(d) = \frac{(d+1)^{-1}}{\sum_{h \in H} (h+1)^{-1}}
```

Here {math}`H` is the set of active eligible depths. Dividing by the sum of
weights turns them into probabilities.

Within the chosen depth, candidates are ranked by their **effective** values.
Three candidates of ranks 1, 2 and 3 receive weights `1, 1/2, 1/3`, giving
probabilities `6/11, 3/11, 2/11`. These probabilities determine sampling, not
confidence that one prediction is correct.

```{math}
p(r) = \frac{1/r}{\sum_{j=1}^{m} 1/j}
```

Here {math}`m` is the number of ranked candidates at the chosen depth. The highest-ranked node is favored
but not guaranteed to be selected. Ties are ordered deterministically before
rank sampling.

The optional `opened_count_depth_index` chooses minimum
`opened_count × (depth + 1)`, then shallower depth on ties. Counts 2 at depth 1
and 1 at depth 3 both give 4, so depth 1 wins. `alternating_by_step` uses inverse
depth on odd **selector depth-selection counts** and opened-count on even counts.
That durable counter is not the application's growth-step counter. See the
[alternating policy and recovery contract](linoo_alternating.md).

## Indices are not confidence intervals

`SearchArgs.index_computation=None` uses a no-op index manager. Supported modes
include `min_global_change`, `min_local_change` and `recurzipf`.

For a path range `[2, 6]` extended by child value 8, the global-min-change helper
uses range `[2, 8]` and index `(8 − 2) / 2 = 3`. The range is not a certified
confidence interval. The recursive Zipf quantity is
`−(product of reciprocal ranks)/(depth + 1)`; it is not automatically a
normalized probability distribution over all nodes.

See {source}`index definitions <src/anemone/indices/node_indices/index_types.py>`
and {source}`exploration arithmetic <src/anemone/indices/index_manager/exploration_math.py>`.
Choose a policy compatible with your objective and recovery requirements;
[configuration](configuration.md) explains the separate controls.
