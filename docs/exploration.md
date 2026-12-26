# Choosing where to search

**Why expand this node next?** A selector chooses an exploration frontier.
An exploration index supplies a heuristic quantity used by some policies.
The final recommendation is another decision, made after exploration.

## Supported selector families

| Selector | How to think about it | Implementation |
|---|---|---|
| Uniform | Visit eligible depth layers; order nodes under the root objective. Not uniform random sampling. | {source}`Uniform <src/anemone/node_selector/uniform/uniform.py>` |
| RecurZipfBase | Follow ranked frontier branches through recursive Zipf choices. | {source}`RecurZipfBase <src/anemone/node_selector/recurzipf/recur_zipf_base.py>` |
| Sequool | A separately configured exploration policy; consult its actual configuration rather than inferring guarantees from the name. | {source}`Sequool factory <src/anemone/node_selector/sequool/factory.py>` |
| Linoo | Single-agent depth selection followed by rank-weighted frontier sampling. | {source}`Linoo <src/anemone/node_selector/linoo/linoo.py>` |

Selectors can be composed with a priority check. The tutorial uses no priority
override. These implementations do not make Anemone a default UCT/MCTS engine,
and this documentation claims no optimality or regret guarantee.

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
