# Values, backup and evidence

**What does a number at a node actually mean?** Keep the evaluator's prediction,
the value derived from children, and the value currently used for decisions
separate. They can disagree without indicating a bug.

## Direct, tree and effective value

For single-agent maximization, let {math}`D(n)` be the direct value, and let {math}`T(n)` be
the best current effective child value. With scalar estimates:

```{math}
T(n) = \max_{c \in C_{\mathrm{open}}(n)} V(c)
```

In words: take the best effective value among the children already opened.
The formula applies when that set is nonempty.

When opening is incomplete and both candidates exist, the effective value {math}`V(n)`
is the objective-preferred candidate among `D(n)` and `T(n)`; tree wins a tie.
Once all branches are generated, tree is used when available. With no tree value,
direct is the fallback. These are selection semantics, **not an upper-bound proof**.

For example, direct `0.5` and one opened child `0.2` give tree `0.2` but effective
`0.5` while another action remains unopened. If complete opening establishes
that the best child is `0.2`, effective becomes `0.2`.

All numbers in this page's conceptual arithmetic denote stored/effective scores.
For raw nonterminal evaluator predictions at depth `d`, the implementation stores
the following scaled score:

```{math}
D(n) = s_{\mathrm{raw}} \left(\frac{1}{0.99999999}\right)^d
```

This factor is slightly greater than one; it is not
a conventional discount below one. Terminal rewards are supplied separately.

Sources: {source}`canonical value selection <src/anemone/node_evaluation/common/canonical_value.py>`
and {source}`direct score scaling <src/anemone/node_evaluation/direct/score.py>`.

## More information can increase or decrease a value

A fully opened max node with children `0.9, 0.6, 0.2` has value `0.9`.
If the second child improves to `1.0`, backup becomes `1.0`. If its revised
prediction then falls to `0.85`, backup falls to `0.9` and the first child becomes
best again. Backup uses the **current child snapshot**, not the highest value ever
observed. See {source}`backup invariants <tests/test_single_agent_max.py>`.

The tutorial gives a larger example: the root's estimated 9 becomes the achieved
optimum 6 after the entire small game is explored. That does not justify a general
claim that more search always improves or always decreases the number.

## Single-agent and adversarial conventions

`NodeMaxEvaluationFactory` maximizes raw scores without alternating by turn.
The default adversarial factory uses the existing **white-max / black-min**
convention for heuristic scores. Given estimated children `0.1, 0.9`, White
prefers `0.9`, Black prefers `0.1`. Do not negate every child value again.

Exact outcomes also carry over-event semantics, so their ordering is not fully
described by that scalar rule. See {source}`evaluation ordering <src/anemone/values/evaluation_ordering.py>`
and the [construction reference](api.rst).

## Terminal is not the same as solved

| Value kind | Meaning |
|---|---|
| `ESTIMATE` | A prediction or still-unsolved derived value; not a terminal certificate. |
| `TERMINAL` | The node's own game state is terminal, with an explicit outcome. |
| `FORCED` | An exact value at a nonterminal node under the applicable proof policy. |

For a child-derived value at a single-agent max node, all legal children must be
opened and exact for the default policy to certify the parent. Terminal children worth 3 and 7 can produce
a nonterminal `FORCED(7)` parent. Discovering one return of 7 alone does not prove
that no unopened action can do better. Adversarial proof has its own rule: an
exact winning child can establish a winning parent before complete opening.

The game/evaluator must deliberately provide terminal reward. The default
single-agent objective's terminal score is zero when no explicit score is
provided. See {source}`proof policies <src/anemone/backup_policies/proof.py>` and
[implementing an evaluator](integrating.md#supply-predictions-and-terminal-outcomes).

## Evidence is more than one score

| Information | What it establishes | What it does not establish |
|---|---|---|
| Direct prediction | What the supplied evaluator estimates | A reachable reward or a proof bound |
| Backed-up value | What current child information implies under the policy | An independent sample or historical maximum |
| Achieved terminal return | A completed domain outcome | Global optimality by itself |
| Reachable evidence | Extrema of caller-supplied local observations, with a witness | The number of independent random observations |
| Statistical estimate | A separate statistical summary with explicit counting rules | An automatic replacement for search value |
| Certified information | A claim supported by the relevant exact/proof contract | Arbitrary model correctness or consumer acceptance |

The advanced [reachable evidence](source/reachable_evidence.md) and
[statistical estimates](source/statistical_estimates.md) contracts specify these
projections. Reachable evidence is a generic observation projection; terminal facts are one
adapter. Counting depends on the projection: recursive statistical means retain
distinct-action multiplicity even when actions share a child. For action values
`0, 90, 90`, that mean is 60, not the 45 obtained by deduplicating child identities:

```{math}
\mu = \frac{0 + 90 + 90}{3} = 60
```

Each distinct action contributes in this recursive projection, even if two actions
lead to one shared node. This is a counting convention, not a claim of independent samples.
 Anemone does not infer a consumer's training eligibility,
model acceptance or activation policy from any of these fields.
