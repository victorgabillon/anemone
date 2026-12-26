# Bring your own game and evaluator

For a complete implementation, start with [Build your own subtraction game](build_your_game.md).
It defines its own state, legal-action generator, rules and evaluator using public
Valanga and Anemone interfaces. This page is the contract checklist to use when
adapting that example to a larger game. Keep domain rules outside search.

## Supply a state and dynamics

The state carries domain identity and terminal status. The dynamics adapter
provides legal actions, transitions and action names. Use Valanga's public
contracts; do not make Anemone own your board rules.

| Piece | Responsibility | Concrete example |
|---|---|---|
| State | Stable identity, terminal status and the interfaces required by your objective. | `ToyState` stores a scenario and node ID. |
| Legal actions | Return the supported branch-key generator, including reset/copy behavior. | `ToyBranchKeyGenerator` wraps action labels. |
| Transition | Produce the next state, terminal metadata and any domain modification data. | `ToyDynamics.step` returns a `Transition`. |
| Naming | Convert action keys to readable names and back. | Toy labels are their own action names. |

Read {source}`the complete public toy adapters <src/anemone/debug/toy_scenarios/adapters.py>`
as a small concrete implementation. They are available in the installed package,
not private test fixtures. An action iterator alone is not the complete branch
generator contract. The current manager matches both depth and state tag. Tags
must include turn or history when these affect legal play or outcomes. Keep tags
consistent with the positions that may share information; read [transpositions](graphs.md) before designing identity.

## Supply predictions and terminal outcomes

The direct evaluator provides individual and batch state evaluation and an `over`
detector. A nonterminal prediction is an `ESTIMATE`. For a known terminal state,
`check_obvious_over_events` can return the over-event **and an explicit domain
score**. That score takes precedence over the objective's terminal-score fallback.

The toy evaluator reads `heuristic_value` for predictions and `terminal_value`
for outcomes. It does not learn from the search. If your evaluator is a neural
model, its loading, weights and preprocessing remain your responsibility.

See {source}`evaluator protocols <src/anemone/node_evaluation/direct/protocols.py>`
and {source}`direct evaluation <src/anemone/node_evaluation/direct/node_direct_evaluator.py>`.
Do not use a heuristic mapping to imply a nonzero terminal reward or attach a
terminal certificate to an estimate.

## Choose the objective explicitly

Use `create_search_with_tree_eval_factory` with `NodeMaxEvaluationFactory` for
single-agent raw-score maximization, as in the tutorial. The convenience
`create_search` selects the default adversarial family and expects compatible
White/Black turn semantics. It does not infer single-agent intent from a game name.

`state_representation_factory=None` is appropriate when the evaluator needs no
separate representation. Supply the matching factory when it does. Keep
representation and evaluator contracts aligned rather than copying a consumer's
neural configuration into a generic game.

## Replace an evaluator deliberately

`runtime.set_evaluator(new_evaluator)` changes future direct evaluations and
increments its version. Existing nodes are not silently refreshed.
`reevaluate_nodes(...)` and `refresh_with_evaluator(...)` are explicit operations.
The full refresh path has additional certificate and failure rules; a
post-inference failure may require discarding/reloading partial state.

Read [prepared evaluator adoption](prepared_evaluator.md) before using its narrower
transactional contract. Its v1 two-RNG layout does not admit selective allocation.
A stored evaluator version is not a model-weight hash or scientific authentication.

## Check the integration boundary

Exercise legal transitions, explicit terminal scores, shared-state identity and
both directions of value change in your own small fixtures. Then verify
[checkpoint continuation](recovery.md) under your actual codec, evaluator and
custom policies. Chipiron is a substantial application consumer; its training,
model acceptance and activation policies are not Anemone library defaults.
