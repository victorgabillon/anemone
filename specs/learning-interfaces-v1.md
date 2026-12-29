# Native learning interfaces v1

Anemone owns search state and ordered prediction application. The application owns
features, model parameters, targets, training, model identity and persistence of
those parameters. A single graph owner borrows data for computation and applies
validated outputs. No tensor, callback framework, `Clone`, `Send`, `Sync` or
filesystem bound is added to `Game`.

## Evaluation and batching

The existing owned `pending_evaluation()` remains available. The borrowed
`pending_evaluation_ref()` exposes its ordered ticket slice without copying it;
`pending_inputs()` yields `{ticket, state: &State, depth}` in exactly that order.
Iterate tickets in `chunks(batch_size)` for bounded feature/inference windows.
Keep outputs in the same order, then use `batch.response(scores)` and `apply`.
Native `evaluate_pending` uses the same protocol and now builds one response
vector directly, without copying the batch and staging a second scalar vector.

Atomic application still retains O(pending tickets) predictions/validation storage;
only feature/inference working memory is bounded by the chosen window. This is
not a claim of streaming partial mutation or O(window) total memory for a huge
complete expansion. For reevaluation, request bounded explicit node windows to
bound the pending batch itself. Serial windows propagate independently; if their
membership/order depends on values, they are a different schedule from one atomic
whole-population refresh. Choose and document that schedule in the application.

`EvaluationBatch::response` consumes at most the required length plus one input,
rejecting short/long outputs without mutating search, even for an infinite source.
Scores remain finite-checked during atomic `apply`. Feature calculation can use
borrowed states while the graph is immutable; its borrow ends before response
application. Neither path invokes Python or an external service.

## Observations

Existing `node(handle)` is O(1) checked selected access. Existing `nodes()` streams
borrowed nodes in creation order. They expose depth, state, direct/tree/effective
values, certainty, proof, opening completeness, prediction revision/generation
and adjacency counts. `child_edges(handle)` and `parent_edges(handle)` now iterate
only that node's adjacency in insertion order, preserving parallel actions and
shared parents. No whole-graph edge scan or duplicate persistent index is needed.
Invalid/foreign/pre-restore handles refuse before iteration.

The optional Morpion transport has two distinct frame surfaces. Its `state` and
each outgoing/incoming/PV `action` are canonical graph metadata; an incoming action
belongs to that edge's **parent** canonical frame. Requested `physical_state`
retains the first-discovery orientation used for evaluator inputs and scientific
state references. A consumer must not replay canonical metadata actions directly
on a physical state reference, nor assume a child's canonical frame equals its
parent's. Use the existing frame-aware replay/recommendation projection for physical
actions. Population/value consumers may use node IDs and topology without action
replay. This distinction also applies after same-backend recovery; no symmetry or
orientation conversion policy is changed by the observation inventory.

Use game-specific borrowed state accessors for semantic identity/geometry; arena
indices alone are local handles, not portable mathematical identities. Views are
available while evaluations are pending; optional values then describe an
unsettled graph. Use settled boundaries for learning observations that rely on
fully propagated values, and retain the source generation/revision with a target
if the application needs to detect later changes.

Do not conflate these data:

| Observation | Meaning |
|---|---|
| Direct prediction + generation/revision | Estimate produced/applied under that model binding; not proof of optimality |
| Tree/effective value | Search backup, which can still depend on estimates |
| Terminal outcome / forced evidence | Game/search certificate under the stated objective; no model may overwrite it through reevaluation |
| `RolloutOutcome.terminal_value` + legal path | Actual attained terminal return from that recorded continuation |

A Morpion rollout provides a justified **achieved** total move count. It is not the
optimal value of every ancestor, nor the score of an unrelated cached PV. An
application may learn from the reached states and actual remaining rollout returns,
while preserving the independently replayable physical record.

## Morpion feature feasibility

Read-only review of Chipiron's `feature_schema.py`, `feature_extractor.py`,
`entity_tokens.py` and `neural_evaluator.py` shows two distinct consumers: ordered
41-scalar handcrafted features and padded/masked entity-token families with
coordinate, direction, usage, candidate/window and optional relational fields.
The current model schemas, coordinate normalization, feature subset order and
padding masks are part of model compatibility, not generic Anemone semantics.

Native Atomheart already supplies borrowed `points()`, `played_lines()` and raw
incremental `legal_actions()` slices. Moves and raw mobility therefore need no
new rule computation or representation conversion. Native search actions may be
symmetry representatives: their count is NOT the raw legal-action feature count.
Geometry/directional usage and legal-window semantics belong in Atomheart if a
real shared feature consumer needs them. Tensor packing, masks, normalization and
model schema binding belong in the evaluator/Coral integration. Do not copy all
41 features or a Transformer solely to demonstrate the search interface.

The learning example uses a three-scalar educational feature vector computed
from the borrowed native state (constant, move count, raw mobility), with no
per-node feature cache. It is deliberately not compatible with an existing
Chipiron trained bundle. Future entity input packing can stream the same stable
geometry slices into caller-owned contiguous buffers, with explicit capacity,
ordering and masks; that work requires schema-level differential fixtures first.
