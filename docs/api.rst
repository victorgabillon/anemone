Anemone public API entrypoints
==============================

Use these entry points to construct and drive a search. The reference deliberately
covers the useful public surface, not every internal module. Signatures are
included directly from source without importing Anemone, Torch or game backends.
Names such as ``SearchRuntime`` are public aliases; legacy names remain compatible.
The code blocks show signatures and definitions in context, rather than complete
programs. Start with the :doc:`standalone game tutorial <build_your_game>` to copy
a complete implementation.

Construction
------------

``anemone.create_search``
~~~~~~~~~~~~~~~~~~~~~~~~~

Build a runtime with the default adversarial tree-evaluation family. Supply
dynamics, a starting state, configuration and a direct evaluator. Heuristic scores
follow White-max / Black-min semantics; compatible state turn data is required.

.. literalinclude:: ../src/anemone/factory.py
   :language: python
   :start-at: def create_search[
   :end-at: ) -> TreeExploration[AlgorithmNode[StateT]]:

``state_type`` declares the state type; it does not select a single-agent objective.
``state_representation_factory`` may be ``None`` for an evaluator that needs no
separate representation. ``notify_progress`` and ``hooks`` are optional.
The two keyword-only rollout overrides require matching opt-in configuration.
The result is a ``SearchRuntime`` (the public alias of ``TreeExploration``).
Domain, policy or evaluator incompatibilities propagate as construction errors;
there is no automatic conversion between incompatible game contracts.

``anemone.create_search_with_tree_eval_factory``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use an explicit tree-evaluation family, for example ``NodeMaxEvaluationFactory``
for single-agent maximization. This is the constructor in the
:doc:`complete first-search example <getting_started>`.

.. literalinclude:: ../src/anemone/factory.py
   :language: python
   :start-at: def create_search_with_tree_eval_factory[
   :end-at: ) -> TreeExploration[AlgorithmNode[StateT]]:

The evaluator keyword here is **master_state_evaluator**; the convenience
constructor uses **master_state_value_evaluator**. Keep this distinction when
copying keyword arguments. ``node_tree_evaluation_factory`` is required here.

Configuration and policies
--------------------------

``SearchArgs`` is an alias of the following dataclass:

.. literalinclude:: ../src/anemone/factory.py
   :language: python
   :start-at: @dataclass
   :end-before: SearchArgs = TreeAndValuePlayerArgs

See :doc:`configuration` for defaults, budgets and an annotated selective-rollout
fragment, and :doc:`exploration` for selector/index semantics. Important types:

* :source:`ComposedNodeSelectorArgs <src/anemone/node_selector/composed/args.py>`:
  priority and base-selector configuration.
* :source:`OpeningExpansionConfig <src/anemone/tree_manager/opening_expansion_config.py>`:
  one-ply by default; rollout settings are opt-in.
* :source:`OpeningExpansionBudget <src/anemone/tree_manager/opening_expansion_budget.py>`:
  native expansion capacity and resource callback contract.
* :source:`RolloutAllocationConfig <src/anemone/rollouts/allocation.py>`:
  initial-action allocation, separate from continuation.
* :source:`Recommendation rules <src/anemone/recommender_rule/recommender_rule.py>`:
  best-equivalent selection and supported stochastic rules.

Runtime operations and results
------------------------------

.. py:class:: anemone.SearchRuntime

   Public alias of ``TreeExploration``. Construct it through a public factory;
   its low-level dataclass constructor is not a minimal game-integration API.

   .. py:method:: step(*, expansion_budget=None)

      Perform one growth iteration and return ``TreeGrowthStepReport``. Optional
      ``OpeningExpansionBudget`` limits this expansion. Resource interruption may
      finalize an incomplete rollout prefix; an admission refusal is distinct.
      See :doc:`rollouts` and :doc:`selective_rollouts`.

   .. py:method:: explore(random_generator)

      Run repeated exploration under the stopping criterion, then sample the
      recommendation using the supplied ``random.Random``. Returns
      ``TreeExplorationResult`` with ``tree`` and ``branch_recommendation``.
      The recommendation's ``recommended_name`` is the readable root action;
      ``evaluation`` is the root value, not a separately measured selected return.
      The :doc:`tutorial <getting_started>` demonstrates actual usage.

   .. py:method:: set_evaluator(new_evaluator)

      Change future direct evaluation and increment evaluator version. Does not
      refresh existing node predictions or authenticate model weights.

   .. py:method:: reevaluate_nodes(nodes)

      Explicitly reevaluate a sequence of nodes and return ``ReevaluationReport``:
      requested, reevaluated, changed, skipped-terminal and skipped-certified
      counts, plus evaluator version. Graph structure remains unchanged.

   .. py:method:: apply_node_value_updates(updates, *, recompute_backups=True, allow_missing=True)

      Apply ``NodeValueUpdate`` items addressed by public node ID. Returns
      ``NodeValueUpdateResult`` including missing IDs. With ``allow_missing=False``,
      missing IDs raise ``ValueError`` before application. Recomputed ancestor
      backups and derived indices follow the existing propagation path.
      This is a direct-value update API, not an arbitrary graph mutation API.

Source and exact types: :source:`runtime <src/anemone/tree_exploration.py>`.
The step report fields are taken directly from their declaration:

.. literalinclude:: ../src/anemone/tree_exploration.py
   :language: python
   :start-at: class TreeGrowthStepReport:
   :end-before: def _selected_node_summary

Optional timing/report fields may be absent. Counts of new nodes and branches
are different with transpositions. A report of a completed step does not certify
that every path reached a terminal state.

.. _checkpoints-and-evaluator-refresh:

Checkpoints and evaluator refresh
---------------------------------

``anemone.checkpoints.load_search_from_checkpoint_payload``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Restore saved search state using the caller's compatible domain codec, dynamics,
evaluator and configuration. It does not evaluate every saved node, load model
weights or authenticate consumer scientific provenance.

.. literalinclude:: ../src/anemone/checkpoints/load.py
   :language: python
   :start-at: def load_search_from_checkpoint_payload[
   :end-at: ) -> TreeExploration[AlgorithmNode[StateT]]:

The default tree-evaluation factory is adversarial when omitted. Restore a
single-agent runtime with its compatible explicit factory. ``state_cache_capacity``
bounds decoded-state retention; zero disables retention. Incompatible payloads,
required RNG omissions or enabled/disabled selective-mode mismatches are rejected
through restore validation. Allocation counts, seeds and external policy identities
remain caller-verified. See :source:`CheckpointRestoreError and validation <src/anemone/checkpoints/load.py>`.

Use :source:`build_search_checkpoint_payload <src/anemone/checkpoints/build.py>`
with the domain codec to export; :source:`checkpoint file IO <src/anemone/checkpoints/io.py>`
provides encoding/read/write functions. The
:doc:`typed sharded materialization guide <sharded_checkpoint_materialization>`
returns a complete in-memory payload; it does not construct a runtime.
:source:`load_search_from_sharded_checkpoint <src/anemone/checkpoints/sharded_restore.py>`
is the streaming runtime restoration entry point. :doc:`recovery` explains which
state must travel together.

``runtime.refresh_with_evaluator``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. literalinclude:: ../src/anemone/tree_exploration.py
   :language: python
   :start-at:     def refresh_with_evaluator(
   :end-at:     ) -> ReevaluationReport:
   :dedent: 4

Default scope is ``frontier``, batch size 64. Supported scopes and positive batch
size are validated; direct forced certificates require the appropriate validator.
A failure after inference starts can leave a partial refresh: discard/reload the
quiescent runtime. Read :doc:`prepared_evaluator` before using its separate,
narrower prepared-adoption contract.

Evaluator interfaces and evidence
---------------------------------

:source:`MasterStateValueEvaluator and OverEventDetector <src/anemone/node_evaluation/direct/protocols.py>`
  Direct individual/batch prediction and explicit terminal detection. See
  :doc:`integrating` for domain score ownership and an installed-package example.

:source:`Reachable evidence <src/anemone/evidence/__init__.py>`
  Read-only reachable observations under the :doc:`source/reachable_evidence`
  contract. Distinct from certified search values and statistical sample counts.

:doc:`source/statistical_estimates`
  Statistical projections with explicit counting semantics; they do not silently
  replace backup or a consumer's scientific acceptance policy.

Optional integrations
---------------------

The base tutorial requires no neural runtime or GUI. Neural evaluation uses the
optional ``nn`` extra and compatible Coral/PyTorch versions. The debug tools and
system Graphviz have separate requirements; see :doc:`debug_gui` and
:doc:`debug_toy_scenarios`. ``SearchRecommender`` is the secondary recommendation-only
wrapper; prefer the explicit runtime for stepwise control and inspection.
