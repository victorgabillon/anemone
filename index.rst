.. _anemone-documentation:

Explore game trees and graphs in Python
=======================================

Bring your game rules and an evaluator. **Anemone** helps you choose where to
search, propagate what you learn, and recommend an action.

Use it to study search policies, explore shared positions in a graph, or build
a game-playing application without coupling your game rules to the search engine.
Ordinary search needs neither a neural model nor a GPU.

.. container:: entry-grid

   .. container:: entry-card

      **1 · Run a search**

      Install, save one file and see a result before reading the implementation.
      :doc:`First success in about two minutes <docs/getting_started>`.

   .. container:: entry-card

      **2 · Build your own game**

      Implement a complete two-player subtraction game with state, rules and evaluation.
      :doc:`Write and run your game <docs/build_your_game>`.

   .. container:: entry-card

      **3 · Understand the choices**

      Follow values through a graph and compare what four selectors actually explore.
      :doc:`Understand one iteration <docs/concepts>` ·
      :doc:`Compare selectors <docs/exploration>`.

   .. container:: entry-card

      **Use the reference**

      Find construction signatures, configuration and checkpoint contracts.
      :doc:`Public API <docs/api>` · :doc:`Save and restore <docs/recovery>`.

See why looking further changes a recommendation
------------------------------------------------

Switch between the two search budgets below. These are actual results from the
:doc:`downloadable first example <docs/getting_started>`: a prediction favors A,
but exploring the outcomes reveals B's better reward.

.. raw:: html
   :file: docs/_includes/first-search.html

Install and explore
-------------------

Python **3.14 or newer**. The distribution is ``algorhino-anemone``;
its Python import is ``anemone``.

.. code-block:: bash

   python -m pip install algorhino-anemone

The :doc:`first-search tutorial <docs/getting_started>` uses the public 0.9.0 API
and supplies a complete downloadable script. Choose a package version and its
matching documentation when reproducing an example.

`PyPI <https://pypi.org/project/algorhino-anemone/>`_ ·
`GitHub <https://github.com/victorgabillon/anemone>`_ ·
`Stable documentation <https://algorhino-anemone.readthedocs.io/en/stable/>`_ ·
`Latest documentation <https://algorhino-anemone.readthedocs.io/en/latest/>`_

``stable`` follows the highest eligible release tag; ``latest`` follows the
default branch. Use :doc:`docs/ecosystem` to find optional game, evaluation and application
libraries. The tutorials identify the public package version they use.

.. toctree::
   :caption: Learn
   :maxdepth: 1
   :hidden:

   docs/getting_started
   docs/build_your_game
   One search iteration <docs/concepts>
   Values and evidence <docs/values>
   Graphs and shared updates <docs/graphs>
   Choosing where to search <docs/exploration>
   Opening and rollouts <docs/rollouts>

.. toctree::
   :caption: Use Anemone
   :maxdepth: 1
   :hidden:

   Your game and evaluator <docs/integrating>
   docs/configuration
   Save and restore <docs/recovery>
   docs/debug_toy_scenarios
   docs/debug_gui
   Live debug session <docs/source/debug_live_session>
   Profile performance <docs/source/profiling_foundation>

.. toctree::
   :caption: Reference and contracts
   :maxdepth: 1
   :hidden:

   Public API <docs/api>
   Selective rollout contract <docs/selective_rollouts>
   Rollout RNG recovery <docs/checkpoint_rollout_rng>
   Sharded checkpoints <docs/sharded_checkpoint_materialization>
   Alternating Linoo <docs/linoo_alternating>
   Prepared evaluator <docs/prepared_evaluator>
   Reachable evidence <docs/source/reachable_evidence>
   Statistical estimates <docs/source/statistical_estimates>

.. toctree::
   :caption: Develop
   :maxdepth: 1
   :hidden:

   Search architecture <docs/source/search_iteration_architecture>
   Contribute to the docs <docs/README>
   docs/ecosystem
   Historical material <docs/history>
