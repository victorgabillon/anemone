.. _anemone-documentation:

Explore game trees and graphs in Python
=======================================

Bring your game rules and an evaluator. **Anemone** helps you choose where to
search, propagate what you learn, and recommend an action.

Use it to study search policies, explore shared positions in a graph, or build
a game-playing application without coupling your game rules to the search engine.
Ordinary search needs neither a neural model nor a GPU.

**Start here:** :doc:`Run your first search <docs/getting_started>` ·
:doc:`Browse the API <docs/api>`

.. figure:: docs/_static/diagrams/first-search.svg
   :alt: A is predicted to score 9 but reaches rewards 1 and 0. B is predicted to score 5 but reaches 6 and 4. A complete search recommends B.

   Look beyond the prediction: in our first example, more search changes the
   recommendation from A to B.

.. container:: entry-grid

   .. container:: entry-card

      **Run your first search**

      Follow a small decision tree from legal actions to a real result.
      `Start the tutorial <docs/getting_started.html>`_.

   .. container:: entry-card

      **Understand the algorithms**

      Separate predictions, search values and evidence.
      `Understand search <docs/concepts.html>`_.

   .. container:: entry-card

      **Bring your own game**

      Supply state, transitions and evaluation through explicit contracts.
      `Read the integration guide <docs/integrating.html>`_.

   .. container:: entry-card

      **Find an API contract**

      Construction, configuration, runtime operations and recovery.
      `Browse the reference <docs/api.html>`_.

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
default branch. A documentation version describes software capabilities, not
the acceptance of any particular experiment. See :doc:`docs/ecosystem` for
optional domain, evaluation and application libraries.

.. toctree::
   :caption: Learn
   :maxdepth: 1

   docs/getting_started
   One search iteration <docs/concepts>
   Values and evidence <docs/values>
   Graphs and shared updates <docs/graphs>
   Choosing where to search <docs/exploration>
   Opening and rollouts <docs/rollouts>

.. toctree::
   :caption: Use Anemone
   :maxdepth: 1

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

   Search architecture <docs/source/search_iteration_architecture>
   Contribute to the docs <docs/README>
   docs/ecosystem
   Historical material <docs/history>
