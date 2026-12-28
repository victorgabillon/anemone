.. _anemone-documentation:
.. _explore-game-trees-and-graphs-in-python:

Choosing a move with Anemone
============================

**Anemone is a Python library for game search.** You tell it which moves are
legal and how to score a position. It looks ahead and recommends a move.

.. _see-why-looking-further-changes-a-recommendation:

Would you choose A or B?
------------------------

In this game, **you make both moves**. First pick A or B. Then choose one of
the two endings on that side. Your goal is to get the highest score.

.. raw:: html
   :file: docs/_includes/first-search.html

.. _install-and-explore:

Run the example in Python
-------------------------

:doc:`Download and run the A/B example <docs/getting_started>` with Python
**3.14 or newer**. The script runs both searches and prints the move each
one recommends. The starting estimates are numbers written into the example.

.. code-block:: bash

   python -m pip install 'algorhino-anemone==0.9.0'

The package is called ``algorhino-anemone``. In Python, you import ``anemone``.

Try a two-player game
---------------------

:doc:`Build the five-stone game <docs/build_your_game>`. Take turns removing
one or two stones. Whoever takes the last stone wins. Can you find a first
move that wins against either reply?

Two different sequences can leave you in **the same position**. Take one
stone and let your opponent take two, or take two and let them take one.
Either way, two stones remain and it's your turn again.

Both routes take two moves. Anemone can store that position once and reuse
its search results through both paths. This is called a :doc:`transposition <docs/graphs>`.

How does the search work?
-------------------------

* :doc:`Follow one move through the search <docs/concepts>` to see how a
  score found later can change an earlier decision.
* :doc:`Compare four search strategies <docs/exploration>` to see which
  moves each explores first when it cannot check every ending.

Reference
---------

:doc:`Python classes and functions <docs/api>` ·
:doc:`Search settings <docs/configuration>` ·
:doc:`Save and resume a search <docs/recovery>` ·
:doc:`Related libraries <docs/ecosystem>`

`PyPI <https://pypi.org/project/algorhino-anemone/>`_ ·
`GitHub <https://github.com/victorgabillon/anemone>`_ ·
`Stable documentation <https://algorhino-anemone.readthedocs.io/en/stable/>`_ ·
`Latest documentation <https://algorhino-anemone.readthedocs.io/en/latest/>`_

``stable`` follows the highest eligible release tag. ``latest`` follows the
default branch. For the examples, use the package version in the tutorial.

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


.. toctree::
   :caption: Native Rust
   :maxdepth: 1

   docs/native_rust
   docs/native_interop
   Chipiron shadow (experimental) <docs/native_readiness>
   docs/native_consumer
   docs/native_neural
   specs/morpion-features-v1
   specs/search-v1
   specs/recovery-v1
   specs/stochastic-v1
   specs/parity
