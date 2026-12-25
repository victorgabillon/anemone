Anemone public API entrypoints
==============================

This is a curated source reference, not an automatically generated inventory of
private modules. Follow the linked definitions for signatures and docstrings.
The documentation builder does not import these modules or mock missing scientific
dependencies. Existing runtime/typing/installed-package CI validates imports and
behavior separately; a successful prose build does not replace those checks.

``anemone.SearchArgs / create_search``
  Construct a search from explicit dynamics, evaluator, selector and stopping choices.
  :source:`Source <src/anemone/factory.py>`.

``anemone.SearchRuntime``
  step/explore and runtime ownership.
  :source:`Source <src/anemone/tree_exploration.py>`.

``anemone.checkpoints``
  Checkpoint contracts and restoration; codec belongs to the domain.
  :source:`Source <src/anemone/checkpoints/__init__.py>`.

``anemone.evidence``
  Read-only reachable observations; not certified search values.
  :source:`Source <src/anemone/evidence/__init__.py>`.
