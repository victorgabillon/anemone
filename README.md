# anemone

[Documentation](index.rst) · [Build and contribute](docs/README.md)

`anemone` is a Python library for tree search over `valanga` game states. It
separates structural tree storage, runtime search state, node evaluation,
exploration indices, and selector/opening logic so different search policies can
share one coherent runtime.

## Overview

The main architectural split is:

- structure: `TreeNode` and `ITreeNode`
- runtime: `AlgorithmNode` and `TreeExploration`
- evaluation: direct evaluation plus backed-up tree evaluation
- exploration: per-node exploration-index payloads and tree-wide recomputation
- selection: selectors and opening instructions that decide what to expand next

## Installation

This guide targets the planned **0.8.0** release. Installation commands
are prospective until that version is published on PyPI; a source checkout
does not establish publication. Preserve existing scientific environments.

Anemone requires Python **3.14 or higher**. CPU release validation uses
standard CPython **3.14.10** (GIL enabled, `PYTHON_JIT=0`). Runtime dependencies
use the published `valanga==0.3.0`; the current development test extras use
`atomheart==0.3.2` and `parsley-coco==0.3.0`. Version 0.8.0 requires
Coral 0.3.x and Torch >= 2.16.0 only for the optional neural extra.
Ordinary search does not require either neural dependency.

For a nested CLI override, Parsley 0.3 uses the nested schema and skips the
parent default factory. Supply the required selector type separately. The
[Linoo CLI test](tests/test_linoo_argument_contract.py) shows how to pass
just the typed discriminator while leaving the policy to the command line.

Run `tox --workdir /path/to/private/anemone-tox` for complete validation.
`requirements/validation-py314.txt` selects verified public foundation wheels
by URL and SHA-256 for both local tox and CI.

Published distribution names:

```bash
pip install algorhino-anemone
```

Optional extras:

```bash
pip install algorhino-anemone[nn]
pip install algorhino-anemone[debug]
```

Debug snapshot export and the debug browser's SVG rendering also require the
system Graphviz executable (`dot`).

See the [changelog](CHANGELOG.md) for versioned features and fixes.

## Getting started

The canonical public entry point is `anemone.factory.create_search`.

- Use `anemone.factory` to build a runnable search runtime.
- Treat `anemone._runtime_assembly` and `anemone.search_factory` as internal
  wiring layers behind that API.
- Use `TreeAndValueBranchSelector` only when you want the higher-level
  one-shot recommendation wrapper instead of driving the runtime directly.

The following wiring sketch requires the domain-specific collaborators listed
in its comments. For a complete executable search fixture, see the
[selective rollout integration test](tests/test_selective_rollout_integration.py).

```python
from random import Random

from anemone.factory import SearchArgs, create_search

# Domain-specific collaborators omitted for brevity:
# - YourStateType
# - your_dynamics
# - starting_state
# - your_evaluator
# - your_selector_args
# - your_opening_type
# - your_stopping_criterion
# - your_recommender_rule
args = SearchArgs(
    node_selector=your_selector_args,
    opening_type=your_opening_type,
    stopping_criterion=your_stopping_criterion,
    recommender_rule=your_recommender_rule,
)

runtime = create_search(
    state_type=YourStateType,
    dynamics=your_dynamics,
    starting_state=starting_state,
    args=args,
    random_generator=Random(0),
    master_state_value_evaluator=your_evaluator,
    state_representation_factory=None,
)

result = runtime.explore(Random(0))
print(result.branch_recommendation.recommended_name)
```

## Core concepts

- `TreeNode`: the concrete structural node storing state, depth, and links.
- `AlgorithmNode`: the runtime wrapper that adds tree evaluation and
  exploration-index payloads.
- `direct_value`: the immediate evaluator output for one node.
- `backed_up_value`: the subtree-derived value propagated from children.
- exploration index: optional per-node search-priority data recomputed across
  the tree by a configured strategy.

## How it works

- `create_search(...)` assembles the runtime, direct evaluator, selector
  factory, tree-evaluation factory, and tree manager.
- The initial tree is created with a directly evaluated root node.
- A selector chooses which node or branch to open next.
- The tree manager expands the structure and creates any new runtime nodes.
- Direct evaluation fills `direct_value` on newly created nodes.
- Upward propagation recomputes `backed_up_value`, branch ordering, and
  principal variation.
- Exploration-index payloads are refreshed for the next iteration.

## Documentation

- [Selective rollout allocation](docs/selective_rollouts.md) covers allocation,
  continuation, shared budgets and checkpoint recovery.
- [Contributor guidance](AGENTS.md) maps search changes to regression tests.

- [Reachable observations](docs/source/reachable_evidence.md) shows how to find
  the highest or lowest observed score and its source. Use `best_reachable`
  for a snapshot, or `ReachableEvidencePropagator` to update observations
  after each search step.
- [Preparing and installing an evaluator](docs/prepared_evaluator.md)
- [Sharded checkpoint materialization](docs/sharded_checkpoint_materialization.md)
- [Search iteration architecture](docs/source/search_iteration_architecture.rst)
- [Node evaluation README](src/anemone/node_evaluation/README.md)
- [Exploration indices README](src/anemone/indices/README.md)
- [Node selector README](src/anemone/node_selector/README.md)
- [Nodes README](src/anemone/nodes/README.md)
- [Search factory README](src/anemone/search_factory/README.md)

## Optional neural validation

`TorchMasterNNStateEvaluator` uses the supplied eager module directly. Its
`script` option is removed. Batch conversion, value interpretation and the
original parameters remain shared with the consumer; no compiler is introduced.
`tox -e nn` explicitly exercises the installed `nn` extra using the hash-pinned
CPU Torch artifact. This environment is also included in default CI, so the
optional path cannot be inferred healthy from the core-only suite.
Installed CPU compatibility acceptance covers Torch 2.16.0 and Coral 0.3.0.
Historical environments and search recovery producer checks are unchanged.
