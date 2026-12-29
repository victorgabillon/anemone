# Anemone

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/victorgabillon/anemone/main/docs/_static/brand/Anemone-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/victorgabillon/anemone/main/docs/_static/brand/Anemone-horizontal.svg">
    <img src="https://raw.githubusercontent.com/victorgabillon/anemone/main/docs/_static/brand/Anemone-horizontal.png" alt="Anemone — five intertwined paths and an orange search focus" width="460">
  </picture>
</p>

Anemone is a Python library for searching game trees and directed acyclic graphs
(DAGs). Give it game rules and an evaluator, then choose where to spend the search
budget. Different paths can share a position, so search can work with
transpositions as well as a tree.

Use it to experiment with search policies while keeping game rules outside the
search implementation. The public entry point is
[`anemone.factory.create_search`](https://github.com/victorgabillon/anemone/blob/main/src/anemone/factory.py).

[Run your first search](https://algorhino-anemone.readthedocs.io/en/latest/docs/getting_started.html) ·
[Documentation (latest)](https://algorhino-anemone.readthedocs.io/en/latest/) ·
[Release docs (stable)](https://algorhino-anemone.readthedocs.io/en/stable/) ·
[PyPI](https://pypi.org/project/algorhino-anemone/) ·
[Build and contribute](https://github.com/victorgabillon/anemone/blob/main/docs/README.md)

[![PyPI](https://img.shields.io/pypi/v/algorhino-anemone)](https://pypi.org/project/algorhino-anemone/)
[![CI](https://github.com/victorgabillon/anemone/actions/workflows/ci.yaml/badge.svg?branch=main)](https://github.com/victorgabillon/anemone/actions/workflows/ci.yaml?query=branch%3Amain)
[![Documentation: latest](https://img.shields.io/badge/docs-latest-blue)](https://algorhino-anemone.readthedocs.io/en/latest/)
[![Python compatibility](https://img.shields.io/badge/Python-3.14%2B-blue)](https://pypi.org/project/algorhino-anemone/)

## Installation

Requires **Python 3.14+**. Install `algorhino-anemone`; import `anemone`.
Ordinary search uses Valanga's game contracts and does not require PyTorch or Coral.

```bash
python -m pip install algorhino-anemone
```

For neural evaluation, first choose a compatible PyTorch backend in your intended
environment, then install the optional extra:

```bash
python -m pip install 'algorhino-anemone[nn]'
```

The neural extra requires Coral 0.3.x and PyTorch 2.16.0 or newer.
Graph visualization needs the system Graphviz executable, `dot`. The `debug`
extra is available as `python -m pip install 'algorhino-anemone[debug]'`.
See [project metadata](https://github.com/victorgabillon/anemone/blob/main/pyproject.toml) for all extras and the
[changelog](https://github.com/victorgabillon/anemone/blob/main/CHANGELOG.md) for release-specific requirements.

## A small search example

Suppose a single-player game has two legal moves. Exploring move A reaches a
terminal score of 3; exploring move B reaches 7. A search using the single-agent
max-value backup can propagate 7 to the parent and recommend B. Before both
outcomes are explored, an evaluator supplies estimates for unexplored positions.
Those estimates and the known terminal scores have different evidence behind them.

Run a complete seven-position search with the
[first-search tutorial](https://algorhino-anemone.readthedocs.io/en/latest/docs/getting_started.html)
and its [standalone companion](https://github.com/victorgabillon/anemone/blob/main/docs/examples/first_search.py).
It uses the public 0.9.0 API and ordinary Python dependencies. With a two-edge
budget it recommends A from an optimistic prediction of 9; with six edges it
finds B's terminal reward of 6 and changes the recommendation. No neural model
or GUI is needed.

Then [build your own subtraction game](https://algorhino-anemone.readthedocs.io/en/latest/docs/build_your_game.html)
with a complete state, rules and evaluator.

The [wiring sketch below](#getting-started) shows the collaborators a new game
supplies; it is not a standalone program.

## From a position to a recommendation

1. **Select** a node or branch to explore.
2. **Open** the requested legal branches, creating nodes or linking existing ones.
3. **Continue**, if rollouts are enabled, by following a continuation policy.
4. **Evaluate** newly created positions and propagate values toward their ancestors.
5. Update search priorities and repeat until the stopping criterion is met.
   A recommendation rule then chooses the returned branch.

Node selection decides where to begin. Opening decides which initial branches to
materialize. Rollout continuation decides what to do after an initial edge. These
are separate choices: a rollout strategy does not replace the node selector.

With optional **selective allocation**, the runtime opens the initial batch first,
selects distinct actions per parent, and continues only those selected actions.
All new nodes still enter evaluation and backup. Initial and continuation edges
share the materialized-branch budget, so a requested rollout can be interrupted.
Requested actions, completed paths and achieved returns are different evidence.
See [selective rollouts](https://github.com/victorgabillon/anemone/blob/main/docs/selective_rollouts.md) for configuration and recovery.

## Getting started

The canonical public entry point is `anemone.factory.create_search`.

- Use `anemone.factory` to build a runnable search runtime.
- Treat `anemone._runtime_assembly` and `anemone.search_factory` as internal
  wiring layers behind that API.
- Use `SearchRecommender` only when you want the higher-level
  one-shot recommendation wrapper instead of driving the runtime directly.

**Wiring sketch, not a standalone executable example.** It requires the domain-specific collaborators listed
in its comments. For a complete executable search, use the
[first-search companion](https://github.com/victorgabillon/anemone/blob/main/docs/examples/first_search.py).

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

`create_search` uses the default minimax evaluation family. For another backup
rule, use `create_search_with_tree_eval_factory` with an explicit tree-evaluation
factory, as the linked single-agent fixture does.

## Core concepts

- `TreeNode`: the concrete structural node storing state, depth, and links.
- `AlgorithmNode`: the runtime wrapper that adds tree evaluation and
  exploration-index payloads.
- `direct_value`: the immediate evaluator output for one node.
- `backed_up_value`: the subtree-derived value propagated from children.
- exploration index: optional per-node search-priority data recomputed across
  the tree by a configured strategy.

The direct value is an evaluator's immediate answer. The backed-up value comes
from explored descendants; neither is automatically a terminal return. Exporters
and learning applications should retain the selected value's source and certainty.

## Documentation

Use the [stable documentation](https://algorhino-anemone.readthedocs.io/en/stable/)
for the latest published release. The
[latest documentation](https://algorhino-anemone.readthedocs.io/en/latest/) and
source links below follow development and may describe unreleased changes.

- [Selective rollout allocation](https://github.com/victorgabillon/anemone/blob/main/docs/selective_rollouts.md) covers allocation,
  continuation, shared budgets and checkpoint recovery.
- [Build and contributor guidance](https://github.com/victorgabillon/anemone/blob/main/docs/README.md); [agent guidance](https://github.com/victorgabillon/anemone/blob/main/AGENTS.md) maps internal changes to regression tests.

- [Reachable observations](https://github.com/victorgabillon/anemone/blob/main/docs/source/reachable_evidence.md) shows how to find
  the highest or lowest observed score and its source. Use `best_reachable`
  for a snapshot, or `ReachableEvidencePropagator` to update observations
  after each search step.
- [Preparing and installing an evaluator](https://github.com/victorgabillon/anemone/blob/main/docs/prepared_evaluator.md)
- [Sharded checkpoint materialization](https://github.com/victorgabillon/anemone/blob/main/docs/sharded_checkpoint_materialization.md)
- [Search iteration architecture](https://github.com/victorgabillon/anemone/blob/main/docs/source/search_iteration_architecture.rst)
- [Node evaluation README](https://github.com/victorgabillon/anemone/blob/main/src/anemone/node_evaluation/README.md)
- [Exploration indices README](https://github.com/victorgabillon/anemone/blob/main/src/anemone/indices/README.md)
- [Node selector README](https://github.com/victorgabillon/anemone/blob/main/src/anemone/node_selector/README.md)
- [Nodes README](https://github.com/victorgabillon/anemone/blob/main/src/anemone/nodes/README.md)
- [Search factory README](https://github.com/victorgabillon/anemone/blob/main/src/anemone/search_factory/README.md)

## Neural evaluation and recovery

`TorchMasterNNStateEvaluator` uses the supplied eager module and its original
parameters. Remove the former `script` argument, including `script=False`.
Evaluation selects evaluation mode; explicitly return to training mode before
training afterward. Model and optimizer ownership stay with the application.
See the [neural evaluator guide](https://github.com/victorgabillon/anemone/blob/main/src/anemone/nn/README.md).

Historical search checkpoints retain their producer-identity requirements.
Installing a newer package does not migrate a scientific run.

## Development

Use the [Tox configuration](https://github.com/victorgabillon/anemone/blob/main/pyproject.toml) for validation scope. Its `nn`
environment covers the optional neural integration separately from core search;
core tests alone do not validate neural behavior. Reuse a compatible environment
and review dependencies before invoking Tox, which may install packages.

For nested CLI configuration through Parsley, supply the required selector type:
partial nested input uses the nested schema and skips the parent default factory.
The [Linoo CLI test](https://github.com/victorgabillon/anemone/blob/main/tests/test_linoo_argument_contract.py) shows the contract.

Use sparse mappings for incomplete input; public partial helpers remain covered
by dedicated compatibility tests. Parsley 0.5.0 is a **test/development** dependency,
not a core search requirement. In an environment containing both packages:

```python
from dataclasses import dataclass, field
from parsley import create_parsley
from anemone.node_selector.linoo import LinooArgs
from anemone.node_selector.node_selector_types import NodeSelectorType


@dataclass
class Config:
    selector: LinooArgs = field(
        default_factory=lambda: LinooArgs(type=NodeSelectorType.LINOO)
    )


result = create_parsley(Config).parse_result(
    argv=["--selector.depth_selection_policy", "alternating_by_step"],
    extra_args={"selector": {"type": NodeSelectorType.LINOO}},
    inspect=True,
)
assert result.configuration.selector.depth_selection_policy == "alternating_by_step"
print(result.explain())
```

This parses configuration only. Inspection is optional; ordinary
`parse_arguments` collects no history. The [Parsley guide](https://github.com/victorgabillon/parsley/blob/v0.5.0/docs/configuration_inspection.md)
documents origin history, redaction and safe diagnostics. Keep historical runtime
and replay dependencies fixed when updating development validation.

Anemone owns search; [Atomheart](https://github.com/victorgabillon/atomheart)
supplies example game implementations, [Valanga](https://github.com/victorgabillon/valanga)
defines shared interfaces, and [Chipiron](https://github.com/victorgabillon/chipiron)
is one application combining search and learning.

## Independent native Rust

The `rust/` crate is an unpublished native 0.1.0 implementation requiring Rust
1.99+, independent of Python and neural libraries. Python packaging is unchanged.
See [native Rust setup and supported scope](docs/native_rust.md) for sibling-checkout
build instructions, focused checks and the shared behavioral specification.

From a documented three-repository checkout:

```bash
cargo +1.99.0 run --manifest-path rust/Cargo.toml --example first_search
```

The native learning path also includes two-player Nim and settled recovery:
`cargo +1.99.0 run --manifest-path rust/Cargo.toml --example nim_search` and
`cargo +1.99.0 run --manifest-path rust/Cargo.toml --example resume_search`.
See [native usage and architecture](docs/native_rust.md) for the supported subset.

Native Morpion 5T/5D demonstrates canonical graph sharing, legal principal-variation
replay and deterministic recovery:

```bash
cargo +1.99.0 run --manifest-path rust/Cargo.toml --offline --example morpion_search
```

For alternating Linoo, selective natural rollouts and recoverable random streams:

```bash
cargo +1.99.0 run --manifest-path rust/Cargo.toml --offline --example morpion_b2
```

This bounded example uses a native line-count heuristic and prints independently
verified legal witnesses. It does not run learning or scientific Bootstrap.
