# Installation and quickstart

This guide targets the planned **0.8.0** release. Installation commands
are prospective until that version is published on PyPI; a source checkout
does not establish publication. Preserve existing scientific environments.

The Python requirement and runtime dependencies are declared in
[project metadata](../pyproject.toml). Examples target Python 3.14; a higher version is not automatically qualified.
Select a released version deliberately; a development checkout can differ from PyPI.

```bash
python -m pip install algorhino-anemone==0.8.0
```

This command is installation guidance, not part of building these docs.
Inspect resolved dependencies and reuse an existing compatible environment where
possible. Preserve frozen scientific environments and record actual package origins.

`SearchArgs` and `create_search` are the public construction vocabulary.
A runnable search also needs a concrete domain state/dynamics, evaluator,
selector/opening policy and stopping criterion; there is no universal game-free
one-line search. Follow the [search iteration guide](source/search_iteration_architecture.rst).
Neural, profiling and GUI integrations are optional; the core documentation build
imports none of them. See [selective rollouts](selective_rollouts.md) before treating
requested actions or interrupted continuations as achieved training returns.

## Optional neural evaluation in 0.8.0

Ordinary search does not require Torch or Coral. The `nn` extra requires
Coral >=0.3.0,<0.4.0 and Torch >=2.16.0. Select the intended Torch backend
first in an approved environment; do not let an installer choose an unintended
GPU stack or modify a frozen scientific runtime.

`TorchMasterNNStateEvaluator` uses the original eager module, with one forward
per batch. Remove the `script` argument, including `script=False`. The consumer
retains weights and optimizer ownership; explicitly select training mode after
evaluation before training. Historical scientific recovery identities remain strict.
