(installation-and-quickstart)=

# Your first search

In ten minutes, search a seven-position decision tree and see why a promising
prediction can lead to the wrong action. You need Python 3.14+ and Anemone 0.9.0.
No Torch, neural checkpoint, GUI, Graphviz executable or other game package is needed.

## Install

In your chosen Python environment:

```bash
python -m pip install 'algorhino-anemone==0.9.0'
```

This tutorial targets the published 0.9.0 API. `latest` may describe changes after
that release; `stable` follows the highest eligible release tag. The distribution
name differs from the import name, `anemone`.

## The game: trust a prediction, or look further?

You choose **A** or **B**, then one more action. The objective is to maximize the
terminal reward. A looks better to the evaluator: its prediction is 9, versus 5
for B. But A's terminal rewards are only 1 and 0; B can reach 6 or 4.

<figure>
  <picture>
    <source media="(max-width: 600px)" srcset="../_static/diagrams/first-search-mobile.svg">
    <img src="../_static/diagrams/first-search.svg" alt="Root actions A and B lead to predictions 9 and 5, respectively. Their terminal children are 1, 0 and 6, 4. B has the best achievable reward, 6.">
  </picture>
  <figcaption>Predictions are estimates. Terminal rewards are outcomes supplied by the game.</figcaption>
</figure>

The companion uses Anemone's public `ToyScenarioSpec`, `ToyDynamics`, `ToyState`
and `ToyStateValueEvaluator` adapters. These define a small domain; **selection,
opening, evaluation and backup run through the production search engine**.
The adapters do not start a debugger or implement a second search engine.

```{literalinclude} examples/first_search.py
:language: python
:start-after: begin-game
:end-before: end-game
```

`children` maps each legal action label to its next position. `heuristic_value`
supplies an estimate at a nonterminal position. `terminal_value` declares an actual
terminal reward, including zero. The evaluator's terminal detector returns that
reward explicitly; a heuristic alone would not establish a terminal score.

## Configure the search

```{literalinclude} examples/first_search.py
:language: python
:start-after: begin-configuration
:end-before: end-configuration
:dedent: 4
```

The configuration has four decisions:

- **Uniform selection** visits eligible depth layers; it is not random uniform
  sampling. The no-op priority check adds no priority override.
- **ALL_CHILDREN** requests all unopened actions at the selected positions,
  subject to the budget.
- **Branch limit** counts materialized edges. Two edges reveal A and B; six
  reveal this entire tree.
- **AlmostEqualLogistic** chooses among the best equivalent actions, uniformly
  on a tie. Despite its legacy name and retained `temperature` parameter, it
  does not apply softmax here. Our best action is unique in both runs.

## Build and run

```{literalinclude} examples/first_search.py
:language: python
:start-after: begin-execution
:end-before: end-execution
:dedent: 4
```

`NodeMaxEvaluationFactory()` explicitly selects **single-agent maximization**.
The default `create_search` constructor instead uses adversarial evaluation.
The toy state's `Color.WHITE` satisfies its state interface; the explicit max
objective does not alternate between maximizing and minimizing.

The helper receives a seeded `Random` instance. The complete script creates it
with `rng = Random(0)`, builds a fresh runtime with `build_search(configuration(budget), rng)`,
and calls `runtime.explore(rng)`. The same instance drives search and final recommendation. No
state representation is required by this evaluator, so its factory is `None`.
The returned recommendation includes an action name and the **root value**;
that value is not a separate measurement of the sampled action's return.

Download the complete {download}`first_search.py <examples/first_search.py>`
(including imports), save it in your working directory, and run:

```bash
python first_search.py
```

The script prints these result lines, alongside Anemone's informational best-line
logging:

```text
budget=2: action=A, root value=9.0
budget=6: action=B, root value=6.0
```

## Change one parameter and interpret the result

```{raw} html
:file: _includes/first-search.html
```

The script calls `run(2)` and `run(6)` on separate fresh runtimes. With two edges,
search compares predictions and recommends A. With six, it knows all terminal
returns and recommends B. The root value **decreases from 9 to 6**: search has
corrected an optimistic prediction, not made the game worse.

Values are printed to one decimal place. Internally Anemone applies a very small
depth-dependent scaling to nonterminal predictions; terminal rewards are not
scaled. See [values and evidence](values.md) for the exact convention.

Try changing B's terminal reward from 6 to 0 in `GAME`. A fresh full search then
chooses B's other continuation, worth 4. Changing both B rewards below 1 makes A
the best root action. Do not compare these edited games as repeated runs of one
unchanged scientific task.

## Where next?

Understand [one search iteration](concepts.md), inspect
[configuration choices](configuration.md), or replace the toy adapters with
[your own game and evaluator](integrating.md). The [API reference](api.rst)
shows the public construction signatures and runtime operations.

## Compatibility and optional integrations

(optional-neural-evaluation)=

### Optional neural evaluation

Ordinary search does not require Torch or Coral. The `nn` extra declares
`algorhino-coral>=0.3.0,<0.4.0` and `torch>=2.16.0`. Select the intended Torch
backend before installing the extra; reuse a compatible environment and preserve
frozen scientific runtimes. A declared minimum is not a qualification of every backend.

`TorchMasterNNStateEvaluator` uses the original eager `state_evaluator.net`, with
one forward per batch under `torch.no_grad()`. Remove the `script` argument
entirely, including `script=False`; the wrapper does not compile a TorchScript model.

Construction and evaluation call `.eval()` and leave the model in evaluation mode.
The caller owns weights and optimizer state and must call `.train()` before
subsequent training. Inputs move to the configured device; the caller must place
the model on the matching device. See {source}`the neural evaluator
<src/anemone/nn/torch_evaluator.py>`.

The browser debugger and system Graphviz are separate optional integrations.
See [ecosystem boundaries](ecosystem.md), [debugging](debug_gui.md), and
[game and evaluator integration](integrating.md).
