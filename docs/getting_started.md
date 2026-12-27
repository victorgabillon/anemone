(installation-and-quickstart)=

# Your first search

```{index} !first search, !quickstart
```

You make two moves and want the highest final score. Ask Anemone to compare
your choices, first using estimates and then looking all the way to the endings.
Run the example below, then see why its recommendation changes. You need Python
**3.14+**; the example uses Anemone **0.9.0** and ordinary Python dependencies.

(install)=

## Install, download and run

Allow about two minutes once compatible Python is available; package download time
depends on your connection. In an environment you use for examples:

1. **Install** the published package:

   ```bash
   python -m pip install 'algorhino-anemone==0.9.0'
   ```

2. **Download** the complete {download}`first_search.py <examples/first_search.py>`
   and save it as `first_search.py`. This is a standalone program, including imports.
   No Torch, model checkpoint, GUI or Graphviz executable is needed.

3. **Run** it from the directory where you saved it:

   ```bash
   python first_search.py
   ```

Look for these two lines, alongside normal search logging:

```text
budget=2: action=A, root value=9.0
budget=6: action=B, root value=6.0
```

**That is your first successful search.** With little information, it recommends
A from an optimistic prediction. Looking further reveals B's better outcome.
`action` is the recommended first move; `root value` is the score currently
assigned to the starting position. `budget` limits how many move connections
search can explore: two reach A and B, and six reach every ending. The score
falls from 9 to 6 because search corrects the prediction.

If Python reports `No module named anemone`, use the same `python` command for
installation and execution. If it reports unsupported syntax or a Python version
requirement, check `python --version`; Python 3.13 and earlier cannot run this API.
The package is named `algorhino-anemone`, but the import name is `anemone`.

This tutorial uses the published 0.9.0 API. `latest` follows development;
[stable](https://algorhino-anemone.readthedocs.io/en/stable/) follows the highest
eligible release tag. The sections below explain the file you have just run.
**Displayed excerpts depend on that file's imports and definitions; they are not
separate programs.** Copy buttons are reserved for executable commands and complete files.

## The game: trust a prediction, or look further?

Choose **A** or **B**, then choose one of its two endings. **You make both
decisions; there is no opponent.** Higher scores are better. Before looking at
the endings, the example predicts 9 for A and 5 for B. Looking further reveals
A's scores of 1 and 0, and B's scores of 6 and 4.

<figure>
  <picture>
    <source media="(max-width: 600px)" srcset="../_static/diagrams/first-search-mobile.svg">
    <img src="../_static/diagrams/first-search.svg" alt="Root actions A and B lead to predictions 9 and 5, respectively. Their terminal children are 1, 0 and 6, 4. B has the best achievable reward, 6.">
  </picture>
  <figcaption>Predictions are estimates. Terminal rewards are outcomes supplied by the game.</figcaption>
</figure>

A score at an ending is a **terminal reward**. Before reaching an ending, a
function called an **evaluator** supplies an estimate. In this example, both
come from numbers written into the game description.

The file describes the game with Anemone's `ToyScenarioSpec`, `ToyDynamics`,
`ToyState` and `ToyStateValueEvaluator` helpers. They supply the rules and
scores; Anemone performs the search.

```{literalinclude} examples/first_search.py
:language: python
:class: code-fragment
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
:class: code-fragment
:start-after: begin-configuration-function
:end-before: end-configuration-function
```

Choose how much to explore and how to pick a move from the results. This
configuration makes four decisions:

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
:class: code-fragment
:start-after: begin-execution-function
:end-before: end-execution-function
```

`NodeMaxEvaluationFactory()` explicitly selects **single-agent maximization**.
The default `create_search` constructor instead uses adversarial evaluation.
The toy state's `Color.WHITE` satisfies its state interface; the explicit max
objective does not alternate between maximizing and minimizing.

The helper receives a seeded `Random` instance. The complete script creates it
with `rng = Random(0)`, builds a fresh runtime with `build_search(configuration(budget), rng)`,
and calls `runtime.explore(rng)`. The same instance drives search and final recommendation. No
state representation is required by this evaluator, so its factory is `None`.
The returned recommendation includes an action name and the **root value**:
the score assigned to the starting position from what search currently knows.
It is not a separately observed score from playing the recommended move.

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
the best root action. These edits change the game; they are not repeated searches of the original position.

## Where next?

Next, [build a subtraction game from scratch](build_your_game.md) using your
own state, rules and evaluator. Or understand [one search iteration](concepts.md)
and inspect [configuration choices](configuration.md). The [API reference](api.rst)
shows the public construction signatures and runtime operations.

## Compatibility and optional integrations

(optional-neural-evaluation)=

### Optional neural evaluation

The A/B example gets its estimates from the numbers in `GAME`. To score
positions with a neural network instead, Anemone offers the optional `nn`
extra. It declares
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
