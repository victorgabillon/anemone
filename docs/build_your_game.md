# Build your own subtraction game

Two players share a pile of five stones. On your turn, take **one or two**.
Whoever takes the last stone wins. We will implement the game ourselves, then
let Anemone choose White's first move. There are no toy adapters or neural models
in this example.

## Run the complete game

Use the Python 3.14+ environment from [your first search](getting_started.md#install).
If needed, install the same public API version:

```bash
python -m pip install 'algorhino-anemone==0.9.0'
```

Download {download}`subtraction_game.py <examples/subtraction_game.py>`.
This **standalone program** includes all imports and definitions; it does not
need `first_search.py`. Save it and run:

```bash
python subtraction_game.py
```

Alongside normal search logging, you should see:

```text
stones=5: take=2, root value=1.0 (White)
```

Why take two? It leaves three. Whatever the opponent takes, you can take the rest.
The result can be checked without trusting a search library: empty piles are
losing for the player about to move; piles of 1 and 2 are winning; 3 is losing;
4 and 5 are winning. In general, positive multiples of three are losing under
optimal play. We use this rule to check the example, **not inside its evaluator**.

## Implement it one responsibility at a time

Work through the complete file from top to bottom. The excerpts below are
**parts of that file**, with its imports already in place. They explain the
contracts; they are not independent programs. The full file is downloadable above
and shown at the end if you prefer one copy/paste.

### 1. State: what position are we in?

To describe this position, we need two facts: how many stones remain, and whose
turn comes next.

```{literalinclude} examples/subtraction_game.py
:language: python
:class: code-fragment
:start-after: begin-state
:end-before: end-state
```

`Position(5)` means five stones and White to move. A frozen dataclass prevents
one transition from changing a stored parent position. The tuple `tag` includes
both pile size and turn: the same pile with the other player to move is a different
position. Anemone currently shares nodes by **(tree depth, state tag)**; identity
does not merge every equal tag at every depth.

These methods satisfy Valanga's `State` contract, plus the `turn` property used
by the default adversarial objective. `pprint` is for readable logging.

### 2. Legal actions: how does search enumerate choices?

With at least two stones, the player may take one or two. With one stone, only
taking one is legal.

```{literalinclude} examples/subtraction_game.py
:language: python
:class: code-fragment
:start-after: begin-actions
:end-before: end-actions
```

Valanga expects a `BranchKeyGeneratorP`, rather than a bare list or one-shot
iterator. `get_all`, `more_than_one`, `all_generated_keys` and `copy_with_reset`
let the opening code inspect and revisit actions. Our two-action game generates
them eagerly in the stable order `(1, 2)`; the cursor is independent in each copy.
The rules below restrict that set when fewer stones remain.

### 3. Terminal outcomes: who won, and what is the score?

When no stones remain, the player who just moved has won.

```{literalinclude} examples/subtraction_game.py
:language: python
:class: code-fragment
:start-after: begin-outcome
:end-before: end-outcome
```

At zero stones, `turn` has already changed to the player who cannot move.
The **previous** player won. `OverEvent` records that winner; the explicit score
is always from **White's perspective**: `+1` for White, `−1` for Black.
It does not change sign merely because it is Black's turn. A nonterminal state
returns `(None, None)` rather than claiming a known outcome.

### 4. Rules: apply an action without mutating its parent

A move removes stones and hands the next turn to the other player. The original
position stays available so search can also try its other move.

```{literalinclude} examples/subtraction_game.py
:language: python
:class: code-fragment
:start-after: begin-dynamics
:end-before: end-dynamics
```

`Rules` implements Valanga's ordinary `Dynamics` protocol structurally: it need
not inherit from the protocol. `step` validates the move, subtracts stones,
switches the turn and returns `Transition(next_state=...)` with terminal metadata.
Anemone's public constructor adapts this depth-independent dynamics object to its
search-time interface. You do not have to implement a depth parameter.

`action_name` and `action_from_name` round-trip an action for display and input.
After an empty pile there are no legal actions. Illegal moves raise `ValueError`;
they do not create negative piles.

### 5. Evaluation: keep an estimate separate from an outcome

Before the game ends, this example makes no informed prediction: it assigns
zero. At an ending, it reports the winner's score.

```{literalinclude} examples/subtraction_game.py
:language: python
:class: code-fragment
:start-after: begin-evaluation
:end-before: end-evaluation
```

The deliberately uninformative evaluator predicts **zero** at every nonterminal
position, with `Certainty.ESTIMATE`. It does not encode the multiples-of-three
solution. The batch method accepts Valanga `EvalItem` objects and delegates to
the same evaluator. The separate `over` detector supplies explicit terminal
scores; declaring a win in the transition alone is not the evaluator contract.

### 6. Construct, explore and read the recommendation

White tries to win, and Black tries to stop White. The search must account for
both players' choices.

```{literalinclude} examples/subtraction_game.py
:language: python
:class: code-fragment
:start-after: begin-search
:end-before: end-search
```

Here `create_search` uses its default **adversarial minimax** family: White
maximizes the fixed White score, Black minimizes it. The first tutorial explicitly
used a single-agent maximum factory; using that factory here would incorrectly
make Black cooperate with White.

Uniform selection visits depth layers. `ALL_CHILDREN` opens every legal action
requested at the selected positions. The 128-edge allowance is ample for the
small supported piles (1–8); exploration may stop earlier when the root is exact.
It is an edge allowance, not a time or memory limit. The seeded `Random` instance
is shared by construction and `explore`, including final tie-breaking. No separate
state representation is needed for this evaluator.

`result.branch_recommendation` contains the root action name and the root's
fixed-perspective evaluation. A short search can return a prediction; an action
name by itself does not prove a forced win.

## Try a change you can predict

At the bottom of the file, change `run()` to `run(4)` and update the printed pile
label to match: White should take **1**, again leaving 3. `run(6)` has root value
**−1** under perfect opposition; both first moves lose, so do not expect a unique
recommended action. Stay within the example's supported range, 1–8.

To adapt this to your own game, replace `Position`, `Rules`, `terminal_result` and
`Evaluator` while keeping the public construction pattern. Check legal actions,
parent immutability, turn identity, outcome scores and a hand-solvable position
before increasing the search size. The [integration checklist](integrating.md)
and [API reference](api.rst) give the full contracts. Next, compare
[where different selectors explore](exploration.md).

## Complete standalone file

This block contains the entire program, including imports. Copy it into
`subtraction_game.py`, or use the download at the top.

```{literalinclude} examples/subtraction_game.py
:language: python
:class: copyable
```
