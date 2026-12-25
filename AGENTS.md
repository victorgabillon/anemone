# Working in Anemone

Anemone owns game-independent tree search. Start at [create_search](src/anemone/factory.py)
and follow one step through [TreeExploration](src/anemone/tree_exploration.py).
Keep game rules in the dynamics implementation and training policy in the consumer.

- Distinguish the direct evaluation, backed-up value and achieved terminal return.
  For a score change, show which one changed on a small tree and why.
- For [selective rollouts](docs/selective_rollouts.md), trace initial allocation
  separately from continuation. Cover interruption by the shared budget. Count
  completed paths separately from requested actions.
- For checkpoint changes, compare uninterrupted execution with a cold restore.
  Check parent order and the next random draws in each affected stream. Start with
  [ordered continuation](tests/test_checkpoint_ordered_continuation.py) and
  [rollout RNG](tests/test_checkpoint_rollout_rng.py).
- For public type changes, check [accepted calls](tests/typing/contracts.py)
  and [rejected calls](tests/typing/invalid.py). Distinguish a source check from
  the installed-package run in the repository's `py314` environment.

## Review and validation

Read the caller and its regression test before adding an abstraction. Use the
smallest check that distinguishes the behavior, then the relevant environments
in [Tox](pyproject.toml) and [CI](.github/workflows/ci.yaml). Source tests do not
replace installed-package evidence. Follow applicable local execution policies.

Preserve scientific results, provenance and frozen dependencies. Prefer removing
obsolete designs through recoverable history over speculative compatibility;
require a named consumer and tested need for any compatibility layer. Report the
exact revision, checks and consumer follow-up, distinguishing a merge from a
package release. Check unique work, live users and dependencies before cleanup.
