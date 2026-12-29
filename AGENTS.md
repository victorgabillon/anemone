# Working in Anemone

Anemone owns game-independent tree search. Start at [create_search](src/anemone/factory.py)
and follow one step through [TreeExploration](src/anemone/tree_exploration.py).
Keep game rules in the dynamics implementation and training policy in the consumer.
Maintain the owner capability inventory and cross-language evidence described in
[CONTRIBUTING.md](CONTRIBUTING.md) and [specs/AGENTS.md](specs/AGENTS.md).

Place a search decision where its inputs are available and its effect can be tested.
Keep selection, opening, rollout allocation, continuation, evaluation, backup and
recommendation distinct. Use parameters when values vary; look for an existing hook
or callable before adding a strategy class. Compose behaviors at setup and keep
graph mutation and recovery with their current owners. For a consequential interface,
ordering, recovery or Python/Rust choice, read the
[local design review](.agents/skills/anemone-design/SKILL.md).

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

## Dependency maintenance

[Dependabot](.github/dependabot.yml) proposes monthly grouped updates; security
fixes follow repository settings independently. Review scientific and internal
library changes explicitly; never update frozen consumers or automerge them.
Keep Ruff revisions in pre-commit, project extras and Tox aligned. Dependabot
can rewrite matching duplicate pins in embedded Tox configuration. Verify Tox
minimum versions, workflow shell pins, documentation requirements, hooks and
constraints explicitly; bot proposals do not establish coherent tool identities.
Whole-repository Ruff checks in Tox and pre-commit must remain non-mutating.
Keep test foundation declarations and hash-qualified wheel URLs in
`requirements/validation-py314.txt` aligned in the same source, hash and
compatibility review; preserve earlier qualification evidence.

Use `increase-if-necessary` for pip proposals: exact tool pins remain eligible
for updates, while an already compatible runtime range keeps its supported
minimum. Raising a minimum requires an identified consumer or compatibility need.
