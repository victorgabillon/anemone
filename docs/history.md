# Historical material and reproducibility

This maintained navigation intentionally excludes generated module inventories,
benchmarks and dated research reports from ordinary guide/search navigation.
They remain preserved in [repository history](https://github.com/victorgabillon/anemone/tree/e9061579f4ddd8a3ee271e666efd85428582b414/docs)
and in their original retained experiment evidence. Exclusion is not deletion.

Use a report's commit, dependency/source hashes, recipe, artifacts and validation
scope. An old proposal may describe a capability that was later implemented or
rejected. It is not a current operational instruction or a new qualification.
`latest` documents development; `stable` must track a released tag. Never move a
release tag merely to refresh its documentation or relabel historical results.

## Find retained material

These source records remain at their original paths. Their dates, source identities
and original claims are preserved; use the current guide for current behavior.

| Retained record | Current reading path |
|---|---|
| [Selective rollout inspection and release evidence](selective_rollouts.md#inspection-and-architecture) | [Opening and rollouts](rollouts.md), then the maintained contract at the same original URL. |
| [Sharded checkpoint design and staged implementation](source/sharded_runtime_checkpoints.md) | [Sharded materialization](sharded_checkpoint_materialization.md) and [recovery](recovery.md). The old opening describes an earlier planned stage. |
| [Recursive-estimate research notes](research/recursive_estimates/README.md) | [Statistical estimates](source/statistical_estimates.md). |
| [Scientific refresh review](research/scientific_refresh/README.md) | [Prepared evaluator contract](prepared_evaluator.md). |
| [Bounded resolver score contract](research/bounded_resolver_score/score_contract.md) | Retained research contract, not a general search default. |
| [Python 3.14 migration record](maintenance/python314_migration.md) | Current package metadata and [installation](getting_started.md). |
| [Earlier CI performance audit](ci-performance.md) | Current CI/Tox configuration; old Python/job names and case counts describe that audit. |
| [Former generated documentation entry point](source/index.rst) | The [public API](api.rst) now exposes curated signatures without importing the runtime. |

Nested source READMEs remain available in the repository beside their components.
The maintained search architecture and evidence guides are linked directly from
the main navigation; archived generated module inventories are not presented as
current API contracts.
