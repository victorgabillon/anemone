# Recursive statistical estimates: candidate and validation gate

The following receipts/commands describe the qualified `6107740c` baseline.
For the isolated 2026-12-18 performance candidate, use
[BATCH_REVIEW.md](BATCH_REVIEW.md) and its bounded external launcher instead.
The baseline checkout, receipts and environments remain unchanged.

Audit date: 2026-12-17. Remote main was checked through the GitHub connector:

- Anemone: `0bc570898f67aece6a916d7b9c038f4bb0615fe1`, tree
  `c4244623610b12f393bc33ce22a43d9f7919314d` (unchanged from task baseline).
- Chipiron: `b86dbc9a97e9a00ef06813c88157fb201ff8e700` (unchanged).
- Main declares Anemone `0.5.0`; live [PyPI JSON metadata](https://pypi.org/pypi/algorhino-anemone/json)
  also reports `0.5.0`. The published-wheel receipt identifies
  SHA-256 `89405ae1226b5205e41d41e9fc194884fe9f65a59d5d911146d6c2c62b0575b3`.
  This matches the retained historical receipt. Only small release metadata
  was fetched; no package was downloaded. The browser's cached project page
  was stale, so the live JSON response is saved as `PYPI_METADATA.json` in the
  new runtime directory.
- The only open Anemone PR was [#78](https://github.com/victorgabillon/anemone/pull/78),
  head `fbd984ac5845fa6481f734bdcd3cdbe15be54f49`, concerning checkpoint adoption.
  Its file list has no overlap with this candidate. No checkpoint, search-node,
  evaluator-refresh, Chipiron, neural/EMA, dependency or release files change.

The explicitly requested worktree is
`/home/pompote/oldata/victor/anemone-recursive-estimates`, branch
`research/recursive-statistical-estimates`. Preserve it until validation/review
finishes; the normal checkout and other worktrees are unchanged.

The [API/scientific guide](../../source/statistical_estimates.md) describes
the architecture, missing data rules, multiplicity, transforms, limitations,
Chipiron contract and precise incremental follow-up. The new tests cover the
four cases, exact precedence, multi-level means, transpositions, duplicate
actions, variable branching/depth, partial-to-full transitions, reevaluation,
L-only changes, affine coordinates, invalid data, permutation invariance,
large finite values/cancellation, frozen results, metadata-only live access,
snapshot incompleteness, evidence preservation and a separate Fraction oracle.

## Validation status

The first candidate `60a72f89ea57c1793bc4f1366c635ff87c40b5fb` passed owner-run
focused validation: 152 tests, including 52 new statistical tests, no skips,
and 100% statement/branch coverage of its statistical module. That verified
receipt remains in `focused-01/` and `FOCUSED_01_REVIEW.json`. Its `full-01`
stopped at Pylint's duplicate traversal finding, subsequently removed by the
shared fold. The architectural revision `d3f975a0310cc2eca68c5d3c4d3d5a020e351609`
then passed `focused-02`: 168 tests, including 16 minimax tests, no skips, and
100% statement/branch coverage in both statistical and reachable modules.
`FOCUSED_02_REVIEW.json` verifies the source identities, logs and JUnit results.

The narrow follow-up `6e85f3aa8d31e323ced82d81d54463283370a625` passed
`focused-03`: 182 tests, including 82 statistical tests, no skips, and 100%
statement/branch coverage in both statistical and reachable modules.
`FOCUSED_03_REVIEW.json` verifies source identities, logs and JUnit results.
Its `full-03` passed Ruff's code checks, then stopped because a Python example
in `ARCHITECTURE_REVIEW.md` needed formatting. Later FULL stages were not reached.
The failure evidence is retained; rerunning into that directory is refused.

The formatting repair `462e4ad96afd4e36652ea6b7950ba6dafd17b002` then passed
Ruff, formatting, Pylint and mypy in `full-04`. Pyright stopped at the two private
helper imports intentionally shared inside `anemone.evidence`. The next repair
marks only those imports with `pyright: ignore[reportPrivateUsage]`, following
existing package-internal reuse elsewhere in Anemone. No global setting,
type compatibility check or public API changes. Production AST is identical to
the focused-qualified source; tests and measurement code are byte-identical.
The runner also reports the existing result path clearly on a duplicate launch,
without starting validation or changing earlier outputs. No further focused run
is needed for these comment/diagnostic changes; FULL below tests the new exact
commit. Syntax/format inspection is not test execution.

`92fb75649f28955c4825d12e89cc63e4eaae7eb3` passed Ruff, formatting, Pylint,
mypy and the positive Pyright check in `full-05`. The negative-contract gate
then failed: mypy rejected all seven invalid uses, but the nested Pyright
invocation could not resolve `valanga`. Unlike the positive check, that helper
did not select the pinned Python interpreter. `scripts/check_type_contracts.py`
now passes `--pythonpath sys.executable`, keeping both checkers in the same
environment. The expected-error fixture, required error locations and failure
conditions are unchanged. Existing Valanga 0.3.0 is reused; no installation is
needed. Production, tests and measurement source are unchanged by this repair.
The focused gate remains complete; the new exact commit still requires FULL.

Python 3.14.10 and exact existing test/tool versions were inspected. Two tiny
`venv --without-pip` environments in the new runtime directory refer to existing
dependency directories through `.pth` files; donor environments are unchanged.
No package manager or dependency download is used by the commands below.
PyTorch/CUDA/ROCm are neither required nor installed by this task.

The test donor is `anemone-0.4.1-prepare-20261115-eh4dep7d/venv`, with pytest
9.1.1, coverage 7.17.0, pytest-cov 7.1.0, Valanga 0.3.0, Atomheart 0.3.0 and
parsley-coco 0.2.0. Their retained direct URLs match the pinned validation
artifacts. The tool donor is `python314-chipiron-20261028/venv`, with Ruff
0.17.3, Pylint 4.1.3, mypy 2.4.0, Pyright 1.1.414, build 1.6.1 and twine 7.0.0.
The runner records distribution RECORD hashes and direct URLs and fails on
version drift. This reuses dependencies; it is not a fresh environment
qualification or a new verification of original wheel archive hashes.

## Exact external commands

Run from the worktree. Outputs must be new directories; failed runs are retained.
The runtime `CANDIDATE-review-06.json` seals the final local commit, tree and changed-file
hashes. The runner refuses a different commit or a dirty checkout.
The focused gate is complete; run FULL qualification into the new directory:

```bash
cd /home/pompote/oldata/victor/anemone-recursive-estimates
runtime=/home/pompote/oldata/victor/audits/anemone-recursive-estimates-20261217
"$runtime/test-env/bin/python" -I -B docs/research/recursive_estimates/validate.py full --output "$runtime/full-06"
```

Inspect `full-06/RESULT.json`, command logs and, when reached, `junit.xml`. The separate
`import-profile.log` records a cold import trace (including the standard-library
statistics dependency); it is not a throughput or baseline comparison. Return
failure evidence before proceeding if the exit code is nonzero. Do not retry into
an existing directory or remove a failed run to reuse its name.

FULL includes the repository lint/type contracts, complete tests with branch
coverage, wheel/sdist build without build isolation or downloads, strict metadata
checking, an isolated wheel extraction and installed-wheel test imports. It
keeps build staging, coverage, caches and temporary test files outside source.
Missing tools/dependencies stop the run; no installation fallback is attempted.
Each command's log, elapsed time and exit code is recorded immediately. A
successful process exits zero and writes `status: PASS`. `FAIL_OR_INTERRUPTED`
and `exit_code: null` preserve evidence of an incomplete command. Skips are
counted; new statistical tests must not be absent or skipped.

After FULL passes on that exact commit, run measurements and G34 separately:

```bash
"$runtime/test-env/bin/python" -I -B docs/research/recursive_estimates/validate.py measure --validation "$runtime/full-06/RESULT.json" --output "$runtime/measure-06"
"$runtime/test-env/bin/python" -I -B docs/research/recursive_estimates/validate.py g34 --validation "$runtime/full-06/RESULT.json" --output "$runtime/g34-06"
```

Synthetic runs use 10,000 and 100,000 nodes with variable degree, repeated
actions and transpositions. Uninstrumented timing and tracemalloc allocation
runs are separate processes. Reports distinguish preparation, reduction,
retained result bytes, peak reduction allocation and serialized bytes; inspect
both `REPORT.json` files per size. Allocation figures exclude graph preparation
and do not claim total process RSS or whole-search overhead. There are no
materialized states. One measurement per mode is diagnostic, not a statistically
robust speed comparison. Do not infer native-search speedups from it.

The same measurement command also produces `reachable-10000-{time,memory}`
and `reachable-100000-{time,memory}` reports. These compare `best_reachable`
from pinned main `0bc570898f67aece6a916d7b9c038f4bb0615fe1` with the sealed
candidate, using the identical in-memory rows for both MAX and MIN. The exact
standalone main module is extracted from the local Git object into the output
directory; no checkout, environment, package or network operation is needed.
Inputs include missing observations, ties, variable degree and transpositions.
Each result comparison includes every score and witness ID. Input and result
hashes, source identities and the baseline module are retained.

Timing excludes input preparation, imports, result hashing and explicit GC.
After one warmup per implementation/order, six measured trials alternate which
implementation runs first. Reports retain raw samples, medians and candidate/main
ratios. Separate traced runs record retained and peak reduction allocations;
instrumented times are not used as speed ratios. These are local batch-throughput
diagnostics, not native-search benchmarks or claims of statistical significance.

## Historical G34 bridge

The existing immutable bridge is
`audits/chipiron-anemone050-g34-20261211/AUTHENTICATED_GRAPH.json`, 174,322,814 bytes,
SHA-256 `3af87136bebdc0bb6270f58645d00ebd03bab65c2d1f0cb9b9dfa1d636346dfa`.
Its existing extraction receipt records 93,345 positions authenticated using
the unchanged historical Chipiron reader and Anemone 0.4.1 producer. The
scientific descriptor is
`743ca5781e4a7f81174d6a2236a52492794660f6b581c5270c1fe6c8d0fd2845`.

The diagnostic reads the bridge after verifying its pinned hash, uses the
existing per-value certainty and opening sidecars, and rechecks the input hash
afterwards. It imports no Chipiron code, performs no state replay/inference,
and never writes to the historical directory. It emits every node's L/U/source,
counts, exact-input consistency and a result hash into the new output directory.
Conflicting exact facts or missing inputs fail closed and remain in the log;
there is no imputation or relabeling of historical provenance. The detached
JSON bridge is loaded in memory, so budget more memory than its 174 MB on-disk
size. This is a diagnostic of an already authenticated snapshot, not a new
capsule authentication or a bounded-memory production reader.

Current G34 truth is known only at exact nodes. Collapsing those inputs checks
implementation consistency; it cannot measure interval coverage or calibration
on estimated nodes. No historical training targets are changed.

## Recommendation and remaining decisions

The source candidate is ready for external qualification. Recommend downstream
**read-only experimentation only after the new tests, FULL gate, performance
reports and G34 diagnostic have been reviewed**. No default activation,
training-policy integration, downstream dependency upgrade, push, merge or
publication is part of this candidate. Keep multiplicity and utility-coordinate
choices explicit in the consumer's experimental provenance. Incremental runtime
maintenance and scientific usefulness remain separate decisions.

Retain this worktree and runtime for review and failure evidence. There is no
safe cleanup to perform while validation is pending; historical directories
and dependency donors must remain untouched.
