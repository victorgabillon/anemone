# Witness batch performance revision, 2026-12-18

This isolates the remaining engineering question before proposing the generic
statistical L/U API for main. The qualified baseline is
`6107740c73f90fd97f266ab2b07f0a372f66619a`, tree
`e6e0c9d34b8afec490f985c7c5d79920ed50b548`; pinned main is
`0bc570898f67aece6a916d7b9c038f4bb0615fe1`.

The original checkout is referenced by active sessions. This revision uses the
explicitly authorized worktree
`/home/pompote/oldata/victor/anemone-recursive-estimates-batch`, branch
`perf/recursive-estimates-batch`. It creates no environment and changes no
Chipiron dependency, checkpoint code, PR #78 files or running experiment.

## Cost and scope

The qualified batch path is:

`best_reachable -> _fold_bottom_up -> reduce_node -> reduce_reachable`

Its child stream is `child_results -> (id, result) -> generator unpack -> reducer`.
Pinned main uses one `_child_observations` generator yielding the result directly.
At 100k nodes / 233,328 represented edges, the qualified path therefore adds
233,328 transient pairs and a second generator advancement on every edge,
100,000 adapter generator objects, 100,000 reducer-adapter calls, and per-node
drain/completion bookkeeping. All validation and dictionary lookups still occur.
Small peak allocation deltas do not count cumulative transient allocations.
These are source-level counts, not measured allocator event counts or a profiler
attribution of every microsecond. Separate external profiles are prepared below.

The verified historical medians were:

| Nodes | Order | Main ms | Qualified ms | Increase |
| --- | --- | ---: | ---: | ---: |
| 10,000 | MAX | 15.470 | 19.797 | 27.97% |
| 10,000 | MIN | 12.318 | 15.176 | 23.21% |
| 100,000 | MAX | 88.251 | 108.722 | 23.20% |
| 100,000 | MIN | 89.404 | 108.188 | 21.01% |

Peak traced allocation increased by only 1,517-1,565 bytes; retained allocation
increased by 240 bytes. All scores and witness IDs matched. These are batch
diagnostics, not native search throughput measurements.

## Smallest source revision

Restore main's `_child_observations` and `best_reachable` exactly. Keep the
policy-aware fold for `recursive_estimates`. The specialized witness reducer
always exhausts children; it does not need the protection required for custom
short-circuiting statistical reducers. IDs, self/missing/forward references,
duplicate nodes, multiplicity, None observations, witness tie-breaking and
immutable mapping/observations retain main's existing behavior.

There is a small deliberate repetition of ID/topology admission in this one
module. A shared converter policy would need extra state to avoid invoking
unused transformations during the final topology drain. A new iterator class,
registry or graph framework would add more machinery than the restored loop.
Local mathematical reduction remains authoritative in `reduce_reachable`.

`statistical.py` is byte-identical to the qualified source. Its reducer,
whole-pair `to_parent`, `local_input`, exact precedence, provenance checks,
completion marker and injected `reducer` remain intact. The public exports and
signatures are unchanged. Existing independent witness and minimax oracles,
short-circuit/swallowed-error tests and graph immutability tests are reused.

## Callers

The Anemone source has no production invocation of `best_reachable`; consumers
explicitly opt into this public frozen/live batch API. Its callers in this
repository are tests and the synthetic diagnostic. Live/snapshot adapters
provide inputs, rather than automatically running the batch.

`ReachableEvidencePropagator.__init__` and `._recompute` call `reduce_reachable`
directly. Expansion/dirty-ancestor updates therefore do not pay the shared batch
fold cost, including their initial reconstruction.

The inspected Chipiron T2 and tracked-EMA checkouts use
`bootstrap.value_supervision.build_supervision_evidence ->`
`reachable_evidence.reachable_training_evidence -> reduce_reachable` twice per
node (terminal observation and physical/descendant bound). That consumer owns
its ordered pass and topology/physical certificate checks. It does not call
`best_reachable`. This revision changes no code in those checkouts and makes no
speedup claim for their running workloads.

## Bounded owner-run comparison

Runtime: `/home/pompote/oldata/victor/audits/anemone-recursive-estimates-batch-20261218`.
The external harness is retained there, rather than added to production or the
PR's reusable validation tooling. It reuses the qualified `validate.py` without
editing it: only its runtime seal directory is selected by the launcher. Its
test/tool Python paths remain those of the original frozen environments.
The runtime seal retains the validator's legacy filename
`CANDIDATE-review-06.json` and identifies the new exact commit/tree/file hashes.

Plan: three new top-level result directories, `focused-01`, `compare-01`, and
`full-01`. Active-time caps are 180, 180 and 900 seconds, respectively, plus at
most five seconds for timeout termination. Total retention allowance is 3 GiB;
the launcher checks that much free disk before each stage. The previous FULL
used about 109 MiB, focused 3 MiB and measurements 18 MiB. All outputs, failures,
logs, baseline source extractions and profiles are retained. Nothing is deleted
or automatically retried. The launcher records child exit codes and log hashes,
source/seal identities, elapsed time, load, CPU affinity and process inventory.

Run focused validation first:

```bash
audit=/home/pompote/oldata/victor/audits/anemone-recursive-estimates-batch-20261218
python=/home/pompote/oldata/victor/audits/anemone-recursive-estimates-20261217/test-env/bin/python
"$python" -I -B "$audit/run.py" focused --output "$audit/focused-01"
```

In one quiet window, with competing scientific jobs idle:

```bash
"$python" -I -B "$audit/run.py" compare --focused "$audit/focused-01/RESULT.json" --output "$audit/compare-01"
```

The comparison uses the original deterministic 10k/100k inputs, missing
observations, repeated edges, ties, transpositions and both MAX/MIN orders.
Main, qualified reducer and this candidate run on identical rows. After one
warmup each, six trials balance all six execution permutations of three
implementations. Statistical qualified/candidate runs use the same facts and
six alternating trials. Imports, preparation, hashing and explicit GC remain
outside timers. Timing, allocation and profiling have separate processes.

Every score/witness or statistical pair/source is hashed and checked against
the other implementations and the retained historical results. Reports retain
absolute medians, candidate/main and candidate/qualified ratios, raw samples,
input/source hashes and allocation samples. Profiles cover 100k nodes only and
are never used as uninstrumented timing measurements. No G34, state replay,
training, search, dependency installation or network operation is involved.

Return the focused and comparison receipts for review. The criterion is
material recovery toward main without statistical-path regression; observed
timing variability and absolute costs must accompany any percentage claim.
No new timing result has been produced in the coding session. The source-level
identity with main is evidence of mechanism, not a measured performance result.

After those results are reviewed, the final FULL command for the same sealed
source is:

```bash
"$python" -I -B "$audit/run.py" full --focused "$audit/focused-01/RESULT.json" --comparison "$audit/compare-01/RESULT.json" --output "$audit/full-01"
```

FULL retains the original complete lint/type/negative contracts, offline
build, strict metadata, installed-wheel import/tests and branch coverage gates.
The original 1,995-test FULL/G34 qualification remains valid for `6107740c` only.
This revision is a candidate until owner-run evidence is reviewed. If it brings
little gain or unacceptable maintenance cost, retain that qualified commit and
explicitly accept its measured 21-23% 100k batch slowdown. No push, merge, release
or downstream dependency update is authorized by this handoff.
