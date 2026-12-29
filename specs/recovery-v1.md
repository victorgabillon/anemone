# Settled native recovery (wire versions 1–3)

Anemone owns this native format and validation. It is independent of historical
Python checkpoints and Chipiron publication/durability. The caller owns storage,
atomic file replacement, retention and crash-loss policy; this crate returns bytes
and accepts bytes. No files are opened by the core.

## Boundary and identities

`Search::snapshot(profile_id)` accepts only a settled search. It rejects unresolved
evaluation batches. `Search::snapshot_into(profile_id, bytes, max_total_bytes)`
appends the same snapshot after a caller-owned envelope prefix, avoiding an
intermediate complete graph-byte vector. The maximum includes that prefix. An
ordinary error restores the prefix exactly and never changes graph or RNG state.
The existing `snapshot` convenience API returns a new vector without a caller byte
limit. `Search::restore(game, bytes, RecoveryProfile, limits)` builds a
new graph owner and returns it only after validation. Old public handles and
prediction tickets do not address the restored graph. A fresh process likewise
constructs handles through the restored owner; handles are not wire identities.

Valanga's optional `StateCodec` supplies canonical state, exact-key and action bytes,
separately from `Game`. Atomheart implements it for integer reduction, Nim and Morpion.
The codec ID binds rules, state identity and ordered legal actions. Nim's key
includes side to move. A scorer/objective **profile ID** binds the caller-supplied
terminal scoring and player/outcome callbacks. Change this ID whenever their
meaning changes. Capture asserts that this ID describes the live callbacks;
restore cannot infer semantic identity from function addresses or inspect arbitrary
callback code. The objective kind is independently stored and checked. Reusing an
ID for different semantics violates the API contract.

## Content and validation

The format preserves node/edge creation order, depths, parallel action edges,
ordered incoming/outgoing links, complete/unopened action slots, direct/tree/effective
values, proven outcomes, best edges and PV tokens, prediction revisions/generations,
Uniform cursor, next batch ID, evaluator generation and configured arena capacities.
Lookup tables and layer indexes are rebuilt from exact keys, not serialized hashes.

Restore checks version, profile and codec IDs, lengths/counts, finite canonical
scores, legal-action encodings/order, terminal values/outcomes, prediction provenance,
unique depth-qualified keys, root/depth rules, edges and reachable nodes. It replays
every edge through game dynamics and checks the successor's exact key. It recomputes
backup, outcome evidence and best-path relations in descending depth, rejecting
inconsistent cached results. Input trailing bytes are rejected. Caller-provided
limits cap the number of nodes/edges admitted during restoration; stored search
capacities govern subsequent growth. Decoders and game implementations remain
responsible for bounded allocations within their state/action payloads.

PV revisions are equality-change tokens with defined wrapping, not monotone
scientific counters. Every changed child schedules every parent in each settled
propagation pass, so a wrap still differs from that parent's preceding observation.
Prediction/evaluator/handle generations retain their checked exhaustion rules.

This validates a self-consistent snapshot, not authenticity. A deliberately edited
but internally consistent graph/value history can be accepted; the format does not
claim to detect every modification. Scientific provenance authentication, concurrent
writers, pending-batch cancellation, lazy loading, incremental persistence, pruning
and cross-language snapshot interoperability are unsupported.

## Wire layout

All integers are unsigned little-endian. `blob` is a u64 byte count followed by that
many bytes. Scores use finite IEEE-754 binary64 bits; negative zero is noncanonical.

1. Eight magic bytes `ANEMONE\0`, u32 version (1, 2 or 3), codec-ID blob, profile-ID blob,
   u8 objective kind (0 max, 1 minimax).
2. u32 node/edge capacities; u64 Uniform depth, evaluator generation, next batch ID;
   then (versions 2 and 3) stochastic state described below, then u64 node count and
   edge count.
3. Per node in creation order: state blob, exact-key encoding, u32 depth, u64
   action count and action encodings; direct/tree/effective values; proven outcome; u64 best
   edge (`u64::MAX` means absent), selected-child PV token, own PV token, prediction
   revision; optional evaluator generation.
4. Per edge in creation order: u32 parent, u32 child, u64 action ordinal.

A value has a u8 tag (0 absent; 1 estimate; 2 terminal; 3 forced), followed by score
bits when present. Outcome tags: 0 absent, 1 Max wins, 2 Min wins, 3 draw. Optional
generation tags: 0 absent, 1 followed by u64 generation. No graph-handle epoch is
serialized. Changing this layout requires a new version and explicit compatibility
work, not silent interpretation. The current reader retains versions 1 and 2
for existing native snapshots. Older readers cannot read version 3. No version
reads Python historical checkpoints.

Versions 1 and 2 store each exact key and action as an independent blob. Version 3
stores an exact-key u8 tag: 0 aliases the complete state blob; 1 precedes a separate
exact-key blob. The writer uses the alias only when both byte sequences are exactly
equal. Restore still regenerates the canonical state and its exact key, and rejects
a separate blob equal to the state (noncanonical encoding). This optimization makes
no assumption about the game: codecs whose state and identity differ retain both.

Version 3 actions use one inline dictionary shared across the snapshot. Tag 1 and a
blob define the next zero-based u32 ID; tag 0 and a u32 refer to an already defined
ID. New definitions occur in node/action traversal order; hash-table iteration does
not determine wire order. Duplicate definitions, forward/out-of-range references,
unknown tags and malformed blobs are rejected. Legal actions are still regenerated
and compared in their original order, including empty encodings and parallel edges.
The dictionary reduces repeated bytes; it does not change action equivalence.

The writer owns one encoding per distinct action, with no second per-node inventory.
Its conservative owned-byte/hash-capacity accounting has a separate allowance equal
to the caller's total output limit; exceeding either allowance refuses capture.
Consequently a fitting output can still be refused if its action dictionary exceeds
that allowance. This is a working-memory bound, not an allocator/process-RSS promise;
game encoders still own temporary payload allocations. The reader borrows definition
payloads directly from the input, retaining only an ID vector and duplicate-check
set. Their size is proportional to definitions actually parsed (each consumes at
least nine input bytes), never an unchecked advertised dictionary count. Caller
node/edge limits and all previous validation remain in force. Mostly unique actions
can add one wire tag per action relative to version 2; no compression ratio is
promised for arbitrary games.

Tests compare canonical bytes and recommendations after multiple subsequent
expansions, preserving evaluator changes and both Nim starting players. They cover
parallel edges, shared parents, depth-qualified identities, final exact snapshots,
refused pending capture, foreign handles/tickets, malformed/truncated data and the
PV-token wrap boundary. A matching snapshot is a native continuation contract, not
an accepted scientific result.


## Versions 2 and 3 stochastic section

After `next_batch`, a u8 presence tag is 0 for an unconfigured search. Tag 1 stores
u8 depth policy (0 inverse, 1 opened-count, 2 alternating), u64 accepted Linoo step,
three random streams in selection/allocation/continuation order, and the optional
last selection report. Its absence requires step zero; otherwise it stores node
ID, depth, step, resolved policy, one-based rank, candidate count and candidate
value/source. Node references receive the restored graph's fresh public epoch.

Each random stream stores a u64 logical draw count and u8 profile: 0 is pinned
ChaCha8 with 32 seed bytes, u64 stream identifier and 128-bit little-endian word
position (only 68 bits valid); 1 is a u64-length checked decision tape. Tape entries
are u8 0 + binary64 unit draw, or u8 1 + u64 bound/value. Units must be finite in
[0,1); integer draws require 0 <= value < bound; the logical cursor cannot exceed
tape length. Unknown tags, malformed lengths/positions and inconsistent selector
reports are rejected. Numerical sampling details are in [stochastic v1](stochastic-v1.md).

The frontier's ordered populations and counts are rebuilt once from the validated
settled graph. They are derived state; diagnostic update counters are not durable.
Rollout options, resource callback, budgets and transient path reports are per-call
inputs, not pending work journals. A stopped accepted prefix must first settle its
evaluation batch. The next restored call starts a new selection. The application
owns preservation of any independent terminal records or accepted-progress policy.
