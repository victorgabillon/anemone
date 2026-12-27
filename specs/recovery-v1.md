# Settled native recovery v1

Anemone owns this native format and validation. It is independent of historical
Python checkpoints and Chipiron publication/durability. The caller owns storage,
atomic file replacement, retention and crash-loss policy; this crate returns bytes
and accepts bytes. No files are opened by the core.

## Boundary and identities

`Search::snapshot(profile_id)` accepts only a settled search. It rejects unresolved
evaluation batches. `Search::restore(game, bytes, RecoveryProfile, limits)` builds a
new graph owner and returns it only after validation. Old public handles and
prediction tickets do not address the restored graph. A fresh process likewise
constructs handles through the restored owner; handles are not wire identities.

Valanga's optional `StateCodec` supplies canonical state, exact-key and action bytes,
separately from `Game`. Atomheart implements it for integer reduction and Nim.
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

1. Eight magic bytes `ANEMONE\0`, u32 version (1), codec-ID blob, profile-ID blob,
   u8 objective kind (0 max, 1 minimax).
2. u32 node/edge capacities; u64 Uniform depth, evaluator generation, next batch ID,
   node count and edge count.
3. Per node in creation order: state blob, exact-key blob, u32 depth, u64 action
   count and action blobs; direct/tree/effective values; proven outcome; u64 best
   edge (`u64::MAX` means absent), selected-child PV token, own PV token, prediction
   revision; optional evaluator generation.
4. Per edge in creation order: u32 parent, u32 child, u64 action ordinal.

A value has a u8 tag (0 absent; 1 estimate; 2 terminal; 3 forced), followed by score
bits when present. Outcome tags: 0 absent, 1 Max wins, 2 Min wins, 3 draw. Optional
generation tags: 0 absent, 1 followed by u64 generation. No graph-handle epoch is
serialized. Changing this layout requires a new version and explicit compatibility
work, not silent interpretation. No historical format reader is supplied in R2.

Tests compare canonical bytes and recommendations after multiple subsequent
expansions, preserving evaluator changes and both Nim starting players. They cover
parallel edges, shared parents, depth-qualified identities, final exact snapshots,
refused pending capture, foreign handles/tickets, malformed/truncated data and the
PV-token wrap boundary. A matching snapshot is a native continuation contract, not
an accepted scientific result.
