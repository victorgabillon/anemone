# Morpion evaluator input compatibility v1

This optional **consumer** recipe reproduces Chipiron
`morpion_handcrafted_v1` at source `a76f644477e60d335a216f37c5f64a8372aad28b`.
It is implemented in `rust/examples/support/morpion_features.rs`, not Anemone's
generic library or Valanga. Atomheart supplies complete geometry, rooted D4 and
raw legal inventories. A future stable consumer may promote this module to an
optional adapter crate in the same repository; no extra framework is needed now.

The recipe consumes the supplied frame unchanged. All 41 named features and the
5/10/20/41 subsets use the production canonical **feature order**, binary64
arithmetic and one explicit round to binary32. Canonical feature order does not
mean canonical board orientation. Raw legal counts never count only symmetry
representatives. Direction usage and segments are reconstructed from complete
played lines, not occupied points alone. There is no retained per-node feature cache.
The supported geometry is the existing finite i32 native game profile; conformance
uses ordinary coordinates whose candidate windows do not reach that boundary.

## Orientation findings

Independently replaying `(0,-3,-5,0)` yields raw direction counts `[10,12,2,2]`.
Its canonical counterpart `(1,-5,-3,0)` yields `[12,10,2,2]`. Both are the same
rooted quotient position. The supplied example is confirmed, not a feature bug.

| Features | Rooted D4 behavior |
|---|---|
| Width and height (indices 3/4) | Exchange under axis-swapping transforms |
| Legal direction counts (8–11) and legal near-completion directions (32–35) | Permute by the induced direction map |
| Other 31 features | Invariant on valid complete geometry |
| Core5 | Invariant |
| Core10/20/41 | Orientation-dependent components present |

These are component-level properties. An arbitrary linear/MLP mapping of
equivariant components is **not** invariant. A linear weight on direction 0 alone
already distinguishes the example (10 versus 12). Augmentation does not enforce
exact invariance; averaging eight transformed predictions can enforce it but
changes the scientific evaluator and costs inference work.

Chipiron's `types.MorpionDynamics.step` retains the physical successor geometry.
Its state tag delegates to Atomheart's rooted invariant identity. Anemone's
`TreeManager` reuses the first node with a matching depth/tag, adding incoming
parents without replacing that node's stored state. Thus orientation-sensitive
predictions can depend on which equivalent state is first discovered. This is a
demonstrated representational/order-dependence mechanism, not evidence that a
particular historical run, accepted record or model was wrong.

The ordinary neural evaluator and Growth/reevaluation consumers use
`MorpionFeatureTensorConverter` on that stored state. The converter does not
canonicalize it. Dataset processing decodes the retained state reference and
uses the same converter; flat tensor caches retain canonical *column* order.
Anchor/delta reconstruction retains the encoded played-line frame. A state
selected earlier by canonical membership can still retain its first representative
orientation. Shared code alone does not establish D4 invariance or identical
discovery populations across runs.

The current evaluator-input cache keys complete exact state payloads, including
orientation, usage, lines and terminal flag. Its `canonical` converter denotes the
full 41-column recipe, not D4 canonicalization. This cache does not introduce
the proposed raw/canonical alias. Model bundles validate subset order, dimension,
target transform and execution metadata; that is not an enforced invariance proof.

Entity tokens also retain normalized x/y, direction/usage and coordinate-sorted
entity rows. Centering/scaling is not D4 canonicalization. Attention's handling of
row permutation does not remove orientation-dependent coordinates or channels;
relational inputs and masks are further schema commitments. The Transformer has
the same potential quotient/evaluator compatibility issue.

## Compatibility choices

Preserve the current scientific baseline by retaining the first-discovery
evaluation frame and its transition witnesses. Native canonical graph geometry
may remain compact and exact, but its evaluator must receive the corresponding
stored Python frame, not silently evaluate the canonical geometry. The frame is
consumer state, bound to graph epoch/node identity and recovery. Once a shared
node exists, later parents must not replace its evaluation frame.

Canonicalizing both training and inference, permuting directional columns,
invariant redesigned features, symmetry augmentation and prediction averaging are
distinct alternatives. Permuting known columns is exact for this feature recipe
when the correct witness is retained; it is not sufficient for arbitrary entity
tokens. Canonicalization changes existing model inputs. None of these alternatives
is approved as a replacement scientific profile here. Quotient merging needs
either an invariant evaluator contract or an explicit first-frame policy.

## Shared checks

`specs/fixtures/morpion-features-v1.json` retains 14 geometries and two legal
terminal trajectories: both variants, initial/one-move/intermediate/late/terminal
positions, and equal dots with different lines. Each geometry has eight expected
41-value vectors, exact float32 bits and the four ordered subset definitions.
Native tests compare raw and canonical states, incremental/reference inventories,
commuting paths with distinct parents, codecs and subsequent transitions.
Python uses actual production extraction/conversion and the preserved independent
bounding-rectangle enumeration as a candidate-scan oracle. Binary64 tolerance is
1e-12 absolute; all binary32 input bits must agree exactly.

```sh
cargo +1.99.0 test --manifest-path rust/Cargo.toml --offline --locked --test morpion_features
PYTHONPATH=src:../chipiron/src:../coral/src:../atomheart/src:../valanga/src /path/to/compatible/python -B -m examples.native_neural.features
```

The optional Python command requires an existing compatible Torch/Chipiron/Coral
environment. Native tests need none of them. The generator's explicit `--write`
accepts a directory of independently replayed R11 records; verification never
rewrites fixtures or historical records. No production Python feature, model,
training recipe, cache, dependency or scientific runtime is modified.

## Optional default entity25 and directed relations v1

R19 implements the existing default entity input recipe beside the optional
consumer. Its input is the first-discovery **physical** state, including all raw
legal actions. Search representative/orbit reduction must not change this inventory.
Only `global_geometry_features=none`, `edge_token_mode=drawn_only` and
`latent_window_move_features=none` are admitted by the native buffer path.

| Columns | Meaning |
|---|---|
| 0–3 | GLOBAL, DOT, EDGE, MOVE one-hot kind |
| 4–5 | Position normalized about the occupied bounding-box centre; divisor is the maximum extent, at least1 |
| 6–9 | Direction one-hot for EDGE/MOVE |
| 10–12 | Occupied dot, candidate dot, drawn edge indicators |
| 13–16 | DOT directional usage: endpoint bit1, interior bit2 |
| 17–19 | MOVE legal flag, missing slot0–4, missing slot divided by4 |
| 20–23 | GLOBAL occupied-dot, played-line, raw-legal-action and unique-unit-segment counts |
| 24 | Validity1 for every actual row; padding is owned by the model adapter |

All unspecified fields are zero. Arithmetic is binary64 with one final binary32
cast. Empty geometry uses centre `(0,0)` and divisor1. Rows are GLOBAL, sorted
occupied DOTs, sorted new candidate DOTs, sorted canonical undirected drawn EDGE
segments, then sorted raw MOVEs. Token limits retain this exact prefix.

Relations are unique sorted `(source, destination, kind)` signed-int64 triples.
Kinds1–5 connect MOVE to its five DOT slots;6–10 reverse them. Kinds11/12 connect
drawn EDGE endpoints to DOTs and back. Kinds13/14 connect MOVE to an existing drawn
EDGE and back where applicable. Kind15 connects distinct MOVEs sharing their new
DOT, in both directions. Truncation omits relations with a removed endpoint; it
does not renumber retained rows or invent padding relations.

Each request has ordered node labels, contiguous f32 entity data and contiguous
i64 triples, plus `entity_offsets` and `relation_offsets` of length positions+1.
Offsets count rows/triples, start at0, are monotone and end at buffer length.
Entities have width25, relations width3. Owned Python bytearrays outlive native
graph mutation and destruction; Torch views them without constructing per-value
Python objects. Endianness is the host's for this in-process bridge, not a portable
checkpoint encoding. Model batching, masks and numerical profile remain unchanged.

`rust/examples/entity_features.rs` provides a JSON-lines comparison probe;
`tests/test_native_entity_buffers.py` compares real converters/models, scalar and
batch profiles, truncation, recovery and buffer lifetime. These are optional
consumer capabilities; native core search still has no Python or neural dependency.
