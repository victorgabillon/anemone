"""Explicit geometry interchange, preserving the supplied evaluation frame."""

from itertools import pairwise

from atomheart.games.morpion.canonical import (
    _transform_move_rooted,
    apply_rooted_symmetry,
)
from atomheart.games.morpion.state import MorpionState, Variant, norm_seg


def state_from_geometry(variant: str, points: list, lines: list) -> MorpionState:
    """Rebuild redundant usage fields from complete lines, never from dots alone."""
    usage = {}
    segments = set()
    moves = frozenset(tuple(line) for line in lines)
    directions = ((1, 0), (0, 1), (1, 1), (1, -1))
    for x, y, xx, yy in moves:
        delta = ((xx - x) // 4, (yy - y) // 4)
        d = directions.index(delta)
        ps = [(x + i * delta[0], y + i * delta[1]) for i in range(5)]
        for i, p in enumerate(ps):
            usage[p, d] = usage.get((p, d), 0) | (1 if i in (0, 4) else 2)
        segments.update(norm_seg(a, b) for a, b in pairwise(ps))
    return MorpionState(
        points=frozenset(tuple(p) for p in points),
        used_unit_segments=frozenset(segments),
        dir_usage=usage,
        played_moves=moves,
        moves=len(moves),
        variant=Variant(variant),
    )


def transformed(state: MorpionState, symmetry: int) -> MorpionState:
    """Use Atomheart's existing rooted transformations, preserving complete geometry."""
    return state_from_geometry(
        state.variant.value,
        [apply_rooted_symmetry(p, symmetry) for p in state.points],
        [_transform_move_rooted(m, symmetry) for m in state.played_moves],
    )
