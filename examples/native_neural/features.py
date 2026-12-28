"""Verify native handcrafted inputs against actual Chipiron and a slow scan.

Run with the compatible source checkouts on PYTHONPATH. --write explicitly
regenerates the shared fixture; normal invocation only verifies it.
"""

import argparse
import json
import struct
from dataclasses import replace
from pathlib import Path

from atomheart.games.morpion.checkpoints import MorpionStateCheckpointCodec
from atomheart.games.morpion.dynamics import MorpionDynamics
from atomheart.games.morpion.state import Variant, initial_state
from chipiron.environments.morpion.players.evaluators.neural_networks.feature_extractor import (
    extract_morpion_features,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.feature_schema import (
    MORPION_CANONICAL_FEATURE_NAMES,
    morpion_feature_subset_from_name,
    subset_indices,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.state_to_tensor import (
    MorpionFeatureTensorConverter,
)
from chipiron.environments.morpion.types import MorpionDynamics as ChipDynamics
from chipiron.environments.morpion.types import MorpionState as ChipState

from examples.native_neural.geometry import state_from_geometry, transformed
from tests.controlled_search.morpion import canonical

FIXTURE = (
    Path(__file__).resolve().parents[2] / "specs/fixtures/morpion-features-v1.json"
)
SUBSETS = (
    "handcrafted_5_core",
    "handcrafted_10_core",
    "handcrafted_20_core",
    "handcrafted_41",
)


class ReferencePoints(frozenset):
    """Select the preserved rectangle-scan oracle in Chipiron feature extraction."""


def values(state: object) -> list[float]:
    """Read the actual production feature order, without canonicalizing geometry."""
    return list(
        extract_morpion_features(ChipState.from_atomheart_state(state)).values()
    )


def check_case(case: dict) -> dict:
    """Check eight frames, all subsets, raw legality and the independent scan."""
    base = state_from_geometry(case["variant"], case["points"], case["lines"])
    vectors, bits = [], []
    dyn = MorpionDynamics()
    for symmetry in range(8):
        state = transformed(base, symmetry)
        assert dyn.all_legal_actions(state) == tuple(
            sorted(dyn._enumerate_raw_actions(state))
        )
        v = values(state)
        if symmetry == 0:
            reference = ChipState.from_atomheart_state(state)
            reference = replace(reference, points=ReferencePoints(reference.points))
            assert list(extract_morpion_features(reference).values()) == v
        vectors.append(v)
        bits.append([struct.unpack("<I", struct.pack("<f", x))[0] for x in v])
        for name in SUBSETS:
            subset = morpion_feature_subset_from_name(name)
            converter = MorpionFeatureTensorConverter(ChipDynamics(), subset)
            actual = converter.state_to_tensor(ChipState.from_atomheart_state(state))
            expected = [
                struct.unpack("<f", struct.pack("<f", v[i]))[0]
                for i in subset_indices(subset)
            ]
            assert actual.tolist() == expected
    case = dict(case)
    case.update(
        features=vectors, float32_bits=bits, canonical_symmetry=canonical(base)[1][0]
    )
    return case


def generate(records: Path) -> dict:
    """Retain short source trajectories and selected late/terminal geometry."""
    cases, trajectories = [], {}
    dyn = MorpionDynamics()
    codec = MorpionStateCheckpointCodec()
    for variant in ("5T", "5D"):
        actions = json.loads((records / f"record-{variant}.json").read_text())[
            "physical_actions"
        ]
        trajectories[variant] = actions
        state = initial_state(Variant(variant))
        for step in range(len(actions) + 1):
            if step in (0, 1, 12, len(actions) - 1, len(actions)):
                restored = codec.load_anchor_ref(codec.dump_anchor_ref(state))
                assert values(state) == values(restored)
                cases.append(
                    dict(
                        name=f"{variant}-{step}",
                        variant=variant,
                        points=sorted(state.points),
                        lines=sorted(state.played_moves),
                    )
                )
            if step < len(actions):
                action = tuple(actions[step])
                restored = (
                    codec.load_anchor_ref(codec.dump_anchor_ref(state))
                    if step == 12
                    else state
                )
                assert values(dyn.next_state(restored, action)) == values(
                    dyn.next_state(state, action)
                )
                state = dyn.next_state(state, action)
        assert dyn.is_terminal_state(state)
        first = dyn.next_state(initial_state(Variant(variant)), (0, -3, -5, 0))
        cases.append(
            dict(
                name=f"{variant}-first-representative",
                variant=variant,
                points=sorted(first.points),
                lines=sorted(first.played_moves),
            )
        )
        cases.append(
            dict(
                name=f"{variant}-same-points-without-line",
                variant=variant,
                points=sorted(first.points),
                lines=[],
            )
        )
    return {
        "schema": "morpion_handcrafted_v1",
        "source": "chipiron/a76f644477e60d335a216f37c5f64a8372aad28b",
        "names": MORPION_CANONICAL_FEATURE_NAMES,
        "subsets": {
            name: subset_indices(morpion_feature_subset_from_name(name))
            for name in SUBSETS
        },
        "trajectories": trajectories,
        "cases": [check_case(c) for c in cases],
    }


def main() -> None:
    """Generate explicitly, or compare the checked-in shared observations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", type=Path, help="directory of R11 legal JSON records"
    )
    args = parser.parse_args()
    if args.write:
        data = generate(args.write)
        FIXTURE.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    else:
        data = json.loads(FIXTURE.read_text())
        for case in data["cases"]:
            assert check_case(case) == case, case["name"]
    first = next(c for c in data["cases"] if c["name"] == "5T-first-representative")
    print(
        "Raw/canonical direction counts:",
        first["features"][0][8:12],
        first["features"][first["canonical_symmetry"]][8:12],
    )
    print(
        f"Verified {len(data['cases'])} positions x 8 rooted frames x 4 feature subsets."
    )


if __name__ == "__main__":
    main()
