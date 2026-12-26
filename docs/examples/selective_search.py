"""Open both first moves, then continue one through the real search engine.

Save beside first_search.py; run with Python 3.14 and Anemone 0.9.0.
"""

from dataclasses import replace
from random import Random
from typing import TYPE_CHECKING

from first_search import build_search, configuration

from anemone.rollouts import RolloutAllocationConfig
from anemone.tree_manager import (
    OpeningExpansionConfig,
    OpeningExpansionKind,
    RolloutActionSelectorKind,
    RolloutExpansionConfig,
)

if TYPE_CHECKING:
    from anemone import SearchRuntime
    from anemone.debug.toy_scenarios.adapters import ToyState
    from anemone.nodes.algorithm_node.algorithm_node import AlgorithmNode


def run(*, count: int = 1) -> SearchRuntime[AlgorithmNode[ToyState]]:
    """Return the runtime after one selective expansion, not full exploration."""
    # begin-selective
    args = replace(
        configuration(6),
        opening_expansion=OpeningExpansionConfig(
            kind=OpeningExpansionKind.ROLLOUT,
            rollout=RolloutExpansionConfig(
                max_extra_steps=1,
                action_selector_kind=(
                    RolloutActionSelectorKind.RANDOM_LEGAL_PREFER_OPENABLE
                ),
                random_seed=17,
                stop_on_existing_node=False,
                allocation=RolloutAllocationConfig(count=count, random_seed=23),
            ),
        ),
    )
    runtime = build_search(args, Random(0))
    runtime.step()
    # end-selective
    return runtime


def main() -> None:
    """Print opening and continuation counts without conflating them."""
    runtime = run()
    report = runtime.tree_manager.latest_rollout_report
    print(f"initial edges={report.initial_edge_count}")
    print(f"allocated paths={report.path_count}, extra edges={report.extra_edge_count}")
    print(f"nodes={runtime.tree.nodes_count}, edges={runtime.tree.branch_count}")
    stops = ", ".join(path.stop_reason for path in report.path_reports) or "none"
    print(f"path stops={stops}")


if __name__ == "__main__":
    main()
