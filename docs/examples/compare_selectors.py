"""Compare two search steps on the first-search graph; save beside first_search.py.

This is a fixed trace with seed 0, not a performance or quality benchmark.
"""

from dataclasses import replace
from random import Random

from first_search import build_search, configuration

from anemone.indices.node_indices.index_types import IndexComputationType
from anemone.node_selector.branch_explorer import SamplingPriorities
from anemone.node_selector.linoo.types import LinooArgs
from anemone.node_selector.node_selector_types import NodeSelectorType
from anemone.node_selector.recurzipf.recur_zipf_base import RecurZipfBaseArgs
from anemone.node_selector.sequool.factory import SequoolArgs
from anemone.node_selector.uniform.uniform import UniformArgs

# begin-selectors
SELECTORS = {
    "Uniform": UniformArgs(type=NodeSelectorType.UNIFORM),
    "RecurZipfBase": RecurZipfBaseArgs(
        type=NodeSelectorType.RECUR_ZIPF_BASE,
        branch_explorer_priority=SamplingPriorities.NO_PRIORITY,
    ),
    "Sequool": SequoolArgs(
        type=NodeSelectorType.SEQUOOL,
        recursive_selection_on_all_nodes=False,
        random_depth_pick=False,
        consider_all_lesser_tree_depth=False,
    ),
    "Linoo": LinooArgs(type=NodeSelectorType.LINOO),
}
# end-selectors


def run(name: str) -> tuple[tuple[str, ...], int, float]:
    """Report opened parents, materialized edges and root value after two steps."""
    base = configuration(6)
    args = replace(
        base,
        node_selector=replace(base.node_selector, base=SELECTORS[name]),
        index_computation=(
            IndexComputationType.MIN_GLOBAL_CHANGE if name == "Sequool" else None
        ),
    )
    rng = Random(0)
    runtime = build_search(args, rng)
    runtime.step()  # All selectors first open root actions A and B.
    runtime.step()  # Compare the next frontier on the same initial graph.
    parents = tuple(
        sorted(
            {
                expansion.parent_node.state.node_id
                for expansion in runtime.latest_tree_expansions
            }
        )
    )
    return (
        parents,
        runtime.tree.branch_count,
        runtime.tree.root_node.tree_evaluation.get_value().score,
    )


if __name__ == "__main__":
    for selector in SELECTORS:
        parents, edges, value = run(selector)
        print(
            f"{selector}: parents={','.join(parents)}, edges={edges}, root={value:.1f}"
        )
