"""Compatibility aliases over the shared branch decision-ordering module."""

from anemone.node_evaluation.tree.decision_ordering import (
    BranchOrderingKey,
    ChildValueCandidateGetter,
    DecisionOrderingState,
    SemanticCompare,
    make_branch_ordering_keys_factory,
)
from anemone.node_evaluation.tree.decision_ordering import (
    BranchOrderingKeyGetter as BranchSortValueGetter,
)

BranchSortValue = BranchOrderingKey
MinmaxDecisionOrderingState = DecisionOrderingState
make_branches_sorted_by_value_factory = make_branch_ordering_keys_factory

__all__ = [
    "BranchSortValue",
    "BranchSortValueGetter",
    "ChildValueCandidateGetter",
    "MinmaxDecisionOrderingState",
    "SemanticCompare",
    "make_branches_sorted_by_value_factory",
]
