"""Public Linoo arguments remain usable by dataclass command-line parsers."""

from dataclasses import dataclass, field
from typing import get_args

import pytest
from dacite import MissingValueError
from parsley import create_parsley

from anemone.node_selector.linoo import LinooArgs, LinooDepthSelectionPolicy
from anemone.node_selector.node_selector_types import NodeSelectorType


@dataclass
class _SearchConfig:
    """Represent the nested defaulted selector config used by application parsers."""

    selector: LinooArgs = field(
        default_factory=lambda: LinooArgs(type=NodeSelectorType.LINOO)
    )


@pytest.mark.parametrize(
    "policy", ["inverse_depth", "opened_count_depth_index", "alternating_by_step"]
)
def test_linoo_policies_parse_from_command_line(policy: str) -> None:
    """Sparse discriminator input composes with the CLI policy."""
    parser = create_parsley(_SearchConfig)
    result = parser.parse_arguments(
        extra_args={"selector": {"type": NodeSelectorType.LINOO}},
        argv=["--selector.depth_selection_policy", policy],
        strict=True,
    )
    assert result.selector.depth_selection_policy == policy
    assert result.selector.type is NodeSelectorType.LINOO


def test_linoo_default_remains_unchanged_with_optional_alternating_policy() -> None:
    """The optional policy extends the vocabulary without changing defaults."""
    args = LinooArgs(type=NodeSelectorType.LINOO)
    assert args.depth_selection_policy == "inverse_depth"
    assert get_args(LinooDepthSelectionPolicy.__value__) == (
        "inverse_depth",
        "opened_count_depth_index",
        "alternating_by_step",
    )
    parser = create_parsley(_SearchConfig, should_parse_command_line_arguments=False)
    assert parser.parse_arguments().selector == args


def test_partial_selector_requires_its_discriminator() -> None:
    """A nested CLI override cannot inherit type from the parent factory."""
    parser = create_parsley(_SearchConfig)
    with pytest.raises(MissingValueError, match=r"selector\.type"):
        parser.parse_arguments(
            argv=["--selector.depth_selection_policy", "alternating_by_step"],
            strict=True,
        )
