"""Bounded owner pages retain finite-pass fairness and explicit cold/gap refusal."""

import copy
from dataclasses import replace
from typing import Any

import pytest
from valanga.evaluations import Certainty, Value

from anemone.nodes.algorithm_node.algorithm_node import AlgorithmNode
from anemone.trees.descendants import PopulationCursor
from tests import test_node_reevaluation as reevaluation
from tests.test_node_value_updates import _runtime_with_one_expansion
from tests.test_reachable_evidence import _node
from tests.test_strict_public_node_lookup import population


def admit(count: int, capacity: int) -> Any:
    """Admit."""
    owner = population(count)
    owner.enable_strict_public_ids()
    owner.enable_population_cursor(capacity=capacity)
    return owner


@pytest.mark.parametrize("count", [131, 400])
def test_finite_pages_have_no_hidden_full_scan_and_old_path_fails_guard(
    monkeypatch: pytest.MonkeyPatch, count: int
) -> None:
    """Test finite pages have no hidden full scan and old path fails guard."""
    owner = admit(count, count + 10)
    epoch, high = owner.population_high_water()
    visits = 0
    original = owner._iter_public_nodes

    def scanned() -> Any:
        """Count actual complete inventory visits."""
        nonlocal visits
        for node in original():
            visits += 1
            yield node

    monkeypatch.setattr(owner, "_iter_public_nodes", scanned)
    cursor = PopulationCursor(owner)
    page = cursor.page(limit=100, max_bytes=4096, high_water=high)
    assert tuple(key for _, key in page.entries) == tuple(str(n) for n in range(100))
    assert visits == 0
    # Same reply plus realistic former inventory acquisition; same guard rejects.
    tuple(scanned())
    assert (
        owner.population_page(
            epoch=epoch, start=0, high_water=high, limit=100, max_bytes=4096
        )
        == page
    )
    with pytest.raises(AssertionError):
        assert visits == 0


def test_growth_hot_queries_deletions_and_lost_hints_cannot_restart_a_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test growth hot queries deletions and lost hints cannot restart a pass."""
    monkeypatch.setattr(AlgorithmNode, "tag", property(lambda node: str(node.id)))
    owner = admit(12, 40)
    cursor = PopulationCursor(owner)
    epoch, high = owner.population_high_water()
    deleted = owner.public_node_lookup()["3"]
    owner.unregister_descendant(deleted)
    positions = []
    for i in range(4):
        page = cursor.page(limit=3, max_bytes=512, high_water=high)
        assert cursor.page(limit=3, max_bytes=512, high_water=high) is page
        # No hint queue: continuous births and repeated hot-ID lookups are independent.
        owner.register_descendant(_node(100 + i, 0, Value(1.0, Certainty.ESTIMATE)))
        for _ in range(5):
            assert owner.public_node_lookup()["0"].id == 0
        positions.extend(page.entries)
        cursor.acknowledge(page)
    assert [position for position, _ in positions] == list(range(12))
    assert positions[3] == (3, None)
    assert owner.population_high_water() == (epoch, 16)
    births = cursor.page(limit=100, max_bytes=4096)
    assert [key for _, key in births.entries] == [str(100 + i) for i in range(4)]


def test_ack_interruption_replacement_overflow_and_bytes_are_explicit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test ack interruption replacement overflow and bytes are explicit."""
    monkeypatch.setattr(AlgorithmNode, "tag", property(lambda node: str(node.id)))
    owner = admit(3, 4)
    cursor = PopulationCursor(owner)
    with pytest.raises(ValueError, match="one slot"):
        cursor.page(limit=2, max_bytes=1)
    page = cursor.page(limit=2, max_bytes=64)
    with pytest.raises(ValueError, match="acknowledgement"):
        cursor.acknowledge(replace(page, stop=3))
    assert cursor.page(limit=2, max_bytes=64) is page
    cursor.acknowledge(page)
    with pytest.raises(ValueError, match="acknowledgement"):
        cursor.acknowledge(page)
    old = owner.public_node_lookup()["0"]
    owner.unregister_descendant(old)
    replacement = copy.copy(old)
    owner.register_descendant(replacement)
    epoch, high = owner.population_high_water()
    all_rows = owner.population_page(
        epoch=epoch, start=0, high_water=high, limit=4, max_bytes=128
    )
    assert all_rows.entries[0] == (0, None) and all_rows.entries[-1] == (3, "0")
    owner.register_descendant(_node(9, 0, Value(1.0, Certainty.ESTIMATE)))
    assert owner.public_node_lookup()["9"].id == 9  # Growth survives reader overflow.
    with pytest.raises(RuntimeError, match="retention gap"):
        cursor.page(limit=2, max_bytes=128)
    owner.enable_population_cursor(capacity=10)
    with pytest.raises(RuntimeError, match="replaced epoch"):
        cursor.page(limit=2, max_bytes=128)
    assert PopulationCursor(owner).page(limit=10, max_bytes=1024).start == 0


def test_real_transposition_is_not_a_second_birth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test real transposition is not a second birth."""
    monkeypatch.setitem(reevaluation._CHILDREN_BY_ID, 2, [3])
    runtime = _runtime_with_one_expansion()
    owner = runtime.tree.descendants
    owner.enable_strict_public_ids()
    owner.enable_population_cursor(capacity=16)
    runtime.step()
    runtime.step()
    epoch, high = owner.population_high_water()
    page = owner.population_page(
        epoch=epoch, start=0, high_water=high, limit=16, max_bytes=1024
    )
    assert len(page.entries) == 4
    assert (
        len(runtime.tree.descendants.node_at(tree_depth=2, state_tag=3).parent_nodes)
        == 2
    )
    owner.invalidate_public_node_lookup()
    with pytest.raises(RuntimeError, match="interrupted"):
        owner.population_high_water()
