"""Incremental identity registration retains the complete public-mutation audit."""

import copy
from typing import Any

import pytest

from anemone.value_updates import NodeValueUpdate
from tests import test_node_reevaluation as reevaluation
from tests.test_node_value_updates import _runtime_with_one_expansion


def test_owned_birth_removal_and_replacement_keep_one_lazy_index() -> None:
    """Registration maintains the index; cold construction is consumer-driven."""
    runtime = _runtime_with_one_expansion()
    descendants = runtime.tree.descendants
    assert descendants._public_id_nodes is None
    first = runtime._nodes_by_public_id()
    index = descendants._public_id_nodes
    with pytest.raises(TypeError):
        first["bad"] = runtime.tree.root_node
    runtime.step()
    assert runtime._nodes_by_public_id() == {
        str(node.id): node for node in runtime._all_nodes_in_tree_order()
    }
    assert descendants._public_id_nodes is index
    node = list(runtime._all_nodes_in_tree_order())[-1]
    descendants.unregister_descendant(node)
    assert str(node.id) not in runtime._nodes_by_public_id()
    replacement = copy.copy(node)
    descendants.register_descendant(replacement)
    assert runtime._nodes_by_public_id()[str(node.id)] is replacement
    assert descendants._public_id_nodes is index


@pytest.mark.parametrize(
    "damage", ["duplicate", "id", "remove", "replace", "alias", "balanced-alias"]
)
def test_unrequested_public_mutation_cannot_hide_behind_warm_lookup(
    damage: str,
) -> None:
    """Audit every resident node, even when the update requests only a missing ID."""
    runtime = _runtime_with_one_expansion()
    runtime._nodes_by_public_id()
    descendants = runtime.tree.descendants
    node = runtime._all_nodes_in_tree_order()[-1]
    layer = descendants[node.tree_depth]
    if damage == "duplicate":
        node.tree_node.id_ = runtime.tree.root_node.id
    elif damage == "id":
        node.tree_node.id_ = 1000
    elif damage == "remove":
        del layer[node.tag]
    elif damage == "replace":
        layer[node.tag] = copy.copy(node)
    elif damage == "alias":
        layer["unsupported-alias"] = node
    else:
        other = next(n for n in layer.values() if n is not node)
        layer[other.tag] = node
    if damage in ("duplicate", "alias", "balanced-alias"):
        with pytest.raises(RuntimeError, match="duplicate public node id"):
            runtime.apply_node_value_updates([NodeValueUpdate("missing", 0.1)])
        assert descendants._public_id_nodes is None
    else:
        result = runtime.apply_node_value_updates([NodeValueUpdate("missing", 0.1)])
        assert result.missing_node_ids == ("missing",)
        assert runtime._nodes_by_public_id() == {
            str(n.id): n for n in runtime._all_nodes_in_tree_order()
        }


def test_interrupted_audit_discards_incomplete_authority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A partly consumed traversal never leaves a cache accepted as current."""
    runtime = _runtime_with_one_expansion()
    descendants = runtime.tree.descendants
    runtime._nodes_by_public_id()
    original = descendants._iter_public_nodes

    def interrupted() -> Any:
        yield next(original())
        message = "audit interrupted"
        raise OSError(message)

    monkeypatch.setattr(descendants, "_iter_public_nodes", interrupted)
    with pytest.raises(OSError, match="audit interrupted"):
        runtime._nodes_by_public_id()
    assert descendants._public_id_nodes is None
    monkeypatch.setattr(descendants, "_iter_public_nodes", original)
    assert len(runtime._nodes_by_public_id()) == runtime.tree.descendants.get_count()


def test_interrupted_registration_recovers_from_actual_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An interrupted post-registration hook cannot hide a real structural write."""
    runtime = _runtime_with_one_expansion()
    descendants = runtime.tree.descendants
    runtime._nodes_by_public_id()
    node = runtime._all_nodes_in_tree_order()[-1]
    descendants.unregister_descendant(node)
    original = descendants._register_public_id

    def interrupted(_node: Any) -> None:
        message = "registration interrupted"
        raise OSError(message)

    monkeypatch.setattr(descendants, "_register_public_id", interrupted)
    with pytest.raises(OSError, match="registration interrupted"):
        descendants.register_descendant(node)
    monkeypatch.setattr(descendants, "_register_public_id", original)
    assert runtime._nodes_by_public_id()[str(node.id)] is node


def test_real_transposition_keeps_one_id_and_both_parent_updates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two actual expansion paths share one registered child and backup algorithm."""
    monkeypatch.setitem(reevaluation._CHILDREN_BY_ID, 2, [3])
    runtime = _runtime_with_one_expansion()
    runtime._nodes_by_public_id()
    index = runtime.tree.descendants._public_id_nodes
    runtime.step()
    runtime.step()
    child = runtime.tree.descendants.node_at(tree_depth=2, state_tag=3)
    assert len(child.parent_nodes) == 2
    lookup = runtime._nodes_by_public_id()
    assert runtime.tree.descendants._public_id_nodes is index
    assert len(lookup) == 4 and lookup[str(child.id)] is child
    result = runtime.apply_node_value_updates(
        [
            NodeValueUpdate(str(child.id), direct_value=2.0),
        ]
    )
    assert result.applied_count == 1 and result.recomputed_count == 3


def test_missing_depth_refuses_before_duplicate_id_even_with_warm_lookup() -> None:
    """Keep the former list traversal's structural refusal precedence."""
    runtime = _runtime_with_one_expansion()
    runtime.step()
    runtime._nodes_by_public_id()
    descendants = runtime.tree.descendants
    descendants[2][3].tree_node.id_ = runtime.tree.root_node.id
    del descendants.descendants_at_tree_depth[1]
    with pytest.raises(KeyError, match="1"):
        runtime._nodes_by_public_id()
    assert descendants._public_id_nodes is None
