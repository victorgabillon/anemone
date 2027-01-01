"""Opt-in identity ownership protects bounded queries without private-memory claims."""

import copy
from typing import Any

import pytest
from valanga.evaluations import Certainty, Value

from anemone.nodes.algorithm_node.algorithm_node import AlgorithmNode
from anemone.nodes.tree_node import TreeNode
from anemone.trees.descendants import RangedDescendants
from anemone.value_updates import NodeValueUpdate
from tests import test_node_reevaluation as reevaluation
from tests.test_node_value_updates import _runtime_with_one_expansion
from tests.test_reachable_evidence import _node


def population(count: int) -> Any:
    """Use actual concrete nodes whose physical state must never be resolved."""
    nodes = [_node(i, 0, Value(float(i), Certainty.ESTIMATE)) for i in range(count)]
    owner: Any = RangedDescendants()
    owner.descendants_at_tree_depth = {0: {str(n.id): n for n in nodes}}
    owner.number_of_descendants_at_tree_depth = {0: count}
    owner.number_of_descendants = count
    owner.min_tree_depth = owner.max_tree_depth = 0
    return owner


@pytest.mark.parametrize("count", [100, 500, 2000])
def test_hundred_ids_have_no_population_traversal_and_old_audit_fails_guard(
    monkeypatch: pytest.MonkeyPatch, count: int
) -> None:
    """The actual query rejects a realistic full-audit bypass at multiple N."""
    owner = population(count)
    owner.enable_strict_public_ids()
    original = owner._iter_public_nodes
    visits = 0
    id_reads = 0
    original_id = AlgorithmNode.id.fget

    def counted_id(node: Any) -> int:
        nonlocal id_reads
        id_reads += 1
        return original_id(node)

    monkeypatch.setattr(AlgorithmNode, "id", property(counted_id))

    def counted() -> Any:
        nonlocal visits
        for node in original():
            visits += 1
            yield node

    monkeypatch.setattr(owner, "_iter_public_nodes", counted)
    requested = tuple(str(i) for i in range(100))
    answer = tuple(owner.public_node_lookup()[key].id for key in requested)
    assert answer == tuple(range(100))
    assert visits == 0
    assert id_reads == 100
    # Test-only prior behavior, same owner and output; the same bound must reject it.
    owner._strict_public_ids = False
    old = tuple(owner.public_node_lookup()[key].id for key in requested)
    assert old == answer
    assert visits == count * 100
    with pytest.raises(AssertionError):
        assert visits == 0


@pytest.mark.parametrize(
    "damage",
    [
        "id",
        "depth",
        "binding",
        "delete-id",
        "delete-binding",
        "layer",
        "outer",
        "counts",
        "bounds",
        "replace",
    ],
)
def test_public_mutation_is_refused_and_escaped_aliases_are_detached(
    damage: str,
) -> None:
    """Read aliases never expose the strict backing dictionaries."""
    owner = population(3)
    old_layers = owner.descendants_at_tree_depth
    old_counts = owner.number_of_descendants_at_tree_depth
    node = old_layers[0]["1"]
    owner.enable_strict_public_ids()
    old_layers[0]["1"] = old_layers[0]["0"]
    old_counts[0] = 50
    assert owner.public_node_lookup()["1"] is node
    assert owner.number_of_descendants_at_tree_depth[0] == 3
    with pytest.raises((AttributeError, TypeError)):
        if damage == "id":
            node.tree_node.id_ = 0
        elif damage == "depth":
            node.tree_node.tree_depth_ = 2
        elif damage == "binding":
            node.tree_node = copy.copy(node.tree_node)
        elif damage == "delete-id":
            del node.tree_node.id_
        elif damage == "delete-binding":
            del node.tree_node
        elif damage == "layer":
            owner[0]["1"] = owner[0]["0"]
        elif damage == "outer":
            owner.descendants_at_tree_depth[0] = {}
        elif damage == "counts":
            owner.number_of_descendants_at_tree_depth[0] = 2
        elif damage == "bounds":
            owner.max_tree_depth = 20
        else:
            owner[0] = {}
    assert owner.public_node_lookup()["1"] is node


def test_custom_and_malformed_admission_never_enable_fast_authority() -> None:
    """Opt-in refusal leaves legacy auditing, including unrequested duplicates."""
    owner = population(3)
    owner[0]["2"].tree_node.id_ = 0
    with pytest.raises(RuntimeError, match="duplicate public node id"):
        owner.enable_strict_public_ids()
    assert not owner._strict_public_ids
    owner = population(3)
    owner.number_of_descendants = 2
    with pytest.raises(ValueError, match="counts"):
        owner.enable_strict_public_ids()
    assert not owner._strict_public_ids
    owner = population(3)

    class CustomNode:
        id = 2
        tree_depth = 0

    owner[0]["2"] = CustomNode()
    with pytest.raises(TypeError, match="concrete nodes"):
        owner.enable_strict_public_ids()
    assert not owner._strict_public_ids


def test_real_growth_transposition_removal_and_duplicate_preflight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Actual Growth maintains one map and the existing shared-node propagation."""
    monkeypatch.setitem(reevaluation._CHILDREN_BY_ID, 2, [3])
    runtime = _runtime_with_one_expansion()
    owner = runtime.tree.descendants
    owner.enable_strict_public_ids()
    index = owner._public_id_nodes
    runtime.step()
    runtime.step()
    child = owner.node_at(tree_depth=2, state_tag=3)
    assert len(child.parent_nodes) == 2
    assert runtime._nodes_by_public_id()[str(child.id)] is child
    assert owner._public_id_nodes is index
    before = len(index)
    with pytest.raises(RuntimeError, match="duplicate public node id"):
        owner.register_descendant(child)
    assert len(runtime._nodes_by_public_id()) == before
    result = runtime.apply_node_value_updates([NodeValueUpdate(str(child.id), 2.0)])
    assert result.applied_count == 1 and result.recomputed_count == 3
    owner.unregister_descendant(child)
    assert str(child.id) not in runtime._nodes_by_public_id()
    owner.register_descendant(child)
    assert runtime._nodes_by_public_id()[str(child.id)] is child


@pytest.mark.parametrize("operation", ["register", "remove"])
def test_interrupted_membership_refuses_fast_reads_until_new_owner(
    monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    """No partially advanced map/count becomes complete authority on retry."""
    runtime = _runtime_with_one_expansion()
    owner = runtime.tree.descendants
    owner.enable_strict_public_ids()
    node = runtime._all_nodes_in_tree_order()[-1]
    if operation == "register":
        owner.unregister_descendant(node)

    def interrupted(_node: Any) -> None:
        message = "membership interrupted"
        raise OSError(message)

    monkeypatch.setattr(
        owner,
        "_register_public_id" if operation == "register" else "_unregister_public_id",
        interrupted,
    )
    with pytest.raises(OSError, match="membership interrupted"):
        (
            owner.register_descendant
            if operation == "register"
            else owner.unregister_descendant
        )(node)
    with pytest.raises(RuntimeError, match="discard and restore"):
        owner.public_node_lookup()
    with pytest.raises(RuntimeError, match="discard and restore"):
        owner.enable_strict_public_ids()


def test_omitting_identity_write_guard_is_detected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The positive refusal guard rejects a realistic test-only missing interceptor."""
    owner = population(3)
    owner.enable_strict_public_ids()
    node = owner.public_node_lookup()["1"]

    def requires_refusal() -> None:
        with pytest.raises(AttributeError, match="immutable"):
            node.tree_node.id_ = 0

    requires_refusal()
    with monkeypatch.context() as scoped:
        scoped.setattr(TreeNode, "__setattr__", object.__setattr__)
        with pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"):
            requires_refusal()
    # This deliberately omitted interceptor is outside production authority;
    # do not pretend the bounded query also detects arbitrary private corruption.
    assert node.id == 0


@pytest.mark.parametrize("method", ["set_child_for_branch", "add_parent"])
def test_interrupted_real_endpoint_write_invalidates_lookup(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    """Birth and transposition failures fence the existing owner, not a local cache."""
    monkeypatch.setitem(reevaluation._CHILDREN_BY_ID, 2, [3])
    runtime = _runtime_with_one_expansion()
    runtime.tree.descendants.enable_strict_public_ids()
    original = getattr(AlgorithmNode, method)

    def interrupted(node: Any, *args: Any, **kwargs: Any) -> Any:
        original(node, *args, **kwargs)
        message = "endpoint interrupted"
        raise OSError(message)

    monkeypatch.setattr(AlgorithmNode, method, interrupted)
    with pytest.raises(OSError, match="endpoint interrupted"):
        runtime.step()
    with pytest.raises(RuntimeError, match="discard and restore"):
        runtime._nodes_by_public_id()


def test_interrupted_sealing_never_publishes_fast_authority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A refused partial seal leaves the independent full-audit path in force."""
    owner = population(3)
    original = TreeNode.__setattr__
    writes = 0

    def interrupted(node: Any, name: str, value: Any) -> None:
        nonlocal writes
        if name == "_public_identity_sealed":
            writes += 1
            if writes == 2:
                message = "seal interrupted"
                raise OSError(message)
        original(node, name, value)

    with monkeypatch.context() as scoped:
        scoped.setattr(TreeNode, "__setattr__", interrupted)
        with pytest.raises(OSError, match="seal interrupted"):
            owner.enable_strict_public_ids()
    assert not owner._strict_public_ids
    assert len(owner.public_node_lookup()) == 3
    owner.enable_strict_public_ids()
    assert len(owner.public_node_lookup()) == 3


def test_merge_cannot_export_strict_source_storage_or_mutate_strict_destination() -> (
    None
):
    """Existing bulk merge copies strict inputs and refuses a strict destination."""
    left = population(3)
    right = population(3)
    for node in right[0].values():
        node.tree_node.id_ += 3
        node.tree_node.tree_depth_ = 1
    right.descendants_at_tree_depth = {1: right[0]}
    right.number_of_descendants_at_tree_depth = {1: 3}
    right.min_tree_depth = right.max_tree_depth = 1
    left.enable_strict_public_ids()
    right.enable_strict_public_ids()
    target: Any = RangedDescendants()
    target.merge(left, right)
    target[0].clear()
    assert len(left[0]) == 3
    with pytest.raises(TypeError, match="fresh owner"):
        left.merge(left, right)
    assert len(left.public_node_lookup()) == 3


def test_empty_strict_registry_accepts_first_owned_birth() -> None:
    """Cold empty owners retain their normal first-registration boundary."""
    owner: Any = RangedDescendants()
    owner.enable_strict_public_ids()
    node = _runtime_with_one_expansion()._all_nodes_in_tree_order()[0]
    owner.register_descendant(node)
    assert owner.public_node_lookup()[str(node.id)] is node


@pytest.mark.parametrize("allow_missing", [False, True])
def test_strict_missing_ids_keep_existing_refusal_and_retry(
    allow_missing: bool,
) -> None:
    """A refused missing-ID request does not poison an otherwise complete owner."""
    runtime = _runtime_with_one_expansion()
    runtime.tree.descendants.enable_strict_public_ids()
    update = NodeValueUpdate("missing-node", 0.7)
    if allow_missing:
        result = runtime.apply_node_value_updates([update], allow_missing=True)
        assert result.applied_count == 0
        assert result.missing_node_ids == ("missing-node",)
    else:
        with pytest.raises(ValueError, match="missing node ids"):
            runtime.apply_node_value_updates([update], allow_missing=False)
    node = runtime._all_nodes_in_tree_order()[-1]
    result = runtime.apply_node_value_updates([NodeValueUpdate(str(node.id), 0.7)])
    assert result.applied_count == 1
