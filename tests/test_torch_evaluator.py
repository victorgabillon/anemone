"""Explicit optional-nn consumer contracts; core remains usable without Torch."""

from dataclasses import dataclass
from typing import Any

import pytest
from valanga import Color

from anemone.nn.torch_evaluator import TorchMasterNNStateEvaluator

torch = pytest.importorskip("torch")


@dataclass
class _Position:
    features: Any
    turn: Color = Color.WHITE
    tag: str = "position"

    def is_game_over(self) -> bool:
        return False

    def pprint(self) -> str:
        return self.tag


@dataclass
class _Representation:
    tensor: Any

    def get_evaluator_input(self, state: _Position) -> Any:
        return self.tensor


@dataclass
class _Item:
    state: _Position
    state_representation: _Representation | None = None


class _Over:
    def check_obvious_over_events(self, state: _Position) -> tuple[None, None]:
        return None, None


@pytest.fixture
def evaluator() -> TorchMasterNNStateEvaluator:
    """Build the real optional Coral consumer around a deterministic module."""
    coral = pytest.importorskip("coral.neural_networks.nn_state_evaluator")
    converters = pytest.importorskip(
        "coral.neural_networks.output_converters.output_value_converter"
    )
    net = torch.nn.Linear(2, 1)
    with torch.no_grad():
        net.weight.copy_(torch.tensor([[0.25, -0.5]]))
        net.bias.fill_(0.1)
    consumer = coral.NNBWStateEvaluator(
        net,
        converters.PlayerToMoveValueToValueWhiteConverter(),
        lambda state: state.features,
    )
    return TorchMasterNNStateEvaluator(_Over(), consumer)


def test_optional_nn_eager_single_batch_and_cached_inputs(
    evaluator: TorchMasterNNStateEvaluator,
) -> None:
    """Use Coral's converter and original module on both batch input paths."""
    inputs = torch.tensor([1.0, 2.0], requires_grad=True)
    white = _Position(inputs)
    black = _Position(inputs, Color.BLACK)
    with torch.no_grad():
        expected = evaluator.state_evaluator.net(inputs).item()
    assert evaluator._model is evaluator.state_evaluator.net
    evaluator.state_evaluator.net.train()
    assert evaluator.value_white(white) == expected
    assert not evaluator.state_evaluator.net.training
    items = [_Item(white), _Item(black, _Representation(inputs))]
    calls: list[Any] = []
    hook = evaluator.state_evaluator.net.register_forward_hook(
        lambda module, args, output: calls.append(output.shape)
    )
    try:
        assert evaluator.value_white_batch_items(items) == [expected, -expected]
    finally:
        hook.remove()
    assert calls == [torch.Size([2, 1])]
    assert [v.score for v in evaluator.evaluate_batch_items(items)] == [
        expected,
        -expected,
    ]
    assert evaluator.evaluate(white).score == expected
    assert torch.is_grad_enabled() and inputs.requires_grad
    assert inputs.grad is None
    assert all(p.grad is None for p in evaluator.state_evaluator.net.parameters())


def test_optional_nn_model_remains_trainable(
    evaluator: TorchMasterNNStateEvaluator,
) -> None:
    """Evaluation does not replace parameters or disable subsequent autograd."""
    model = evaluator.state_evaluator.net
    parameters = list(model.parameters())
    inputs = torch.tensor([1.0, 2.0], requires_grad=True)
    evaluator.evaluate(_Position(inputs))
    model.train()
    model(inputs).sum().backward()
    torch.testing.assert_close(inputs.grad, torch.tensor([0.25, -0.5]))
    assert all(p.grad is not None for p in parameters)
    assert [id(p) for p in parameters] == [id(p) for p in model.parameters()]
