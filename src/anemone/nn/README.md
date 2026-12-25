# Neural evaluators

This folder contains optional integrations that rely on extra dependencies.

- `torch_evaluator.py` implements `TorchMasterNNStateEvaluator`, a
  torch-backed `MasterStateEvaluator` that batches evaluations for speed.

Install the optional `nn` extra to use these integrations.

The eager model remains the consumer's original `nn.Module`; there is no
`script` option or TorchScript copy. Weights and optimizers belong to the
consumer. Evaluation does not disable later gradient propagation.
