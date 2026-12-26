# Tests

The suite covers search assembly, node selection, evaluation and propagation,
checkpoint restoration, rollout budgets and RNG continuation, as well as optional
neural evaluation and typing contracts.

For a small executable search, start with
[`test_selective_rollout_integration.py`](test_selective_rollout_integration.py).
For exploration-index fixtures, see [`test_indices.py`](test_indices.py),
[`fake_yaml_game.py`](fake_yaml_game.py) and [`data/`](data/).

The [Tox configuration](../pyproject.toml) defines validation environments.
Choose a focused case for the behavior being changed; a source test is distinct
from installed-package acceptance. Environment setup may install dependencies.
