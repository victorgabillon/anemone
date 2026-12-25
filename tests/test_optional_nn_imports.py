"""Keep ordinary search imports independent of optional neural dependencies."""

import subprocess
import sys
import textwrap


def test_core_imports_without_torch_or_coral() -> None:
    """Block both optional packages in a fresh interpreter, without uninstalling."""
    program = textwrap.dedent(
        """
        import importlib.abc
        import sys

        class NoNeuralPackages(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in {'torch', 'coral'}:
                    raise ModuleNotFoundError(fullname)
                return None

        sys.meta_path.insert(0, NoNeuralPackages())
        from anemone import create_search
        from anemone.nn.torch_evaluator import (
            TorchDependencyError,
            TorchMasterNNStateEvaluator,
        )

        assert callable(create_search)
        assert not {'torch', 'coral'} & sys.modules.keys()
        try:
            TorchMasterNNStateEvaluator(over=None, state_evaluator=None)
        except TorchDependencyError:
            pass
        else:
            raise AssertionError('The optional evaluator must require Torch')
        """
    )
    subprocess.run(
        [sys.executable, "-B", "-c", program],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
