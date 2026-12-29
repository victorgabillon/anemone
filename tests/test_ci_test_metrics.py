"""Shared fixture changes invalidate the ordinary Python lane's retained inputs."""

import runpy
from pathlib import Path

_metrics = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts/ci_test_metrics.py")
)


def test_shared_specification_is_an_evidence_input(tmp_path: Path) -> None:
    """Equal source with a changed shared expectation is different evidence."""
    fixture = tmp_path / "specs/fixtures/example.json"
    fixture.parent.mkdir(parents=True)
    fixture.write_text('{"choice": 1}')
    before = _metrics["source_inputs"](tmp_path)
    fixture.write_text('{"choice": 2}')
    after = _metrics["source_inputs"](tmp_path)
    assert before.keys() == after.keys() == {"specs/fixtures/example.json"}
    assert before != after
