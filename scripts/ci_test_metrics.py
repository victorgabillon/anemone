"""Run the unchanged pytest selection and retain timing and identity evidence."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from _pytest.reports import TestReport


def source_inputs(root: Path) -> dict[str, str]:
    """Bind retained evidence to shared specifications as well as implementation."""
    files = set()
    for directory in (
        "src",
        "tests",
        "scripts",
        "specs",
        "requirements",
        ".github/workflows",
        "rust/src",
        "rust/tests",
        "rust/examples",
        "bindings/python/src",
    ):
        files.update(
            path
            for path in (root / directory).rglob("*")
            if path.is_file()
            and path.suffix
            in {".py", ".rs", ".json", ".toml", ".yaml", ".yml", ".txt", ".md"}
        )
    for name in (
        "pyproject.toml",
        "rust/Cargo.toml",
        "rust/Cargo.lock",
        "bindings/python/Cargo.toml",
        "bindings/python/Cargo.lock",
    ):
        if (root / name).is_file():
            files.add(root / name)
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(files)
    }


class TestMetrics:
    """Observe pytest hooks without altering collection, fixtures or outcomes."""

    def __init__(self) -> None:
        """Create a separate recorder for this invocation."""
        self.selected: list[str] = []
        self.deselected: list[str] = []
        self.reports: list[dict[str, object]] = []

    def pytest_collection_finish(self, session: pytest.Session) -> None:
        """Record the final selection after marker filtering."""
        self.selected = [item.nodeid for item in session.items]

    def pytest_deselected(self, items: list[pytest.Item]) -> None:
        """Retain excluded identities so disappearance remains visible."""
        self.deselected.extend(item.nodeid for item in items)

    def pytest_runtest_logreport(self, report: TestReport) -> None:
        """Record every phase, including failures and skips."""
        self.reports.append(
            {
                "nodeid": report.nodeid,
                "phase": report.when,
                "duration": report.duration,
                "outcome": report.outcome,
            }
        )


def main() -> int:
    """Pass through pytest's arguments and exit code, adding only measurements."""
    recorder = TestMetrics()
    root = Path(__file__).resolve().parents[1]
    inputs = source_inputs(root)
    started = time.monotonic()
    code = pytest.main(sys.argv[1:], plugins=[recorder])
    unchanged = inputs == source_inputs(root)
    if not unchanged:
        code = pytest.ExitCode.TESTS_FAILED
    output = Path(os.environ.get("CI_REPORT_DIR", ".ci-reports"))
    output.mkdir(parents=True, exist_ok=True)
    (output / "tests.json").write_text(
        json.dumps(
            {
                "selected_ids": recorder.selected,
                "deselected_ids": recorder.deselected,
                "reports": recorder.reports,
                "elapsed_seconds": time.monotonic() - started,
                "exit_code": int(code),
                "source_sha256": inputs,
                "source_unchanged": unchanged,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
