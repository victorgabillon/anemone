"""Owner-executed offline gates; no installs, environment changes or benchmarks."""

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1]
# Reuse the already qualified dependency donors without changing either one.
ENVIRONMENTS = Path(
    "/home/pompote/oldata/victor/audits/anemone-recursive-estimates-20261217"
)
TEST = ENVIRONMENTS / "test-env/bin/python"
TOOL = ENVIRONMENTS / "tool-env/bin/python"
FOCUSED = [
    "tests/test_selective_rollouts.py",
    "tests/test_selective_rollout_integration.py",
    "tests/test_rollout_opening_expansion_executor.py",
    "tests/test_rollout_action_selectors.py",
    "tests/test_opening_expansion_factory.py",
    "tests/test_checkpoint_rollout_rng.py",
    "tests/test_public_runtime_annotations.py",
    "tests/integration/test_atomheart_nim_uniform_search.py",
    "tests/integration/test_atomheart_integer_reduction_uniform_search.py",
]


def require(condition: object, message: str) -> None:
    """Stop a gate without weakening its prerequisites."""
    if not condition:
        raise RuntimeError(message)


def git(*args: str) -> str:
    """Read source identity without fetching or modifying refs."""
    return subprocess.check_output(["git", "-C", str(SOURCE), *args], text=True).strip()


def module(
    python: Path, name: str, *args: object, paths: list[str] | None = None
) -> list[str]:
    """Load the chosen source or extracted wheel ahead of installed donors."""
    roots = paths if paths is not None else [str(SOURCE / "src"), str(SOURCE)]
    bootstrap = f"import runpy,sys; sys.path[:0]={roots!r}; runpy.run_module({name!r},run_name='__main__')"
    return [str(python), "-I", "-B", "-c", bootstrap, *map(str, args)]


def main() -> None:
    """Run one bounded gate and retain identities, versions, logs and exit codes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("focused", "full"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--focused", type=Path)
    args = parser.parse_args()
    require(not git("status", "--porcelain"), "Commit the candidate before validation")
    require(git("rev-parse", "HEAD") == args.commit, "Candidate commit mismatch")
    output = args.output.resolve()
    require(not output.is_relative_to(SOURCE), "Keep outputs outside source")
    ancestor = output.parent
    while not ancestor.exists():
        ancestor = ancestor.parent
    require(
        shutil.disk_usage(ancestor).free >= 2 * 1024**3,
        "Need 2 GiB free for retained gate evidence",
    )
    output.mkdir(parents=True, exist_ok=False)
    result = {
        "status": "FAIL_OR_INTERRUPTED",
        "mode": args.mode,
        "commit": args.commit,
        "tree": git("rev-parse", "HEAD^{tree}"),
        "commands": [],
    }
    deadline = time.monotonic() + (300 if args.mode == "focused" else 1800)
    environment = dict(os.environ)
    environment.update(
        PIP_NO_INDEX="1",
        UV_OFFLINE="1",
        npm_config_offline="true",
        PYTHON_JIT="0",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        PYRIGHT_PYTHON_FORCE_VERSION="1.1.414",
        PYRIGHT_PYTHON_USE_BUNDLED_PYRIGHT="1",
        PYRIGHT_PYTHON_NODEJS_WHEEL="0",
        PYRIGHT_PYTHON_GLOBAL_NODE="1",
        PATH="/usr/bin:" + os.environ.get("PATH", ""),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        COVERAGE_FILE=str(output / ".coverage"),
        TMPDIR=str(output),
        XDG_CACHE_HOME=str(output / "cache"),
        PYLINTHOME=str(output / "pylint"),
        MYPY_CACHE_DIR=str(output / "mypy"),
        RUFF_CACHE_DIR=str(output / "ruff"),
        PYTHONPATH=os.pathsep.join([str(SOURCE / "src"), str(SOURCE)]),
    )

    def save() -> None:
        (output / "RESULT.json").write_text(json.dumps(result, indent=2) + "\n")

    def run(name: str, argv: list[str]) -> None:
        record = {"name": name, "argv": argv, "exit_code": None}
        result["commands"].append(record)
        save()
        started = time.monotonic()
        remaining = deadline - started
        require(remaining > 0, "Active-time budget exhausted")
        log = output / f"{name}.log"
        with log.open("x") as stream:
            process = subprocess.Popen(
                argv,
                cwd=SOURCE,
                env=environment,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                code = process.wait(timeout=remaining)
            except BaseException:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                record.update(
                    exit_code=124, elapsed_s=time.monotonic() - started, log=str(log)
                )
                save()
                raise
        record.update(
            exit_code=code, elapsed_s=time.monotonic() - started, log=str(log)
        )
        save()
        require(code == 0, f"{name} failed: {log}")

    try:
        save()
        if args.mode == "full":
            require(
                args.focused is not None, "Supply the completed focused RESULT.json"
            )
            focused = json.loads(args.focused.read_text())
            require(
                all(focused.get(key) == result[key] for key in ("commit", "tree"))
                and focused.get("mode") == "focused"
                and focused.get("status") == "PASS",
                "Need a passing focused gate for this exact source",
            )
        probe = """
import importlib.metadata as m, hashlib, json, sys
expected=json.loads(sys.argv[1]); report={"python":sys.version,"distributions":{}}
assert sys.version_info[:2] == (3,14), sys.version
for name,version in expected.items():
 d=m.distribution(name); assert d.version==version,(name,d.version,version)
 report["distributions"][name]={"version":d.version,"direct_url":d.read_text("direct_url.json"),"record_sha256":hashlib.sha256(d.read_text("RECORD").encode()).hexdigest()}
print(json.dumps(report,indent=2))
"""
        for name, python, packages in (
            (
                "test-environment",
                TEST,
                {
                    "pytest": "9.1.1",
                    "coverage": "7.17.0",
                    "pytest-cov": "7.1.0",
                    "valanga": "0.3.0",
                    "atomheart": "0.3.0",
                    "parsley-coco": "0.2.0",
                },
            ),
            (
                "tool-environment",
                TOOL,
                {
                    "ruff": "0.17.3",
                    "pylint": "4.1.3",
                    "mypy": "2.4.0",
                    "pyright": "1.1.414",
                    "build": "1.6.1",
                    "twine": "7.0.0",
                    "setuptools": "84.2.1",
                    "valanga": "0.3.0",
                },
            ),
        ):
            run(name, [str(python), "-I", "-B", "-c", probe, json.dumps(packages)])
        paths = None
        if args.mode == "full":
            run(
                "ruff",
                module(
                    TOOL,
                    "ruff",
                    "check",
                    "src",
                    "scripts",
                    "tests/typing",
                    "tests/test_public_runtime_annotations.py",
                ),
            )
            run(
                "format",
                module(TOOL, "ruff", "format", "--check", "src", "tests", "scripts"),
            )
            run("pylint", module(TOOL, "pylint", "src/anemone"))
        # Check injected-policy contracts before promoting a focused candidate.
        # FULL repeats these checks as part of qualification of the same source.
        run(
            "mypy",
            module(
                TOOL, "mypy", "--strict", "src/anemone", "tests/typing/contracts.py"
            ),
        )
        run(
            "pyright",
            module(
                TOOL,
                "pyright",
                "--pythonpath",
                TOOL,
                "src/anemone",
                "tests/typing/contracts.py",
            ),
        )
        run("contracts", module(TOOL, "scripts.check_type_contracts"))
        if args.mode == "full":
            stage = output / "build-source"
            for relative in filter(None, git("ls-files", "-z").split("\0")):
                target = stage / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(SOURCE / relative, target)
            run(
                "build",
                module(
                    TOOL,
                    "build",
                    "--no-isolation",
                    "--sdist",
                    "--wheel",
                    "--outdir",
                    output / "dist",
                    stage,
                ),
            )
            run(
                "twine",
                module(
                    TOOL,
                    "twine",
                    "check",
                    "--strict",
                    *sorted((output / "dist").iterdir()),
                ),
            )
            wheels = list((output / "dist").glob("*.whl"))
            require(len(wheels) == 1, "Expected one wheel")
            with wheels[0].open("rb") as stream:
                result["wheel_sha256"] = hashlib.file_digest(
                    stream, "sha256"
                ).hexdigest()
            site = output / "installed-wheel"
            with zipfile.ZipFile(wheels[0]) as wheel:
                wheel.extractall(site)
            paths = [str(site), str(SOURCE)]
            environment["PYTHONPATH"] = os.pathsep.join(paths)
            run(
                "installed-import",
                [
                    str(TEST),
                    "-I",
                    "-B",
                    "-c",
                    f"import sys; sys.path[:0]={paths!r}; import anemone; print(anemone.__file__); assert anemone.__file__.startswith({str(site)!r})",
                ],
            )
        run(
            "pytest",
            module(
                TEST,
                "pytest",
                "-p",
                "pytest_cov.plugin",
                "-o",
                "addopts=",
                "--import-mode=importlib",
                "--cov=anemone",
                "--cov-branch",
                "--cov-report=json:" + str(output / "coverage.json"),
                "-o",
                f"cache_dir={output / 'pytest-cache'}",
                "--basetemp",
                output / "pytest-tmp",
                "--junitxml",
                output / "junit.xml",
                *(["tests"] if args.mode == "full" else FOCUSED),
                paths=paths,
            ),
        )
        cases = list(ET.parse(output / "junit.xml").getroot().iter("testcase"))
        for name in ("test_selective_rollouts", "test_selective_rollout_integration"):
            matched = [case for case in cases if name in case.get("classname", "")]
            require(
                matched and all(case.find("skipped") is None for case in matched),
                f"Missing or skipped {name}",
            )
        require(
            not git("status", "--porcelain")
            and git("rev-parse", "HEAD") == args.commit,
            "Source changed during validation",
        )
        result["tests"] = len(cases)
        result["status"] = "PASS"
    finally:
        save()
        print(output / "RESULT.json")


if __name__ == "__main__":
    main()
