"""Run offline in the owner's terminal; preserve commands, identities and logs."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

SOURCE = Path(__file__).resolve().parents[3]
RUNTIME = Path(
    "/home/pompote/oldata/victor/audits/anemone-recursive-estimates-20261217"
)
TEST = RUNTIME / "test-env/bin/python"
TOOL = RUNTIME / "tool-env/bin/python"
TOOL_SITE = Path(
    "/home/pompote/oldata/victor/python314-chipiron-20261028/venv/lib/python3.14/site-packages"
)


def git(*args: str) -> str:
    """Read the source identity and tracked membership through Git."""
    return subprocess.check_output(["git", "-C", str(SOURCE), *args], text=True).strip()


def require(condition: bool, message: str) -> None:
    """Stop on any failed validation or preservation precondition."""
    if not condition:
        raise RuntimeError(message)


def digest(path: Path) -> str:
    """Hash retained evidence without altering its contents."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    """Record the selected external validation while retaining all evidence."""
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("focused", "full", "measure", "g34"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    require(not output.is_relative_to(SOURCE), "Keep outputs outside the checkout")
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.exit(
            2,
            f"Existing output preserved: {output}\n"
            f"Review: {output / 'RESULT.json'}\nNo validation was started.\n",
        )
    result = {"status": "FAIL_OR_INTERRUPTED", "mode": args.mode, "commands": []}
    environment = dict(os.environ)
    environment.update(
        PIP_NO_INDEX="1",
        UV_OFFLINE="1",
        PYTHON_JIT="0",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        PYRIGHT_PYTHON_FORCE_VERSION="1.1.414",
        PYRIGHT_PYTHON_USE_BUNDLED_PYRIGHT="1",
        PYRIGHT_PYTHON_IGNORE_WARNINGS="1",
        PYRIGHT_PYTHON_NODEJS_WHEEL="0",
        PYRIGHT_PYTHON_GLOBAL_NODE="1",
        npm_config_offline="true",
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
        PYTHONPATH=str(SOURCE / "src") + os.pathsep + str(SOURCE),
    )

    def save() -> None:
        (output / "RESULT.json").write_text(json.dumps(result, indent=2) + "\n")

    def run(name: str, command: Sequence[str | Path]) -> None:
        record = {"name": name, "argv": list(map(str, command)), "exit_code": None}
        result["commands"].append(record)
        save()
        start = time.monotonic()
        log = output / f"{name}.log"
        with log.open("x") as stream:
            completed = subprocess.run(
                command,
                cwd=SOURCE,
                env=environment,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=False,
            )
        record.update(
            exit_code=completed.returncode,
            elapsed_s=time.monotonic() - start,
            log=str(log),
            log_sha256=digest(log),
        )
        save()
        require(completed.returncode == 0, f"{name} failed; see {log}")

    def module(
        python: str | Path,
        name: str,
        *arguments: str | int | Path,
        paths: list[str] | None = None,
    ) -> list[str]:
        roots = paths or [str(SOURCE / "src"), str(SOURCE)]
        bootstrap = f"import runpy,sys; sys.path[:0]={roots!r}; runpy.run_module({name!r},run_name='__main__')"
        return [str(python), "-I", "-B", "-c", bootstrap, *map(str, arguments)]

    try:
        seal = json.loads((RUNTIME / "CANDIDATE-review-06.json").read_text())
        result.update(
            commit=git("rev-parse", "HEAD"), tree=git("rev-parse", "HEAD^{tree}")
        )
        require(
            result["commit"] == seal["commit"] and result["tree"] == seal["tree"],
            "Source differs from sealed candidate",
        )
        require(
            not git("status", "--porcelain"),
            "Preserve existing edits; source must be clean",
        )
        for name, expected in seal["files"].items():
            require(digest(SOURCE / name) == expected, f"Source changed: {name}")
        save()
        # Inspect installed dependencies only. No package manager, environment
        # rebuild, GPU import, network install or mutable donor cache is used.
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

        if args.mode in ("measure", "g34"):
            require(
                args.validation is not None, "Supply completed --validation RESULT.json"
            )
            validation = json.loads(args.validation.read_text())
            require(
                validation["status"] == "PASS"
                and validation["mode"] == "full"
                and validation["commit"] == result["commit"]
                and validation["tree"] == result["tree"],
                "Need full validation of this exact candidate",
            )
            result["validation_sha256"] = digest(args.validation)
            workloads = (
                [("g34", 0)]
                if args.mode == "g34"
                else [
                    (kind, count)
                    for kind in ("synthetic", "reachable")
                    for count in (10000, 100000)
                ]
            )
            for kind, count in workloads:
                for allocations in (False, True):
                    name = f"{kind}-{count}-{'memory' if allocations else 'time'}"
                    run(
                        name,
                        module(
                            TEST,
                            "docs.research.recursive_estimates.diagnose",
                            kind,
                            "--nodes",
                            count,
                            "--output",
                            output / name,
                            *(["--allocations"] if allocations else []),
                        ),
                    )
        else:
            run(
                "import-profile",
                [
                    str(TEST),
                    "-I",
                    "-B",
                    "-X",
                    "importtime",
                    "-c",
                    f"import sys; sys.path[:0]={[str(SOURCE / 'src'), str(SOURCE)]!r}; import anemone.evidence",
                ],
            )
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
                    module(
                        TOOL,
                        "ruff",
                        "format",
                        "--check",
                        "src",
                        "tests",
                        "scripts",
                        "docs/research/recursive_estimates",
                    ),
                )
                run("pylint", module(TOOL, "pylint", "src/anemone"))
                run(
                    "mypy",
                    module(
                        TOOL,
                        "mypy",
                        "--strict",
                        "src/anemone",
                        "tests/typing/contracts.py",
                    ),
                )
                pyright = TOOL_SITE / "pyright/dist"
                require(
                    json.loads((pyright / "package.json").read_text())["version"]
                    == "1.1.414",
                    "Wrong bundled Pyright",
                )
                require(Path("/usr/bin/node").is_file(), "Missing offline Node.js")
                run(
                    "pyright",
                    [
                        "/usr/bin/node",
                        str(pyright / "index.js"),
                        "--pythonpath",
                        str(TOOL),
                        "src/anemone",
                        "tests/typing/contracts.py",
                    ],
                )
                run(
                    "type-contracts",
                    [str(TOOL), "-B", "scripts/check_type_contracts.py"],
                )
                stage = output / "build-source"
                for relative in git("ls-files").splitlines():
                    destination = stage / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(SOURCE / relative, destination)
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
                artifacts = sorted((output / "dist").iterdir())
                run("twine", module(TOOL, "twine", "check", "--strict", *artifacts))
                wheels = list((output / "dist").glob("*.whl"))
                require(len(wheels) == 1, "Expected one candidate wheel")
                site = output / "installed-wheel"
                with zipfile.ZipFile(wheels[0]) as wheel:
                    wheel.extractall(site)
                result["wheel_sha256"] = digest(wheels[0])
                paths = [str(site), str(SOURCE)]
                environment["PYTHONPATH"] = os.pathsep.join(paths)
                run(
                    "installed-import",
                    [
                        str(TEST),
                        "-I",
                        "-B",
                        "-c",
                        f"import sys; sys.path[:0]={paths!r}; import anemone; from anemone.evidence import recursive_estimates; print(anemone.__file__); assert anemone.__file__.startswith({str(site)!r})",
                    ],
                )
            tests = (
                ["tests"]
                if args.mode == "full"
                else [
                    "tests/test_statistical_estimates.py",
                    "tests/test_statistical_minimax.py",
                    "tests/test_reachable_evidence.py",
                    "tests/test_incremental_evidence.py",
                    "tests/training_export",
                    "tests/test_public_runtime_annotations.py",
                ]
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
                    *tests,
                    paths=paths,
                ),
            )
            cases = list(ET.parse(output / "junit.xml").getroot().iter("testcase"))
            new_cases = []
            for name in ("test_statistical_estimates", "test_statistical_minimax"):
                module_cases = [
                    case for case in cases if name in case.get("classname", "")
                ]
                require(
                    bool(module_cases)
                    and all(case.find("skipped") is None for case in module_cases),
                    f"{name} tests absent or skipped",
                )
                new_cases.extend(module_cases)
            require(
                all(
                    case.find(tag) is None
                    for case in cases
                    for tag in ("failure", "error")
                ),
                "JUnit failures",
            )
            result["tests"] = {
                "total": len(cases),
                "new": len(new_cases),
                "skipped": sum(case.find("skipped") is not None for case in cases),
            }
        require(
            not git("status", "--porcelain")
            and git("rev-parse", "HEAD") == result["commit"],
            "Source changed during validation",
        )
        result["status"] = "PASS"
    finally:
        save()
        print(output / "RESULT.json")


if __name__ == "__main__":
    main()
