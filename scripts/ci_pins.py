"""Emit pip constraints for CI after checking independently declared tool pins."""

import os
import re
import sys
import tomllib
from pathlib import Path


def tool_pins(groups: list[list[str]]) -> dict[str, str]:
    """Collect exact versions while preserving the original extras in the project."""
    pins: dict[str, str] = {}
    for group in groups:
        for spec in group:
            match = re.fullmatch(r"([\w.-]+)(?:\[.*?\])?==(\d+(?:\.\d+)*)", spec)
            if match:
                name, version = match.groups()
                name = re.sub(r"[-_.]+", "-", name.lower())
                if pins.setdefault(name, version) != version:
                    sys.exit(f"Conflicting pins for {name}")
    return pins


def main() -> None:
    """Require agreement before the workflow installs any tools."""
    root = Path(__file__).resolve().parents[1]
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    extras = config["project"]["optional-dependencies"]
    tox = config["tool"]["tox"]
    groups = [config["dependency-groups"]["ci-bootstrap"]]
    groups.extend(extras.values())
    pins = tool_pins(groups)
    for name in ("pip", "tox", "build", "ruff", "pylint", "mypy", "pyright"):
        if name not in pins:
            sys.exit(f"Missing exact pin for {name}")
    if tox["min_version"] != pins["tox"]:
        sys.exit("Tox minimum differs from the development pin")
    for section in (tox["env"]["build"], tox.get("env_pkg_base", {})):
        for spec in section.get("deps", []):
            name = re.split(r"[=<>!~]", spec)[0]
            if name in {"build", "twine"} and spec != f"{name}=={pins[name]}":
                sys.exit(f"Tox build dependency differs for {name}")
    forced = os.getenv("PYRIGHT_PYTHON_FORCE_VERSION")
    if forced and forced != pins["pyright"]:
        sys.exit("CI Pyright override differs from the project pin")

    hooks = (root / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    revs = re.findall(
        r"(?m)^\s*-\s+repo:\s+https://github\.com/astral-sh/ruff-pre-commit\s*\n"
        r"\s*rev:\s+['\"]?v([\d.]+)['\"]?\s*$",
        hooks,
    )
    if revs != [pins["ruff"]]:
        sys.exit("Check the Ruff hook revision against the lint pin")
    for name in ("pip", "tox", "build"):
        print(f"{name}=={pins[name]}")


if __name__ == "__main__":
    main()
