"""Discover supported extension points from source; never import optional engines."""

import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = ROOT / "specs/capabilities.json"
# Tooling and private helper protocols are not scientific extension points.
EXCLUDED = {"debug", "profiling", "utils"}
PROTOCOL_AREAS = {
    "objectives",
    "rollouts",
    "checkpoints",
    "prepared_evaluator",
    "dynamics",
    "node_selector",
    "node_evaluation",
    "backup_policies",
    "training_export",
}
EXPORT_AREAS = {"objectives", "rollouts", "prepared_evaluator", "checkpoints"}


def python_points(source: str, path: str) -> set[str]:
    """Find choices, contracts, protocols, factories and public entry exports."""
    tree = ast.parse(source)
    area = Path(path).parts[2] if len(Path(path).parts) > 3 else ""
    points = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith(
            ("create_", "register_")
        ):
            points.add(f"{path}:factory.{node.name}")
        if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            bases = {ast.unparse(base).split("[")[0] for base in node.bases}
            if bases & {"Enum", "StrEnum", "IntEnum"}:
                for member in node.body:
                    targets = member.targets if isinstance(member, ast.Assign) else []
                    for target in targets:
                        if isinstance(target, ast.Name) and not target.id.startswith(
                            "_"
                        ):
                            points.add(f"{path}:{node.name}.{target.id}")
            elif "Protocol" in bases and area in PROTOCOL_AREAS:
                points.add(f"{path}:{node.name}")
                for member in node.body:
                    if isinstance(member, ast.FunctionDef):
                        points.add(f"{path}:{node.name}.{member.name}")
        if (
            isinstance(node, ast.TypeAlias)
            and isinstance(node.value, ast.Subscript)
            and ast.unparse(node.value.value) == "Literal"
        ):
            items = node.value.slice
            for item in items.elts if isinstance(items, ast.Tuple) else [items]:
                points.add(f"{path}:{node.name.id}={ast.unparse(item)}")
        if (
            isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "__all__"
                for target in node.targets
            )
            and (path == "src/anemone/__init__.py" or area in EXPORT_AREAS)
        ):
            for name in ast.literal_eval(node.value):
                points.add(f"{path}:export.{name}")
    return points


def rust_points(source: str, path: str) -> set[str]:
    """Discover native enum alternatives, core interfaces and exported PyO3 methods.

    Native source uses rustfmt's four-space variant indentation. Refuse an empty
    declaration instead of silently accepting a parser/formatting mismatch.
    """
    points = set()
    for match in re.finditer(r"^pub enum (\w+)[^{]*\{(.*?)^\}", source, re.M | re.S):
        name, body = match.groups()
        variants = re.findall(r"^    (\w+)\s*(?:[,({]|=)", body, re.M)
        assert variants, f"Unparsed Rust enum {path}:{name}"
        points.update(f"{path}:{name}.{variant}" for variant in variants)
    for match in re.finditer(
        r"^impl(?:<[^\n]*?>)?\s+(Search|Node|EvaluationBatch|RandomStream|RandomStreams)"
        r"(?:<[^{]*?>)?\s*\{(.*?)^\}",
        source,
        re.M | re.S,
    ):
        name, body = match.groups()
        points.update(
            f"{path}:{name}.{method}"
            for method in re.findall(r"^    pub fn (\w+)", body, re.M)
        )
    if path.startswith("bindings/python/"):
        for match in re.finditer(
            r"#\[pymethods\]\s*impl (\w+)\s*\{(.*?)^\}", source, re.M | re.S
        ):
            name, body = match.groups()
            points.update(
                f"{path}:{name}.{method}"
                for method in re.findall(r"^    fn (\w+)", body, re.M)
            )
    return points


def discover(root: Path = ROOT) -> set[str]:
    """Scan new modules too, so declarations cannot hide outside a handwritten list."""
    points = set()
    for path in sorted((root / "src/anemone").rglob("*.py")):
        relative = path.relative_to(root).as_posix()
        if not (set(Path(relative).parts[2:-1]) & EXCLUDED):
            points.update(python_points(path.read_text(), relative))
    for directory in ("rust/src", "bindings/python/src"):
        for path in sorted((root / directory).rglob("*.rs")):
            points.update(
                rust_points(path.read_text(), path.relative_to(root).as_posix())
            )
    return points


def check(inventory: dict, points: set[str]) -> None:
    """Demand explicit support decisions, including removals and one-sided limits."""
    capabilities = {row["id"]: row for row in inventory["capabilities"]}
    assert len(capabilities) == len(inventory["capabilities"]), "duplicate capability"
    declared = inventory["discovery"]
    assert points == declared.keys(), (
        f"Support decision required: added={sorted(points - declared.keys())}; "
        f"removed={sorted(declared.keys() - points)}"
    )
    assert set(declared.values()) <= capabilities.keys(), "unknown capability mapping"
    for row in capabilities.values():
        for field in (
            "owner",
            "python",
            "rust",
            "reason",
            "follow_up",
            "domain",
            "numerical",
            "evidence",
        ):
            assert row[field], f"{row['id']}: missing {field}"
            if field != "evidence":
                assert isinstance(row[field], str) and row[field].strip(), (
                    f"{row['id']}: empty {field}"
                )
        for evidence in row["evidence"]:
            assert (ROOT / evidence).is_file(), f"missing evidence: {evidence}"


if __name__ == "__main__":
    data = json.loads(INVENTORY.read_text())
    check(data, discover())
    print(
        f"Anemone: {len(data['capabilities'])} capabilities, {len(data['discovery'])} discovered extension points"
    )
