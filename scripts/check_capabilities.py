"""Discover supported extension points from source; never import optional engines."""

import ast
import hashlib
import json
import re
from collections.abc import Iterator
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
    points.update(rust_signatures(source, path))
    return points


def rust_signatures(source: str, path: str) -> dict[str, str]:
    """Fingerprint guarded method signatures, including PyO3 argument defaults."""
    signatures = {}
    blocks = list(
        re.finditer(
            r"^impl(?:<[^\n]*?>)?\s+(Search|Node|EvaluationBatch|RandomStream|RandomStreams)"
            r"(?:<[^{]*?>)?\s*\{(.*?)^\}",
            source,
            re.M | re.S,
        )
    )
    if path.startswith("bindings/python/"):
        blocks.extend(
            re.finditer(
                r"#\[pymethods\]\s*impl (\w+)\s*\{(.*?)^\}", source, re.M | re.S
            )
        )
    visibility = "" if path.startswith("bindings/python/") else "pub "
    for block in blocks:
        owner, body = block.groups()
        for match in re.finditer(
            rf"((?:^    #\[[^\n]*\]\n)*^    {visibility}fn (\w+)[^{{]*?)\{{", body, re.M
        ):
            declaration, name = match.groups()
            normalized = " ".join(declaration.split())
            signatures[f"{path}:{owner}.{name}"] = hashlib.sha256(
                normalized.encode()
            ).hexdigest()
    return signatures


def python_signatures(source: str, path: str) -> dict[str, str]:
    """Bind parameters, defaults, annotations, generics and decorators to decisions."""
    points = python_points(source, path)
    signatures = {}
    for node in ast.parse(source).body:
        functions = (
            [("factory", node)]
            if isinstance(node, ast.FunctionDef)
            else (
                [
                    (node.name, child)
                    for child in node.body
                    if isinstance(child, ast.FunctionDef)
                ]
                if isinstance(node, ast.ClassDef)
                else []
            )
        )
        for owner, function in functions:
            key = f"{path}:{owner}.{function.name}"
            if key not in points:
                continue
            declaration = [
                function.args,
                function.returns,
                *function.type_params,
                *function.decorator_list,
            ]
            normalized = repr(
                [ast.dump(item) if item is not None else None for item in declaration]
            )
            signatures[key] = hashlib.sha256(normalized.encode()).hexdigest()
    return signatures


def source_files(root: Path) -> Iterator[tuple[Path, str]]:
    """Select the same source boundaries for membership and signature discovery."""
    for directory in ("src/anemone", "rust/src", "bindings/python/src"):
        extension = "*.py" if directory == "src/anemone" else "*.rs"
        for path in sorted((root / directory).rglob(extension)):
            relative = path.relative_to(root).as_posix()
            if not (
                path.suffix == ".py" and set(Path(relative).parts[2:-1]) & EXCLUDED
            ):
                yield path, relative


def discover(root: Path = ROOT) -> set[str]:
    """Scan new modules too, so declarations cannot hide outside a handwritten list."""
    points = set()
    for path, relative in source_files(root):
        reader = python_points if path.suffix == ".py" else rust_points
        points.update(reader(path.read_text(), relative))
    return points


def discover_signatures(root: Path = ROOT) -> dict[str, str]:
    """Require review for a changed parameter of an existing capability."""
    signatures = {}
    for path, relative in source_files(root):
        reader = python_signatures if path.suffix == ".py" else rust_signatures
        signatures.update(reader(path.read_text(), relative))
    return signatures


def check(inventory: dict, points: set[str], signatures: dict | None = None) -> None:
    """Demand explicit support decisions, including removals and one-sided limits."""
    capabilities = {row["id"]: row for row in inventory["capabilities"]}
    assert len(capabilities) == len(inventory["capabilities"]), "duplicate capability"
    declared = inventory["discovery"]
    assert points == declared.keys(), (
        f"Support decision required: added={sorted(points - declared.keys())}; "
        f"removed={sorted(declared.keys() - points)}"
    )
    assert set(declared.values()) <= capabilities.keys(), "unknown capability mapping"
    actual = discover_signatures() if signatures is None else signatures
    assert actual.keys() <= points, "unmapped signature"
    changed = sorted(
        key
        for key in actual.keys() | inventory["signatures"].keys()
        if actual.get(key) != inventory["signatures"].get(key)
    )
    assert not changed, f"Signature support decision required: {changed}"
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
