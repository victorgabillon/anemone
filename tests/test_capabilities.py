"""The owner inventory must follow the actual extension surfaces, not itself."""

import copy
import json
import runpy
from pathlib import Path

import pytest

# The ordinary installed-package lane runs a script with importlib collection;
# repository scripts are deliberately not installed as a Python runtime package.
_guard = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts/check_capabilities.py")
)
INVENTORY = _guard["INVENTORY"]
check = _guard["check"]
discover = _guard["discover"]
python_points = _guard["python_points"]
rust_points = _guard["rust_points"]
python_signatures = _guard["python_signatures"]
rust_signatures = _guard["rust_signatures"]


@pytest.mark.parametrize("language", ["protocol", "factory", "native", "bridge"])
def test_existing_parameter_change_requires_support_decision(language: str) -> None:
    """An existing method's new parameter is a capability change, not a new tag."""
    source, path, parser = {
        "protocol": (
            "class Hook(Protocol):\n    def apply(self): ...\n",
            "src/anemone/rollouts/new.py",
            python_signatures,
        ),
        "factory": (
            "def create_policy(self): ...\n",
            "src/anemone/rollouts/new.py",
            python_signatures,
        ),
        "native": (
            "impl<G: Game> Search<G> {\n    pub fn advance(&self) {}\n}\n",
            "rust/src/search/new.rs",
            rust_signatures,
        ),
        "bridge": (
            "#[pymethods]\nimpl MorpionSearch {\n    fn advance(&self) {}\n}\n",
            "bindings/python/src/lib.rs",
            rust_signatures,
        ),
    }[language]
    before = parser(source, path)
    after = parser(source.replace("self)", "self, option: bool)"), path)
    assert before.keys() == after.keys() and before != after
    data = json.loads(INVENTORY.read_text())
    data["discovery"] = dict.fromkeys(before, "search")
    data["signatures"] = before
    with pytest.raises(AssertionError, match="Signature support decision required"):
        check(data, set(before), after)


def test_capability_inventory() -> None:
    """Every discovered choice requires a maintained support decision."""
    check(json.loads(INVENTORY.read_text()), discover())


@pytest.mark.parametrize(
    "language",
    [
        "python-enum",
        "python-protocol",
        "factory",
        "rust-enum",
        "native-method",
        "bridge",
    ],
)
def test_discovery_rejects_new_extension(language: str) -> None:
    """New choices are discovered independently of the handwritten inventory."""
    samples = {
        "python-enum": python_points(
            "class NewPolicy(StrEnum):\n    NEW = 'new'\n",
            "src/anemone/rollouts/new.py",
        ),
        "python-protocol": python_points(
            "class NewHook(Protocol):\n    def apply(self): ...\n",
            "src/anemone/rollouts/new.py",
        ),
        "rust-enum": rust_points(
            "pub enum NewPolicy {\n    New,\n}\n", "rust/src/new.rs"
        ),
        "factory": python_points(
            "def create_new_policy(): ...\n", "src/anemone/rollouts/new.py"
        ),
        "native-method": rust_points(
            "impl<G: Game> Search<G> {\n    pub fn new_operation() {}\n}\n",
            "rust/src/search/new.rs",
        ),
        "bridge": rust_points(
            "#[pymethods]\nimpl MorpionSearch {\n    fn new_operation() {}\n}\n",
            "bindings/python/src/lib.rs",
        ),
    }
    assert samples[language]
    with pytest.raises(AssertionError, match="Support decision required"):
        check(json.loads(INVENTORY.read_text()), discover() | samples[language])


def test_one_sided_feature_requires_limits_and_follow_up() -> None:
    """Deleting the reason for a supported asymmetry cannot pass the guard."""
    data = copy.deepcopy(json.loads(INVENTORY.read_text()))
    data["capabilities"][0]["follow_up"] = ""
    with pytest.raises(AssertionError, match="missing follow_up"):
        check(data, discover())
