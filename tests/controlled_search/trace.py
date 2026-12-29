"""Small typed-tape and first-divergence helpers extending the R4 vocabulary."""

import copy
import math
import re
from random import Random
from typing import Any


class DecisionTape(Random):
    """Replay R4 unit/below decisions; the caller owns the external input cursor."""

    def __init__(self, events: list[dict[str, Any]], cursor: int = 0) -> None:
        """Bind supplied logical decisions and an explicit caller-owned cursor."""
        super().__init__(0)
        self.events = events
        self.cursor = cursor

    def _take(self, kind: str, bound: int | None = None) -> Any:
        if self.cursor >= len(self.events):
            message = f"randomness: exhausted at decision {self.cursor}"
            raise AssertionError(message)
        event = self.events[self.cursor]
        if event["kind"] != kind or (bound is not None and event["bound"] != bound):
            message = (
                f"randomness: decision {self.cursor}: expected {event}, "
                f"observed kind={kind}, bound={bound}"
            )
            raise AssertionError(message)
        value = event["value"]
        valid = (
            type(value) is int and 0 <= value < bound
            if bound is not None
            else type(value) in (int, float) and math.isfinite(value) and 0 <= value < 1
        )
        if not valid:
            message = f"randomness: invalid decision {event}"
            raise AssertionError(message)
        self.cursor += 1
        return value

    def random(self) -> float:
        """Consume an explicitly supplied logical unit draw."""
        return self._take("unit")

    def _randbelow(self, n: int) -> int:
        # Preserve Random.sample/choice integer dispatch, as in R4.
        return self._take("below", n)


def first_difference(expected: Any, observed: Any, path: str = "trace") -> str | None:
    """Return the first structural/numerical divergence, never only final scores."""
    if type(expected) in (int, float) and type(observed) in (int, float):
        # Scores/depth scaling use binary64; integers remain exact identities.
        equal = (
            expected == observed
            if type(expected) is int or type(observed) is int
            else math.isfinite(expected)
            and math.isfinite(observed)
            and math.isclose(expected, observed, rel_tol=0, abs_tol=1e-12)
        )
        return None if equal else f"{path}: expected {expected}, observed {observed}"
    if type(expected) is not type(observed):
        return f"{path}: expected {expected!r}, observed {observed!r}"
    if isinstance(expected, dict):
        if expected.keys() != observed.keys():
            return (
                f"{path}: expected fields {list(expected)}, observed {list(observed)}"
            )
        for key, value in expected.items():
            result = first_difference(value, observed[key], f"{path}.{key}")
            if result:
                return result
    elif isinstance(expected, list):
        if len(expected) != len(observed):
            return f"{path}: expected {len(expected)} items, observed {len(observed)}"
        for index, (a, b) in enumerate(zip(expected, observed, strict=True)):
            result = first_difference(a, b, f"{path}[{index}]")
            if result:
                return result
    elif expected != observed:
        return f"{path}: expected {expected!r}, observed {observed!r}"
    return None


def divergence(expected: Any, observed: Any) -> str | None:
    """Describe the first mismatch with its case, step and selected parent geometry."""
    error = first_difference(expected, observed)
    if error is None:
        return None
    category = "topology/ordering"
    for fields, label in [
        (("certainty", "complete"), "evidence"),
        (("draws",), "randomness"),
        (("predictions",), "evaluation ordering"),
        (("population", "selection", "allocations"), "selection/ordering"),
        (("direct", "tree", "effective", "score"), "values/propagation"),
        (("unique_pv", "optimal"), "PV/recommendation"),
    ]:
        if any(field in error for field in fields):
            category = label
            break
    match = re.search(r"cases\[(\d+)\].steps\[(\d+)\]", error)
    if match:
        case_index, step = map(int, match.groups())
        case = expected["cases"][case_index]
        parent = case["steps"][step]["selection"]["state"]
        return f"{category}: case {case['name']}, step {step + 1}, selected parent {parent}; {error}"
    return f"{category}: {error}"


def negative_controls(live: dict, restored: dict) -> list[str]:
    """Reject corrupt real observations even when the final root score is equal.

    Callers supply actual executions, including cold restoration. Keep only the
    observed fields needed by each witness; never manufacture a second search.
    """
    witnesses = []
    for kind, source, step in (
        ("decision", live, 0),
        ("input", live, 0),
        ("certainty", live, 0),
        ("restored-choice", restored, 1),
    ):
        row = source["steps"][step]
        expected = {
            "final_score": source["steps"][-1]["graph"]["nodes"][0]["effective"][
                "score"
            ],
            "cases": [
                {
                    "name": source["name"],
                    "steps": [None] * step
                    + [
                        {
                            "selection": row["selection"],
                            "predictions": row["predictions"][:1],
                            "certainty": row["graph"]["nodes"][0]["effective"][
                                "certainty"
                            ],
                            "choices": row["choices"][:1],
                        }
                    ],
                }
            ],
        }
        changed = copy.deepcopy(expected)
        target = changed["cases"][0]["steps"][step]
        if kind == "decision":
            target["selection"]["rank"] += 1
            field = ".selection.rank"
        elif kind == "input":
            target["predictions"][0][0][0] += 1
            field = ".predictions[0][0][0]"
        elif kind == "certainty":
            target["certainty"] = (
                "estimate" if target["certainty"] != "estimate" else "forced"
            )
            field = ".certainty"
        else:
            target["choices"][0]["action"][0] += 1
            field = ".choices[0].action[0]"
        assert changed["final_score"] == expected["final_score"]
        message = divergence(expected, changed)
        assert message is not None and f"steps[{step}]{field}" in message, message
        witnesses.append(f"{kind}: {message}")
    return witnesses
