"""The gated objective (harness-adapters experiment): doing nothing and over-mutating both score 0."""

import asyncio
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


RECIPE_DIR = Path(__file__).parent.parent


def _gated():
    sys.path.insert(0, str(RECIPE_DIR / ".beaker"))
    return importlib.import_module("gated_integration")


REQUIREMENTS = {
    "abc_1": [
        {"requirement": "assert answers match.", "label": "no_op_fail"},
        {"requirement": "assert no model changes.", "label": "no_op_pass"},
    ],
    "abc_2": [
        {"requirement": "assert playlist created.", "label": "no_op_fail"},
        {"requirement": "assert songs added.", "label": "no_op_fail"},
    ],
}


def _score(outcomes: dict) -> SimpleNamespace:
    case = SimpleNamespace(
        id="abc",
        input={"tasks": [{"task_id": t, "instruction": "x"} for t in REQUIREMENTS]},
        expected=REQUIREMENTS,
    )
    result = SimpleNamespace(output={"tasks": outcomes})
    return asyncio.run(_gated().score_case(case=case, result=result, case_files_dir=Path(".")))


def _outcome(task_id: str, passed: set[str]) -> dict:
    reqs = REQUIREMENTS[task_id]
    return {
        "success": all(r["requirement"] in passed for r in reqs),
        "passes": [{"requirement": r["requirement"], "label": r["label"]} for r in reqs if r["requirement"] in passed],
        "failures": [
            {"requirement": r["requirement"], "label": r["label"]} for r in reqs if r["requirement"] not in passed
        ],
    }


def test_gated_partial() -> None:
    gated = _gated()
    assert gated.gated_partial([], ["no_op_fail", "no_op_pass"]) == 0.0
    assert gated.gated_partial(["no_op_pass"], ["no_op_fail", "no_op_pass"]) == 0.0  # did nothing
    assert gated.gated_partial(["no_op_fail"], ["no_op_fail", "no_op_pass"]) == 0.0  # target met, guardrail broken
    assert gated.gated_partial(["no_op_fail", "no_op_pass"], ["no_op_fail", "no_op_pass"]) == 1.0
    assert gated.gated_partial(["no_op_fail"], ["no_op_fail", "no_op_fail"]) == 0.5  # no guardrails: progress only
    with pytest.raises(ValueError):
        gated.gated_partial([], ["no_op_pass"])


def test_scenario_objective_is_mean_task_reward() -> None:
    all_pass = _score({
        "abc_1": _outcome("abc_1", {"assert answers match.", "assert no model changes."}),
        "abc_2": _outcome("abc_2", {"assert playlist created.", "assert songs added."}),
    })  # fmt: skip
    assert all_pass.objective == 1.0
    assert all_pass.field_scores["scenario_goal_completion"] == 1.0
    mixed = _score({
        "abc_1": _outcome("abc_1", {"assert no model changes."}),  # did nothing: 0
        "abc_2": _outcome("abc_2", {"assert playlist created."}),  # half the targets: 0.8 * 0.5
    })  # fmt: skip
    assert mixed.objective == pytest.approx((0.0 + 0.4) / 2)
    assert mixed.field_scores["task_goal_completion"] == 0.0
    assert len(mixed.checks) == 4
