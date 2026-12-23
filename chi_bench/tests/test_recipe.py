from pathlib import Path

import pytest

from chi_prior_auth.agent import PolicyLibrary
from chi_prior_auth.data import make_splits
from chi_prior_auth.judge import Workspace
from chi_prior_auth.scoring import to_case_score


def test_splits_are_fixed_15_train_10_test() -> None:
    ids = [f"pa_t{number:03d}" for number in range(25)]
    splits = make_splits(ids)
    assert (len(splits["train"]), len(splits["test"])) == (15, 10)
    assert splits == make_splits(list(reversed(ids)))


def test_file_tools_stay_inside_their_directory(tmp_path: Path) -> None:
    (tmp_path / "policy.md").write_text("Criteria: IOP above target\n")
    assert "policy.md:1:" in PolicyLibrary(tmp_path).call("handbook__grep", {"pattern": "iop"})
    with pytest.raises(ValueError):
        PolicyLibrary(tmp_path).call("handbook__read_file", {"name": "../secret.md"})
    with pytest.raises(ValueError):
        Workspace(tmp_path).call("Read", {"file_path": "../secret.md"})


def test_case_score_keeps_applicable_checks_and_judge_explanations() -> None:
    scorecard = {
        "checks": {"final_status": True, "judge.lmn": False, "payer_routing": "not_applicable"},
        "fractional_reward": 0.5,
        "binary_reward": 0.0,
    }
    score = to_case_score(
        scorecard, {"lmn": {"explanation": "No chart citation."}}, {"final_status": ("closed", "closed")}
    )
    assert score.objective == 0.0
    assert score.field_scores["fractional_reward"] == 0.5
    assert [(check.name, check.verdict, check.expected, check.message) for check in score.checks] == [
        ("final_status", "pass", "closed", None),
        ("judge.lmn", "fail", None, "No chart citation."),
    ]
