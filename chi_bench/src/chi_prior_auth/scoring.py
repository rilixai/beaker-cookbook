"""Score an exported world with the upstream verifier and the scoring-model judge."""

from __future__ import annotations

import shutil
import threading
from pathlib import Path
from typing import Any

from beaker import CaseScore, Check
from openai import OpenAI

from chi_prior_auth.judge import ScoringModelJudge


# Upstream writes every judge workspace to this fixed path, so scoring runs one case at a time.
JUDGE_WORKSPACE_ROOT = Path("/tmp/judge_workspace")
_judge_workspace_lock = threading.Lock()


def verify(
    *, task_dir: Path, exported: dict[str, Any], client: OpenAI, model: str, reasoning_effort: str | None
) -> CaseScore:
    from chi_bench.verifier.task_runtime import load_expectations, verify_task

    judge = ScoringModelJudge(client, model, reasoning_effort, task_dir / "fixtures" / "judge" / "policies")
    expectations = load_expectations(task_dir / "fixtures" / "expectations.json")
    with _judge_workspace_lock:
        shutil.rmtree(JUDGE_WORKSPACE_ROOT, ignore_errors=True)
        result = verify_task(exported=exported, expectations=expectations, judge=judge)
    scorecard = result.scorecard
    if scorecard["scoring_status"] != "valid":
        reason = result.rubric.get("judge_unavailable_reason")
        raise RuntimeError(f"Verifier could not score {scorecard['invalid_checks']}: {reason}")
    return to_case_score(scorecard, judge.verdicts)


def to_case_score(scorecard: dict[str, Any], verdicts: dict[str, Any]) -> CaseScore:
    """Objective is upstream's all-checks-pass reward, the leaderboard metric; partial credit is reported beside it."""
    checks = tuple(
        Check(
            name=name,
            verdict="pass" if status is True else "fail",
            message=_judge_explanation(name, verdicts),
        )
        for name, status in scorecard["checks"].items()
        if status in (True, False)
    )
    return CaseScore(
        objective=float(scorecard["binary_reward"]),
        field_scores={
            "fractional_reward": float(scorecard["fractional_reward"]),
            "binary_reward": float(scorecard["binary_reward"]),
        },
        checks=checks,
    )


def _judge_explanation(check_name: str, verdicts: dict[str, Any]) -> str | None:
    verdict = verdicts.get(check_name.removeprefix("judge."))
    return verdict.get("explanation") if check_name.startswith("judge.") and isinstance(verdict, dict) else None


def error_score(message: str) -> CaseScore:
    return CaseScore(
        objective=0.0,
        field_scores={"fractional_reward": 0.0, "binary_reward": 0.0},
        checks=(Check(name="rollout", verdict="fail", message=message),),
    )
