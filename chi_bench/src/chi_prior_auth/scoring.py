"""Score an exported world with the upstream verifier and the scoring-model judge."""

from __future__ import annotations

import shutil
import threading
from pathlib import Path
from typing import Any
from unittest.mock import patch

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
        # WorkspaceJudge reads its vote count from the environment and aggregates each rubric.
        with patch.dict("os.environ", {"CHI_BENCH_JUDGE_NUM_VOTES": "3"}):
            result = verify_task(exported=exported, expectations=expectations, judge=judge)
    scorecard = result.scorecard
    if scorecard["scoring_status"] != "valid":
        reason = result.rubric.get("judge_unavailable_reason")
        raise RuntimeError(f"Verifier could not score {scorecard['invalid_checks']}: {reason}")
    verdicts: dict[str, Any] = {}
    for vote in judge.votes:
        for rubric_id, verdict in vote.items():
            if isinstance(verdict, dict) and verdict.get("pass") is scorecard["checks"].get(f"judge.{rubric_id}"):
                verdicts.setdefault(rubric_id, verdict)
    return to_case_score(scorecard, verdicts, compared_values(exported, expectations))


def compared_values(exported: dict[str, Any], expectations: dict[str, Any]) -> dict[str, tuple[Any, Any]]:
    """Accepted and actual values behind upstream's rule checks, which report only pass or fail."""
    from chi_bench.verifier.stages._provider_actions import (
        expected_provider_final_action,
        expected_provider_terminal_status,
    )
    from chi_bench.verifier.stages._provider_new_referral_targets import resolve_provider_new_referral_targets

    target = resolve_provider_new_referral_targets(exported, expectations)
    request, case = target.service_request or {}, target.case or {}
    accepted = expectations.get("expected_service_request") or {}
    pre_submission = expectations.get("expected_provider_pre_submission") or {}
    case_id = case.get("id")
    determinations = [row for row in exported.get("provider_determinations", []) if row.get("case_id") == case_id]
    documents = [row for row in exported.get("target_documents", []) if row.get("case_id") == case_id]
    return {
        "new_referral.procedure_code": (accepted.get("acceptable_procedure_codes"), request.get("procedure_code")),
        "new_referral.required_diagnosis_codes": (
            accepted.get("required_diagnosis_codes"),
            request.get("diagnosis_codes"),
        ),
        "new_referral.service_type": (accepted.get("acceptable_service_types"), request.get("service_type")),
        "new_referral.site_of_service": (accepted.get("acceptable_sites_of_service"), request.get("site_of_service")),
        "new_referral.case_status": (expected_provider_terminal_status(expectations), case.get("status")),
        "provider_pre_submission.final_action": (
            expected_provider_final_action(expectations),
            determinations[-1].get("final_action") if determinations else None,
        ),
        "provider_pre_submission.required_documents_present": (
            pre_submission.get("required_document_kinds"),
            sorted({str(document.get("kind")) for document in documents}),
        ),
    }


def to_case_score(
    scorecard: dict[str, Any], verdicts: dict[str, Any], values: dict[str, tuple[Any, Any]]
) -> CaseScore:
    """Objective is upstream's all-checks-pass reward, the leaderboard metric; partial credit is reported beside it."""
    checks = tuple(
        Check(
            name=name,
            verdict="pass" if status is True else "fail",
            expected=values.get(name, (None, None))[0],
            predicted=values.get(name, (None, None))[1],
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
