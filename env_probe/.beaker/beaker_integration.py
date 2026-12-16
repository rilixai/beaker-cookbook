"""Scores 1 only when the stored probe variable reaches the rollout and not the controller."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from beaker import Case, CaseResult, CaseScore, Integration, JsonValue, RolloutRuntime, RunSetup, SetupRuntime, repository


PROBE = "E2E_PROBE_SECRET"


class Row(BaseModel):
    id: str


class Setup(RunSetup[Row]):
    row_model = Row

    async def load_cases(self, row: Row, *, runtime: SetupRuntime) -> AsyncIterator[Case]:
        del runtime
        # load_cases runs in the controller sandbox.
        yield Case(id=row.id, input={"controller_saw_probe": PROBE in os.environ}, expected={})


async def run_case(*, case_input: JsonValue, runtime: RolloutRuntime[Any]) -> CaseResult:
    del runtime
    assert isinstance(case_input, dict)
    answer = (Path.cwd() / "prompts" / "answer.txt").read_text().strip()
    output = {
        "controller_saw_probe": case_input["controller_saw_probe"],
        "rollout_saw_probe": bool(os.environ.get(PROBE)),
        "answer": answer,
    }
    return CaseResult(output=output, output_kind="record")


async def score_case(*, case: Case, result: CaseResult, case_files_dir: Path) -> CaseScore:
    del case, case_files_dir
    output = result.output
    assert isinstance(output, dict)
    env_ok = output["rollout_saw_probe"] and not output["controller_saw_probe"]
    return CaseScore(
        objective=float(env_ok),
        field_scores={
            "rollout_saw_probe": float(output["rollout_saw_probe"]),
            "controller_saw_probe": float(output["controller_saw_probe"]),
        },
    )


integration = Integration(
    targets=repository(paths=("prompts",)),
    run_setup=Setup,
    run_case=run_case,
    score_case=score_case,
)
