"""Test recipe: each case fetches a host off the run's allowlist, so its blocked-host error must name it."""

from __future__ import annotations

import urllib.request
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from beaker import Case, CaseResult, CaseScore, Integration, JsonValue, RolloutRuntime, RunSetup, SetupRuntime, repository

BLOCKED_URL = "https://example.org/"


class Row(BaseModel):
    id: str


class Setup(RunSetup[Row]):
    row_model = Row

    async def load_cases(self, row: Row, *, runtime: SetupRuntime) -> AsyncIterator[Case]:
        del runtime
        yield Case(id=row.id, input={}, expected={})


async def run_case(*, case_input: JsonValue, runtime: RolloutRuntime[Any]) -> CaseResult:
    del case_input, runtime
    with urllib.request.urlopen(BLOCKED_URL, timeout=10) as response:
        status = response.status
    return CaseResult(output={"status": status}, output_kind="record")


async def score_case(*, case: Case, result: CaseResult, case_files_dir: Path) -> CaseScore:
    del case, case_files_dir
    return CaseScore(objective=1.0, field_scores={"fetched": 1.0})


integration = Integration(
    targets=repository(paths=("prompts",)),
    run_setup=Setup,
    run_case=run_case,
    score_case=score_case,
)
