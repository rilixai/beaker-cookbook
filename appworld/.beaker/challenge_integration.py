"""Frozen AppWorld test_challenge evaluation. Never expose task prompts or grading reports."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import cache
from pathlib import Path

from appworld_setup import prepare_appworld
from appworld_subprocess import run_isolated_case
from beaker import Case, CaseResult, CaseScore, Integration, RepositoryRunSetupResult, RunSetup
from beaker_integration import integration as standard
from pydantic import BaseModel, Field


SCENARIOS = 139


class Row(BaseModel):
    # The manifest contains only an ordinal in the pinned split.
    scenario: int = Field(ge=0, lt=SCENARIOS, strict=True)


@cache
def challenge_groups() -> tuple[tuple[str, ...], ...]:
    split = prepare_appworld() / "data" / "datasets" / "test_challenge.txt"
    groups: dict[str, list[str]] = {}
    for task in split.read_text().splitlines():
        groups.setdefault(task.split("_")[0], []).append(task)
    if len(groups) != SCENARIOS or any(len(tasks) != 3 or len(set(tasks)) != 3 for tasks in groups.values()):
        raise ValueError("Unexpected AppWorld Challenge split")
    return tuple(tuple(tasks) for tasks in groups.values())


class ChallengeSetup(RunSetup[Row]):
    row_model = Row

    @asynccontextmanager
    async def prepare_run(self, *, runtime):
        counts = runtime.dataset.split_row_counts
        if counts.get("test") != SCENARIOS or counts.get("train", 0):
            raise ValueError("AppWorld Challenge requires the full test-only split")
        challenge_groups()
        yield {"repository": RepositoryRunSetupResult()}

    async def load_cases(self, row: Row, *, runtime) -> AsyncIterator[Case]:
        yield Case(id=f"challenge-{row.scenario:03}", input=row.model_dump())


async def run_case(*, case_input, runtime) -> CaseResult:
    # Resolve the private task IDs inside the worker. Retain only counts for the scorer.
    ids = challenge_groups()[case_input["scenario"]]
    result = await run_isolated_case(
        case_input={"tasks": [{"task_id": task} for task in ids]}, runtime=runtime, include_evidence=False
    )
    outcomes = result.output["tasks"]
    if set(outcomes) != set(ids):
        raise ValueError("Missing AppWorld Challenge variant")
    passed = sum(bool(outcomes[task]["success"]) for task in ids)
    return CaseResult(output=None, output_kind="none", context={"passed": passed})


async def score_case(*, case: Case, result: CaseResult, case_files_dir: Path) -> CaseScore:
    passed = result.context["passed"]
    success = float(passed == 3)
    return CaseScore(
        objective=success,
        field_scores={"scenario_goal_completion": success, "task_goal_completion": passed / 3},
    )


integration = Integration(targets=standard.targets, run_setup=ChallengeSetup, run_case=run_case, score_case=score_case)
