"""Binary Task Goal Completion: one task per case, no partial credit."""

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from shutil import copyfile

from appworld_setup import prepare_appworld
from appworld_state import file_setup_source, starting_state
from beaker import Case, CaseFile, CaseScore, Integration, RepositoryRunSetupResult, RunSetup
from beaker_integration import TaskInput
from beaker_integration import integration as scenario_integration
from beaker_integration import run_case as run_tasks
from beaker_integration import score_case as score_tasks
from pydantic import BaseModel


class Row(BaseModel):
    id: str
    input: TaskInput
    expected: list[dict]


class Setup(RunSetup[Row]):
    row_model = Row

    @asynccontextmanager
    async def prepare_run(self, *, runtime):
        self.data = prepare_appworld() / "data"
        self.allowed_tasks = {
            task_id
            for split in ("train", "dev")
            for task_id in (self.data / f"datasets/{split}.txt").read_text().splitlines()
        }
        yield {"repository": RepositoryRunSetupResult()}

    async def load_cases(self, row: Row, *, runtime) -> AsyncIterator[Case]:
        if row.id != row.input.task_id or row.id not in self.allowed_tasks:
            raise ValueError("Each case must identify one official train/dev task")
        task_dir = self.data / "tasks" / row.id
        ground = task_dir / "ground_truth"
        specs = json.loads((task_dir / "specs.json").read_text())
        requirements = json.loads((ground / "test_data.json").read_text())
        if row.input.instruction != specs["instruction"] or row.expected != requirements:
            raise ValueError(f"Task {row.id} does not match the official instructions and requirements")
        directory = runtime.case_files_dir(row.id)
        state = starting_state(self.data, task_dir, specs)
        (directory / "starting-state.json").write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
        copyfile(ground / "evaluation.py", directory / "evaluation.py")
        copyfile(ground / "test_data.json", directory / "test_data.json")
        files = tuple(
            CaseFile(name, directory / name) for name in ("starting-state.json", "evaluation.py", "test_data.json")
        )
        if source := file_setup_source(ground, state):
            setup_file = directory / "file-task-setup.py"
            setup_file.write_text(source, encoding="utf-8")
            files += (CaseFile(setup_file.name, setup_file),)
        # The controller and audit can read the label without adding it to rollout input files.
        answer = json.loads((ground / "answer.json").read_text())
        yield Case(
            id=row.id,
            input=row.input.model_dump(),
            expected=row.expected,
            files=files,
            metadata={"official_answer": answer},
        )


async def run_case(*, case_input, runtime):
    return await run_tasks(case_input={"tasks": [case_input]}, runtime=runtime)


async def score_case(*, case, result, case_files_dir):
    grouped_case = Case(id=case.id, input={"tasks": [case.input]}, expected={case.id: case.expected})
    score = await score_tasks(case=grouped_case, result=result, case_files_dir=case_files_dir)
    tgc = score.field_scores["task_goal_completion"]
    return CaseScore(objective=tgc, field_scores={"task_goal_completion": tgc}, checks=score.checks)


integration = Integration(
    targets=scenario_integration.targets,
    run_setup=Setup,
    run_case=run_case,
    score_case=score_case,
)
