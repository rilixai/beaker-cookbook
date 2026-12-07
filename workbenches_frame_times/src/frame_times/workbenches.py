"""Compare the two published instruction versions using one Beaker document target."""

import asyncio
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path

from beaker import (
    Case,
    DocumentRunSetupResult,
    Integration,
    RunSetup,
    TargetDocument,
    documents,
)
from pydantic import BaseModel

from frame_times.check_runner import run_check
from frame_times.import_evals import read_case, support_files

BASELINE = "baseline"
VERSION_ENV = {"baseline": "WB_BASELINE_VERSION_ID", "candidate": "WB_CANDIDATE_VERSION_ID"}


def _client():
    try:
        from beaker.sdk.workbenches import WorkbenchesClient  # type: ignore[import-not-found]
    except ModuleNotFoundError as error:
        if error.name != "beaker.sdk.workbenches":
            raise
        raise RuntimeError(
            "This integration needs a Beaker SDK build that includes beaker.sdk.workbenches."
        ) from error
    return WorkbenchesClient(os.environ["WORKBENCHES_API_KEY"])


class Row(BaseModel):
    id: str
    input: dict
    expected: dict


class Setup(RunSetup[Row]):
    row_model = Row

    @asynccontextmanager
    async def prepare_run(self, *, runtime):
        selector = TargetDocument(
            source_id="release",
            group="workbench",
            name="version.txt",
            content=BASELINE + "\n",
        )
        yield {"documents": DocumentRunSetupResult(target_documents=(selector,))}

    async def load_cases(self, row, *, runtime):
        yield Case(id=row.id, input=row.input, expected=row.expected)


@asynccontextmanager
async def open_candidate(*, targets_dir, scratch_dir):
    release = (targets_dir / "workbench" / "version.txt").read_text().strip()
    if release not in VERSION_ENV:
        raise ValueError("version.txt must contain baseline or candidate")
    yield (release, os.environ[VERSION_ENV[release]])


async def run_case(*, case_input, runtime):
    _, version_id = runtime.candidate
    run = await _client().run_case(
        version_id=version_id,
        task=case_input["task"],
        max_minutes=case_input["max_minutes"],
        trace=runtime.trace,
    )
    return run.case_result()


def pinned_policy(case_id: str, expected: dict) -> dict:
    if not re.fullmatch(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*", case_id):
        raise ValueError("Invalid case ID")
    source = Path(__file__).resolve()
    suite = source.parent / "_evals"  # Built wheel
    if not suite.is_dir():
        suite = source.parents[2] / "evals"  # Editable checkout
    paths = [p for split in ("train", "holdout") if (p := suite / split / case_id).is_dir()]
    if len(paths) != 1:
        raise ValueError(f"Expected a single packaged check for {case_id}")
    row, policy = read_case(paths[0], support_files(suite / "check-files"))
    if row["expected"] != expected:
        raise ValueError(f"Packaged check differs from the dataset pin for {case_id}")
    return policy


def workbench_integration() -> Integration:
    async def score_case(*, case, result, case_files_dir):
        artifacts = await _client().fetch_outbox(result.context["wb_run_id"])
        policy = pinned_policy(case.id, case.expected)
        return await asyncio.to_thread(run_check, policy, artifacts)

    return Integration(
        targets=documents(groups=("workbench",)),
        run_setup=Setup,
        open_candidate=open_candidate,
        run_case=run_case,
        score_case=score_case,
    )
