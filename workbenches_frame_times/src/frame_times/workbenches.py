"""Compare the two published instruction versions using one Beaker document target."""

import asyncio
import json
import os
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen
from uuid import uuid4

from beaker import (
    Case,
    CaseResult,
    DocumentRunSetupResult,
    Integration,
    RunSetup,
    TargetDocument,
    documents,
)
from pydantic import BaseModel

from frame_times.check_runner import relative_name, run_check
from frame_times.import_evals import read_case, support_files

BASELINE = "baseline"
VERSION_ENV = {"baseline": "WB_BASELINE_VERSION_ID", "candidate": "WB_CANDIDATE_VERSION_ID"}


def request(path, body=None):
    headers = {
        "Authorization": "Bearer " + os.environ["WORKBENCHES_API_KEY"],
        "User-Agent": "Beaker-FrameTimes/1.0",
        "Accept": "application/json",
    }
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    req = Request("https://api.workbenches.dev/v1/" + path, headers=headers, data=data)
    for attempt in range(3):
        try:
            with urlopen(req, timeout=30) as response:
                return response.read()
        except HTTPError as exc:
            if exc.code not in (429, 502, 503, 504) or attempt == 2:
                raise
            time.sleep(2**attempt)


async def api(path, body=None):
    return json.loads(await asyncio.to_thread(request, path, body))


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
    release, version_id = runtime.candidate
    with runtime.trace.stage("workbenches.run", inputs={"version": release}) as stage:
        response = await api(
            "runs",
            {
                "workbench": {"version_id": version_id},
                "task": case_input["task"],
                "idempotency_key": str(uuid4()),
                "max_minutes": case_input["max_minutes"],
            },
        )
        run = response.get("run", response)
        run_id = run["id"]
        if not re.fullmatch(r"wb_[A-Za-z0-9]+", run_id) or run["version_id"] != version_id:
            raise ValueError("Unexpected Workbenches run or version ID")
        cursor = 0
        while True:
            page = await api(f"runs/{run_id}/events?after={cursor}&limit=100")
            for event in page["events"]:
                if event["run_id"] != run_id or event["sequence"] != cursor + 1:
                    raise ValueError("Unexpected Workbenches event order")
                cursor = event["sequence"]
                kind = event["type"]
                with runtime.trace.stage("wb." + kind, inputs={"sequence": cursor}) as step:
                    step.output(event["data"])
                if kind in ("run.completed", "run.failed", "run.cancelled"):
                    evidence = {
                        "wb_run_id": run_id,
                        "version": release,
                        "version_id": version_id,
                        "terminal_event": kind,
                    }
                    stage.output(evidence)
                    return CaseResult(output=evidence, output_kind="record", context=evidence)
            if len(page["events"]) < 100:
                await asyncio.sleep(4)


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


def workbench_integration(*, outcome_files: dict[str, tuple[str, ...]]) -> Integration:
    """Bind each case to its returned paths. All scoring policy is in the imported eval suite."""

    async def score_case(*, case, result, case_files_dir):
        run_id = result.context["wb_run_id"]
        if not re.fullmatch(r"wb_[A-Za-z0-9]+", run_id):
            raise ValueError("Invalid Workbenches run ID")
        path = f"runs/{run_id}/outcome/files"
        listing = await api(path)
        if listing.get("warnings"):
            raise RuntimeError("Incomplete Workbenches file listing")
        available = {item["path"] for item in listing["files"]}
        artifacts = {}
        for name in outcome_files[case.id]:
            if name in available:
                encoded = quote(relative_name(name), safe="/")
                artifacts[name] = await asyncio.to_thread(request, f"{path}/{encoded}")
        policy = pinned_policy(case.id, case.expected)
        return await asyncio.to_thread(run_check, policy, artifacts)

    return Integration(
        targets=documents(groups=("workbench",)),
        run_setup=Setup,
        open_candidate=open_candidate,
        run_case=run_case,
        score_case=score_case,
    )
