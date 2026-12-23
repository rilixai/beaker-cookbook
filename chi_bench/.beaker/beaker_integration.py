"""Optimize a CHI-Bench prior-auth provider agent; the model, simulator and verifier stay fixed.

Editable: ``prompts/system.md`` and the agent loop. The upstream rubric judge runs on Beaker's scoring model.
"""

from __future__ import annotations

import asyncio
import shutil
import tempfile
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import openai
from beaker import (
    Case,
    CaseFile,
    CaseResult,
    CaseScore,
    Integration,
    JsonValue,
    RetryableCaseError,
    RolloutRuntime,
    RunSetup,
    SetupRuntime,
    inference_target,
    repository,
    scoring_inference_target,
)

from chi_prior_auth import scoring
from chi_prior_auth.agent import run_agent
from chi_prior_auth.data import Row, TaskRef, task_dir
from chi_prior_auth.model_session import ChatSession, ModelSession, ResponsesSession
from chi_prior_auth.world import open_world


DEFAULT_MODEL = "gpt-6-luna"
DEFAULT_REASONING_EFFORT = "medium"
LOCAL_JUDGE_MODEL = "gpt-6.1-terra"
SYSTEM_PROMPT_FILE = Path("prompts/system.md")
AGENT_FILE = Path("src/chi_prior_auth/agent.py")


class Setup(RunSetup[Row]):
    row_model = Row

    async def load_cases(self, row: Row, *, runtime: SetupRuntime) -> AsyncIterator[Case]:
        # The agent reads these policies in place of the handbook; expectations and rubrics stay hidden.
        policies = sorted((task_dir(row.input.task_id) / "fixtures" / "judge" / "policies").glob("*.md"))
        files_dir = runtime.case_files_dir(row.id)
        files_dir.mkdir(parents=True, exist_ok=True)
        for policy in policies:
            shutil.copy2(policy, files_dir / policy.name)
        yield Case(
            id=row.id,
            input=row.input.model_dump(),
            expected={},
            files=tuple(CaseFile(policy.name, files_dir / policy.name) for policy in policies),
        )


def _is_retryable(error: Exception) -> bool:
    return isinstance(error, openai.APIConnectionError) or (
        isinstance(error, openai.APIStatusError) and (error.status_code == 429 or 500 <= error.status_code < 600)
    )


async def run_case(*, case_input: JsonValue, runtime: RolloutRuntime[Any]) -> CaseResult:
    ref = TaskRef.model_validate(case_input)
    task = task_dir(ref.task_id)
    # Repository candidates execute with source_dir as their working directory.
    system_prompt = (Path.cwd() / SYSTEM_PROMPT_FILE).read_text(encoding="utf-8")
    session: ModelSession
    if runtime.model:
        target = inference_target(runtime)
        client = openai.AsyncOpenAI(api_key=target.api_key, base_url=target.base_url, max_retries=2, timeout=300)
        session = ChatSession(client, target.model)
    else:
        # Hosted runs route this through Beaker's provider proxy; locally it uses OPENAI_API_KEY.
        client = openai.AsyncOpenAI(max_retries=2, timeout=300)
        session = ResponsesSession(client, DEFAULT_MODEL, DEFAULT_REASONING_EFFORT)
    context: dict[str, JsonValue] = {"task_id": ref.task_id, "error": None}
    with runtime.trace.stage("chi_bench.run_task", inputs=ref.model_dump()) as stage:
        with tempfile.TemporaryDirectory(prefix="chi-bench-") as runtime_dir:
            async with client, open_world(task, Path(runtime_dir)) as world:
                try:
                    transcript = await run_agent(
                        session=session,
                        system_prompt=system_prompt,
                        instruction=(task / "instruction.md").read_text(encoding="utf-8"),
                        tool_reference=(task / "tool_reference.md").read_text(encoding="utf-8"),
                        # The copied policies, not the task folder, whose siblings hold the answers.
                        policies_dir=runtime.case_files_dir,
                        world=world,
                    )
                except Exception as error:
                    message = f"{type(error).__name__}: {error}"
                    stage.output({"error": message})
                    if _is_retryable(error):
                        raise RetryableCaseError(message) from error
                    return CaseResult(
                        output={"error": message}, output_kind="record", context={**context, "error": message}
                    )
                exported = world.export_state()
        output: dict[str, JsonValue] = {
            "final_message": transcript.final_message,
            "stop_reason": transcript.stop_reason,
            "turns": transcript.turns,
            "tool_calls": list(transcript.tool_calls),
        }
        stage.output(output)
    return CaseResult(output=output, output_kind="record", context={**context, "exported": exported})


async def score_case(*, case: Case, result: CaseResult, case_files_dir: Path) -> CaseScore:
    del case_files_dir
    ref = TaskRef.model_validate(case.input)
    context = result.context
    if not context:
        # Beaker drops context when a result is over its size limit; that is not a failed case.
        raise RuntimeError("CaseResult.context is empty (dropped for size?); the world state cannot be scored")
    if context.get("error"):
        return scoring.error_score(str(context["error"]))
    exported = context["exported"]
    if not isinstance(exported, dict):
        raise RuntimeError("CaseResult.context has no exported world state")
    target = scoring_inference_target()
    if target is None:
        client, model = openai.OpenAI(max_retries=4, timeout=300), LOCAL_JUDGE_MODEL
    else:
        client = openai.OpenAI(api_key=target.api_key, base_url=target.base_url, max_retries=4, timeout=300)
        model = target.model
    with client:
        return await asyncio.to_thread(
            scoring.verify,
            task_dir=task_dir(ref.task_id),
            exported=exported,
            client=client,
            model=model,
            reasoning_effort=None,
        )


integration = Integration(
    targets=repository(paths=(str(SYSTEM_PROMPT_FILE), str(AGENT_FILE))),
    run_setup=Setup,
    run_case=run_case,
    score_case=score_case,
)
