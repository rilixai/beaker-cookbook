"""Beaker Integration for containerized Toolathlon tasks."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import sys
import tempfile
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from beaker import (
    Case,
    CaseFile,
    CaseResult,
    CaseScore,
    Check,
    Integration,
    JsonValue,
    RepositoryRunSetupResult,
    RetryableCaseError,
    RolloutRuntime,
    RunSetup,
    SetupRuntime,
    inference_target,
    repository,
)
from pydantic import BaseModel, Field
from toolathlon_diagnostics import DIRECTORY_ENV, TASK_ENV, capture, preprocess_error, tail
from toolathlon_harness import patch_paths
from toolathlon_native_trace import NativeTrace
from toolathlon_setup import (
    EXTERNAL_ACCOUNT_LOCAL_TOOLS,
    EXTERNAL_ACCOUNT_SERVERS,
    groundtruth_hashes,
    load_task_reference,
    prepare_toolathlon,
)

from toolathlon_baseline import UPSTREAM_REVISION


DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-6-luna"
DEFAULT_MAX_STEPS = 100
DEFAULT_TIMEOUT_SECONDS = 1800

_SUBPROCESS_SCRIPT = """
import json
import os
import pathlib
import sys

from toolathlon_baseline.prepare import native_path, prepared_source
from toolathlon_diagnostics import phase
from toolathlon_docker import run_containerized_agent

request = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
max_steps = int(request["max_steps"])
timeout = int(request["timeout"])
if max_steps < 1 or timeout < 1:
    raise ValueError("max_steps and timeout must be positive")
if not os.environ.get("TOOLATHLON_OPENAI_BASE_URL"):
    raise ValueError("Set TOOLATHLON_OPENAI_BASE_URL first")
cache = native_path(pathlib.Path(request["cache"]))
output = native_path(pathlib.Path(request["output"]))
with phase("verify pinned Toolathlon source"):
    source = prepared_source(cache)
model_params = pathlib.Path(request["model_params"]) if request.get("model_params") else None
summary = run_containerized_agent(
    cache=cache,
    source=source,
    output=output,
    task=request["task"],
    model=request["model"],
    max_steps=max_steps,
    timeout=timeout,
    model_params=model_params,
    system_prompt=pathlib.Path(request["system_prompt"]),
)
pathlib.Path(sys.argv[2]).write_text(json.dumps(summary), encoding="utf-8")
"""


class TaskInput(BaseModel):
    task: str = Field(min_length=1)
    instruction: str = Field(min_length=1)
    mcp_servers: list[str] = Field(min_length=1)
    local_tools: list[str] = Field(default_factory=list)
    initial_workspace_files: list[str] = Field(default_factory=list)


class TaskExpected(BaseModel):
    task: str = Field(min_length=1)
    upstream_revision: str = Field(min_length=1)
    evaluation_module: str = Field(min_length=1)
    groundtruth_hashes: dict[str, str] = Field(min_length=1)


class Row(BaseModel):
    id: str = Field(min_length=1)
    input: TaskInput
    expected: TaskExpected
    metadata: dict[str, JsonValue] = Field(default_factory=dict)


class Setup(RunSetup[Row]):
    row_model = Row

    @asynccontextmanager
    async def prepare_run(self, *, runtime: SetupRuntime):
        del runtime
        self.cache, self.source = prepare_toolathlon()
        patch_paths(Path(__file__).resolve().parents[1] / "harness/agent.patch.md")
        yield {"repository": RepositoryRunSetupResult()}

    async def load_cases(self, row: Row, *, runtime: SetupRuntime) -> AsyncIterator[Case]:
        if row.input.task != row.id or row.expected.task != row.id:
            raise ValueError(f"Mismatched Toolathlon task id: {row.id!r}")
        canonical = load_task_reference(self.source, row.id)
        if row.input.instruction != canonical["input"]["instruction"]:
            raise ValueError(f"Instruction mismatch for task {row.id!r}")
        if row.expected.model_dump() != canonical["expected"]:
            raise ValueError(f"Expected ground-truth specification mismatch for task {row.id!r}")
        needs_accounts = EXTERNAL_ACCOUNT_SERVERS.intersection(
            canonical["input"]["mcp_servers"]
        ) or EXTERNAL_ACCOUNT_LOCAL_TOOLS.intersection(canonical["input"]["local_tools"])
        if needs_accounts and not (
            os.environ.get("TOOLATHLON_CONFIG_JSON") or os.environ.get("TOOLATHLON_CONFIG_DIR")
        ):
            raise ValueError(
                f"Task {row.id} requires external-account configuration; "
                "set TOOLATHLON_CONFIG_JSON or TOOLATHLON_CONFIG_DIR before launching"
            )
        files: list[CaseFile] = []
        workspace = self.source / "tasks/finalpool" / row.id / "initial_workspace"
        staging = runtime.case_files_dir(row.id)
        for source_file in sorted(workspace.rglob("*")):
            if not source_file.is_file() or source_file.is_symlink():
                continue
            relative = source_file.relative_to(workspace)
            staged = staging / relative
            staged.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source_file, staged)
            files.append(CaseFile(relative.as_posix(), staged))
        yield Case(
            id=row.id,
            input=row.input.model_dump(),
            expected=row.expected.model_dump(),
            metadata={**row.metadata, "runner": "containerized"},
            files=tuple(files),
        )


def _resolve_model_target(runtime: RolloutRuntime[Any]) -> tuple[str, str, str, bool]:
    """Return (base_url, api_key, model_name, is_gateway) for a case rollout."""
    if runtime.model:
        target = inference_target(runtime)
        return target.base_url, target.api_key, target.model, True
    base_url = os.environ.get("TOOLATHLON_OPENAI_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL
    if "openrouter.ai" in base_url:
        api_key = os.environ.get("TOOLATHLON_OPENAI_API_KEY") or os.environ.get("OPENROUTER_API_KEY") or "fake-key"
    else:
        api_key = (
            os.environ.get("TOOLATHLON_OPENAI_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("OPENROUTER_API_KEY")
            or "fake-key"
        )
    model = os.environ.get("TOOLATHLON_MODEL") or DEFAULT_MODEL
    return base_url, api_key, model, False


async def _communicate(process: asyncio.subprocess.Process) -> None:
    """Bound the supervisor and reap its process group even on cancellation."""
    try:
        await asyncio.wait_for(process.wait(), timeout=DEFAULT_TIMEOUT_SECONDS + 1830)
    finally:
        alive = False
        try:
            os.killpg(process.pid, signal.SIGTERM)
            alive = True
        except ProcessLookupError:
            pass
        # Give tools a short opportunity to disconnect, then kill descendants
        # even if the supervisor has already exited or ignores SIGTERM.
        try:
            if alive:
                await asyncio.sleep(25)
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await process.wait()


def _has_model_turn(agent_status: Any, key_stats: Any, trajectory: dict[str, Any]) -> bool:
    # Upstream only finalizes agent_llm_requests after a successful Runner.run.
    # MaxTurnsExceeded can leave it at zero after many actual model/tool turns.
    if agent_status == "max_turns_reached":
        return True
    if isinstance(key_stats, Mapping) and int(key_stats.get("agent_llm_requests") or 0) > 0:
        return True
    return any(
        isinstance(message, Mapping) and message.get("role") in {"assistant", "tool"}
        for message in trajectory.get("messages", [])
    )


async def run_case(*, case_input: JsonValue, runtime: RolloutRuntime[Any]) -> CaseResult:
    payload = TaskInput.model_validate(case_input)
    task = payload.task
    cache, source = prepare_toolathlon()
    base_url, api_key, model_name, is_gateway = _resolve_model_target(runtime)
    env = os.environ.copy()
    env["TOOLATHLON_OPENAI_BASE_URL"] = base_url
    env["TOOLATHLON_OPENAI_API_KEY"] = api_key
    env[TASK_ENV] = task

    with (
        NativeTrace(runtime.trace) as telemetry,
        runtime.trace.stage(
            "toolathlon.run_task",
            inputs={"task": task, "model": model_name, "max_steps": DEFAULT_MAX_STEPS},
        ) as stage,
    ):
        with tempfile.TemporaryDirectory(prefix=f"beaker-toolathlon-case-{task}-") as temp_dir:
            root = Path(temp_dir)
            async with capture(runtime.trace, root, cache, env) as diagnostics:
                env[DIRECTORY_ENV] = str(diagnostics)
                output_dir = root / "run"
                telemetry.status_path = output_dir / "telemetry_status.json"
                request_path = root / "request.json"
                response_path = root / "response.json"

                request_payload: dict[str, Any] = {
                    "cache": str(cache),
                    "output": str(output_dir),
                    "task": task,
                    "model": model_name,
                    "max_steps": DEFAULT_MAX_STEPS,
                    "timeout": DEFAULT_TIMEOUT_SECONDS,
                    "system_prompt": str(Path(__file__).resolve().parents[1] / "prompts/agent_system_prompt.md"),
                }
                custom_params_file = os.environ.get("TOOLATHLON_MODEL_PARAMS_FILE")
                if custom_params_file and not is_gateway and Path(custom_params_file).is_file():
                    request_payload["model_params"] = custom_params_file
                else:
                    params_file = root / "gateway_model_params.json"
                    params_file.write_text(json.dumps({"tool_choice": "auto"}), encoding="utf-8")
                    request_payload["model_params"] = str(params_file)
                request_path.write_text(json.dumps(request_payload), encoding="utf-8")

                env.update(telemetry.env())
                project_root = Path(__file__).resolve().parents[1]
                src_dir = os.pathsep.join((str(project_root / ".beaker"), str(project_root / "src")))
                existing_pythonpath = env.get("PYTHONPATH", "")
                env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing_pythonpath}".rstrip(os.pathsep)

                stdout_path = diagnostics / "supervisor.stdout.log"
                stderr_path = diagnostics / "supervisor.stderr.log"
                with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
                    process = await asyncio.create_subprocess_exec(
                        sys.executable,
                        "-c",
                        _SUBPROCESS_SCRIPT,
                        str(request_path),
                        str(response_path),
                        cwd=str(Path(__file__).resolve().parents[1]),
                        env=env,
                        stdout=stdout,
                        stderr=stderr,
                        start_new_session=True,
                    )
                    try:
                        await _communicate(process)
                    except TimeoutError as exc:
                        raise RetryableCaseError(f"Toolathlon supervisor timed out for {task!r}") from exc
                    finally:
                        telemetry.read_status()
                if process.returncode != 0 or not response_path.is_file():
                    detail = preprocess_error(output_dir / "run.log", env) or tail(stderr_path, env)
                    detail = detail or tail(stdout_path, env)
                    raise RetryableCaseError(
                        f"Toolathlon runner subprocess failed (exit {process.returncode}): {detail}"
                    )

                summary = json.loads(response_path.read_text(encoding="utf-8"))
                traj_path = output_dir / "artifacts/traj_log.json"
                trajectory: dict[str, Any] = (
                    json.loads(traj_path.read_text(encoding="utf-8")) if traj_path.is_file() else {}
                )

                status = summary.get("status")
                agent_status = summary.get("agent_status") or trajectory.get("status")
                key_stats = summary.get("key_stats") or trajectory.get("key_stats") or {}
                llm_requests = int(key_stats.get("agent_llm_requests") or 0) if isinstance(key_stats, Mapping) else 0

                if status == "timeout" or agent_status == "timeout":
                    stage.output({"status": "timeout", "llm_requests": llm_requests})
                    raise RetryableCaseError(f"Toolathlon task {task!r} timed out after {DEFAULT_TIMEOUT_SECONDS}s")

                if agent_status != "success" and not _has_model_turn(agent_status, key_stats, trajectory):
                    log_path = output_dir / "run.log"
                    log_tail = tail(log_path, env, 2000)
                    stage.output({"status": "error_before_first_turn", "log_tail": log_tail})
                    raise RetryableCaseError(
                        f"Toolathlon task {task!r} exited before completing a model turn: {log_tail}"
                    )

                evaluation = summary.get("evaluation")
                if (
                    summary.get("runner") != "containerized"
                    or not isinstance(evaluation, Mapping)
                    or type(evaluation.get("pass")) is not bool
                ):
                    raise RetryableCaseError(
                        f"Toolathlon {task!r} did not return a valid official containerized evaluation"
                    )
                workspace_files = summary.get("workspace_files", [])
                if not isinstance(workspace_files, list) or any(not isinstance(name, str) for name in workspace_files):
                    raise RetryableCaseError(f"Toolathlon {task!r} returned an invalid workspace file list")

                messages = trajectory.get("messages") if isinstance(trajectory.get("messages"), list) else []
                final_message = next(
                    (
                        msg.get("content")
                        for msg in reversed(messages)
                        if isinstance(msg, Mapping) and msg.get("role") == "assistant" and msg.get("content")
                    ),
                    None,
                )

                observed_output: dict[str, JsonValue] = {
                    "task": task,
                    "runner": "containerized",
                    "upstream_revision": UPSTREAM_REVISION,
                    "agent_framework": "openai-agents==0.20.0",
                    "trace_source": "native_otlp",
                    "model": model_name,
                    "agent_status": agent_status,
                    "key_stats": key_stats if isinstance(key_stats, Mapping) else {},
                    "workspace_files": workspace_files,
                    "image": summary.get("image"),
                    "image_id": summary.get("image_id"),
                    "final_assistant_message": final_message,
                }
                stage.output(
                    {
                        "agent_status": agent_status,
                        "llm_requests": llm_requests,
                        "workspace_file_count": len(workspace_files),
                    }
                )
                context: dict[str, JsonValue] = {
                    "task": task,
                    "agent_status": agent_status,
                    "runner": "containerized",
                    "official_evaluation": evaluation,
                    "groundtruth_hashes": groundtruth_hashes(source, task),
                }
                return CaseResult(output=observed_output, output_kind="record", context=context)


async def score_case(*, case: Case, result: CaseResult, case_files_dir: Path) -> CaseScore:
    del case_files_dir
    expected = TaskExpected.model_validate(case.expected)
    context = result.context if isinstance(result.context, Mapping) else {}
    if context.get("task") != expected.task or not isinstance(context.get("agent_status"), str):
        raise RetryableCaseError("Missing or mismatched Toolathlon scoring context; cannot assign a quality score")
    if context.get("runner") != "containerized":
        raise RetryableCaseError("Missing official containerized scoring context")
    evaluation = context.get("official_evaluation")
    if (
        context.get("groundtruth_hashes") != expected.groundtruth_hashes
        or expected.upstream_revision != UPSTREAM_REVISION
    ):
        raise RetryableCaseError("Containerized evaluation does not match the expected benchmark revision")
    if not isinstance(evaluation, Mapping) or type(evaluation.get("pass")) is not bool:
        raise RetryableCaseError("Missing official containerized evaluation")
    passed = evaluation["pass"]
    details = str(evaluation.get("details") or "Official Toolathlon evaluation failed.")
    score_value = 1.0 if passed else 0.0
    check = Check(
        name=f"{expected.task}.official_evaluation",
        group=expected.task,
        verdict="pass" if passed else "fail",
        message=None if passed else details,
        description=f"Official Toolathlon evaluator ({expected.evaluation_module}).",
    )
    return CaseScore(
        objective=score_value,
        field_scores={"pass_rate": score_value},
        checks=(check,),
    )


integration = Integration(
    targets=repository(("prompts/agent_system_prompt.md", "harness/agent.patch.md")),
    run_setup=Setup,
    run_case=run_case,
    score_case=score_case,
)
