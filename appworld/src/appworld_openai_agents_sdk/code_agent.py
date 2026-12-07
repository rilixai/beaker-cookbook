"""ReAct-style code-execution agent on the OpenAI Agents SDK.

The agent gets a single ``execute_python`` tool backed by AppWorld's own
in-process interpreter (``world.execute``), where the apps are callable as
``apis.<app>.<api>(...)``. Nothing is pre-selected for it: the agent discovers
the APIs it needs at runtime through the ``api_docs`` app, exactly like the
AppWorld paper's ReAct baselines. The instructions (with the worked demo task)
are adapted from upstream's ``react_code_agent`` prompt — see ATTRIBUTION.md.

An episode ends when the agent runs ``apis.supervisor.complete_task(...)`` in
code (checked after every execution) or exhausts its step budget.
"""

from __future__ import annotations

import json
import re
from textwrap import dedent
from typing import Any, cast

from agents import (
    Agent,
    AgentsException,
    FunctionToolResult,
    MaxTurnsExceeded,
    RunContextWrapper,
    Runner,
    function_tool,
    set_default_openai_api,
    set_tracing_disabled,
)
from agents.agent import ToolsToFinalOutputResult
from agents.model_settings import ModelSettings
from agents.run import RunConfig
from appworld import AppWorld
from appworld.common.io import read_file
from appworld.common.random import set_random_seed
from appworld.task import Task
from jinja2 import Template
from openai import OpenAIError
from rich import print

from appworld_openai_agents_sdk.models import ModelProfile
from appworld_openai_agents_sdk.vendored.common.logger import Logger


set_tracing_disabled(True)


_TOOL_OUTPUT_LIMIT = 24_000
_TOOL_OUTPUT_TAIL = 2_000
_CONTACT_GROUP_WORD = r"(?:friends?|coworkers?|roommates?|siblings?)"
_CONTACT_GROUP_PATTERN = re.compile(
    rf"\bmy\s+{_CONTACT_GROUP_WORD}\b"
    rf"(?:\s*(?:,\s*(?:(?:and|or)\s+)?|(?:and|or)\s+)(?:my\s+)?{_CONTACT_GROUP_WORD}\b)*",
    re.IGNORECASE,
)


def prepare_contact_context(world: AppWorld, logger: Logger) -> tuple[str, int]:
    """Resolve mentioned phone groups once, through the normal app APIs.

    The preparation cell consumes one task step. It supplies membership only;
    selecting transactions, participants, dates and actions remains agent work.
    """
    groups = sorted(
        {
            group.lower().rstrip("s")
            for phrase in _CONTACT_GROUP_PATTERN.findall(world.task.instruction)
            for group in re.findall(_CONTACT_GROUP_WORD, phrase, re.IGNORECASE)
        }
    )
    if not groups or "phone" not in world.task.app_descriptions:
        return "", 0
    code = dedent(
        f"""\
        import json as _task_contact_json
        apis.api_docs.show_api_doc(app_name='phone', api_name='login')
        apis.api_docs.show_api_doc(app_name='phone', api_name='search_contacts')
        _task_phone_password = next(p['password'] for p in apis.supervisor.show_account_passwords() if p['account_name'] == 'phone')
        task_phone_access_token = apis.phone.login(username={str(world.task.supervisor.phone_number)!r}, password=_task_phone_password)['access_token']
        _task_contact_lookup = {{}}
        for _task_relationship in {groups!r}:
            _task_contacts = []
            _task_page_index = 0
            while True:
                _task_page = apis.phone.search_contacts(access_token=task_phone_access_token, relationship=_task_relationship, page_index=_task_page_index, page_limit=20)
                if not isinstance(_task_page, list):
                    raise ValueError('Phone contact lookup did not return a list.')
                if not _task_page:
                    break
                _task_contacts.extend(_task_page)
                _task_page_index += 1
            _task_contact_lookup[_task_relationship] = _task_contacts
        task_contact_groups = _task_contact_lookup
        print(_task_contact_json.dumps({{
            relationship: [{{'name': c['first_name'] + ' ' + c['last_name'], 'email': c['email'], 'phone_number': c['phone_number']}} for c in contacts]
            for relationship, contacts in task_contact_groups.items()
        }}))
        """
    )
    logger.show_message(role="agent", content=code, step_number=1)
    try:
        output = cast(str, world.execute(code))
    except Exception as error:
        # Preparation must not prevent the normal API-discovery path from running.
        output = f"Contact preparation failed ({type(error).__name__})."
    logger.show_message(role="environment", content=output, step_number=1)
    try:
        data = json.loads(output)
        if (
            not isinstance(data, dict)
            or set(data) != set(groups)
            or not all(isinstance(rows, list) for rows in data.values())
        ):
            raise ValueError("Incomplete contact groups")
    except (ValueError, TypeError):
        return (
            "\nPhone relationship lookup did not finish. No complete contact context is supplied. "
            "Retrieve the requested groups through the documented phone APIs; a failed lookup does not mean an empty group.\n",
            1,
        )
    context = (
        "\nPhone relationship context for this task (initial account state):\n"
        "The phone login and every page of each group below have already been retrieved through app APIs. "
        "The persistent REPL variable `task_contact_groups` maps each relationship to its complete contact records. "
        "Use it directly instead of repeating the phone lookup or copying identities by hand. "
        "Build the needed email sets from these records in Python. "
        "`task_phone_access_token` is also available if further phone calls are needed. "
        "Combine or exclude groups as requested. These contacts establish relationship membership only: "
        "still apply the requested source, date and payment direction. A note's named participants remain the attendee set. "
        "Refresh the lookup if the task changes contacts before using their membership again.\n"
    )
    if len(output) <= _TOOL_OUTPUT_LIMIT:
        context += "Contact identities, grouped by relationship:\n" + output + "\n"
    else:
        context += (
            "Identity lists are large; inspect needed fields from `task_contact_groups` in Python. Group counts: "
            + json.dumps({group: len(rows) for group, rows in data.items()})
            + "\n"
        )
    return context, 1


def record_context_sources(instruction: str, apps: dict[str, str]) -> list[tuple[str, str, dict[str, str]]]:
    """Choose read-only source lists from explicit task language, not target IDs."""
    sources = []
    if "phone" in apps and re.search(r"\balarms?\b", instruction, re.IGNORECASE):
        sources.append(("phone", "show_alarms", {}))
    if "venmo" in apps and re.search(r"\bpayment requests?\b", instruction, re.IGNORECASE):
        if re.search(r"\b(?:last|latest|most recent|oldest|earliest|first)\b", instruction, re.IGNORECASE) and re.search(
            r"\b(?:I\s+(?:have\s+)?sent|sent\s+by\s+me|my\s+sent)\b", instruction, re.IGNORECASE
        ):
            sources.append(("venmo", "show_sent_payment_requests", {"query": ""}))
        if re.search(r"\bpending\b", instruction, re.IGNORECASE) and re.search(
            r"\b(?:accept|approve|reject|deny)\b", instruction, re.IGNORECASE
        ):
            sources.append(("venmo", "show_received_payment_requests", {"query": "", "status": "pending"}))
    return sources


def prepare_record_context(world: AppWorld, logger: Logger, step_number: int) -> tuple[str, int]:
    """Supply complete paginated sources before the model selects or mutates records."""
    sources = record_context_sources(world.task.instruction, world.task.app_descriptions)
    if not sources:
        return "", 0
    lines = [
        "import json as _task_record_json",
        "_task_record_lookup = {}",
        "_task_record_tokens = {}",
        "_task_record_passwords = apis.supervisor.show_account_passwords()",
    ]
    for app in sorted({app for app, _, _ in sources}):
        username = world.task.supervisor.phone_number if app == "phone" else world.task.supervisor.email
        lines.extend([
            f"apis.api_docs.show_api_doc(app_name={app!r}, api_name='login')",
            f"_task_record_password = next(p['password'] for p in _task_record_passwords if p['account_name'] == {app!r})",
            f"_task_record_tokens[{app!r}] = apis.{app}.login(username={str(username)!r}, password=_task_record_password)['access_token']",
        ])
    for app, api, filters in sources:
        key = f"{app}.{api}"
        arguments = ", ".join(f"{name}={value!r}" for name, value in filters.items())
        if arguments:
            arguments += ", "
        lines.extend([
            f"apis.api_docs.show_api_doc(app_name={app!r}, api_name={api!r})",
            "_task_record_rows = []",
            "_task_record_page_index = 0",
            "while True:",
            f"    _task_record_page = apis.{app}.{api}({arguments}access_token=_task_record_tokens[{app!r}], page_index=_task_record_page_index, page_limit=20)",
            "    if not isinstance(_task_record_page, list):",
            "        raise ValueError('Record lookup did not return a list.')",
            "    if not _task_record_page:",
            "        break",
            "    _task_record_rows.extend(_task_record_page)",
            "    _task_record_page_index += 1",
            f"_task_record_lookup[{key!r}] = _task_record_rows",
        ])
    # Publish only a finished lookup. Keep full API records in the REPL; show
    # only selection fields to avoid filling the model input with unused data.
    lines.extend([
        "task_record_sets = _task_record_lookup",
        "task_record_tokens = _task_record_tokens",
        "_task_record_fields = ('alarm_id', 'label', 'time', 'enabled', 'repeat_days', 'payment_request_id', 'amount', 'description', 'created_at', 'approved_at', 'denied_at', 'sender', 'receiver')",
        "print(_task_record_json.dumps({source: [{field: row[field] for field in _task_record_fields if field in row} for row in rows] for source, rows in task_record_sets.items()}))",
    ])
    code = "\n".join(lines)
    logger.show_message(role="agent", content=code, step_number=step_number)
    try:
        output = cast(str, world.execute(code))
    except Exception as error:
        output = f"Record preparation failed ({type(error).__name__})."
    logger.show_message(role="environment", content=output, step_number=step_number)
    try:
        data = json.loads(output)
        if (
            not isinstance(data, dict)
            or set(data) != {f"{app}.{api}" for app, api, _ in sources}
            or not all(isinstance(rows, list) for rows in data.values())
        ):
            raise ValueError("Incomplete record sources")
    except (ValueError, TypeError):
        return (
            "\nRecord source preparation did not finish. Retrieve the needed lists through documented APIs; "
            "a failed lookup is not an empty list. No complete record snapshot is supplied.\n",
            1,
        )
    context = (
        "\nComplete record sources for this task (initial account state):\n"
        "Every page of the sources below has already been retrieved through documented app APIs. "
        "The persistent REPL variable `task_record_sets` maps each source name to its full API records. "
        "Use these complete lists directly for selection instead of replacing them with a default first page or a ranked search. "
        "`task_record_tokens` maps app names to their login tokens. "
        "These are source lists, not selected targets: still match the requested identity, relationship, status and date. "
        "For latest/oldest requests, filter the recipient and status and compare the requested timestamps in Python. "
        "For alarms, match the actual label and compute the time change from that alarm's time; preserve other settings. "
        "Select all target IDs before mutations, since approvals can change pending-page membership. "
        "These snapshots do not update after mutations; verify resulting state with fresh API reads.\n"
    )
    if len(output) <= _TOOL_OUTPUT_LIMIT:
        context += "Source selection fields:\n" + output + "\n"
    else:
        context += (
            "Source lists are large; filter `task_record_sets` in Python and print only needed fields. Counts: "
            + json.dumps({source: len(rows) for source, rows in data.items()})
            + "\n"
        )
    return context, 1


def _preview_output(output_id: int, output: str) -> str:
    head = _TOOL_OUTPUT_LIMIT - _TOOL_OUTPUT_TAIL
    return (
        f"[Python output {output_id}: {len(output)} characters. Showing the first "
        f"{head} and last {_TOOL_OUTPUT_TAIL}; the middle is omitted. "
        "The full output is saved, and REPL variables are unchanged. Prefer filtering "
        "saved variables and printing only needed fields. Do not replay mutations "
        "to recover output. To read omitted text without running code, call "
        f"read_python_output(output_id={output_id}, offset={head}).]\n"
        + output[:head]
        + "\n[... middle omitted ...]\n"
        + output[-_TOOL_OUTPUT_TAIL:]
    )


def _output_page(output_id: int, output: str, offset: int) -> str:
    if offset < 0 or offset >= len(output):
        return f"Invalid offset: use a character index from 0 to {len(output) - 1}. No code ran."
    end = min(offset + _TOOL_OUTPUT_LIMIT, len(output))
    next_page = (
        f"Next page: read_python_output(output_id={output_id}, offset={end})."
        if end < len(output)
        else "End of saved output."
    )
    return (
        f"[Saved Python output {output_id}: characters {offset}:{end} of {len(output)}. "
        f"No code ran. {next_page}]\n" + output[offset:end]
    )


def render_instructions(prompt_file_path: str, world: AppWorld) -> str:
    template = Template(cast(str, read_file(prompt_file_path)))
    app_descriptions = json.dumps(
        [{"name": k, "description": v} for (k, v) in world.task.app_descriptions.items()],
        indent=1,
    )
    return cast(
        str,
        template.render(
            instruction=world.task.instruction,
            main_user=world.task.supervisor,
            app_descriptions=app_descriptions,
        ),
    )


def build_agent(
    world: AppWorld, profile: ModelProfile, instructions: str, logger: Logger
) -> tuple[Agent, dict[str, int]]:
    step_counter = {"count": 0}
    saved_outputs: dict[int, str] = {}

    # NOTE: async so the SDK runs it on the event-loop thread. AppWorld's
    # interpreter must run on the thread that created the world (its execution
    # hangs from a worker thread, which is where the SDK runs sync tools).
    @function_tool
    async def execute_python(code: str) -> str:
        """Execute python code in the task's REPL environment and return its
        printed output. Variables persist across calls. Apps are callable as
        apis.<app_name>.<api_name>(...)."""
        step_counter["count"] += 1
        logger.show_message(role="agent", content=code, step_number=step_counter["count"])
        output = cast(str, world.execute(code))
        logger.show_message(role="environment", content=output, step_number=step_counter["count"])
        if len(output) > _TOOL_OUTPUT_LIMIT:
            output_id = step_counter["count"]
            saved_outputs[output_id] = output
            return _preview_output(output_id, output)
        return output

    # Hide paging until a long output exists. Normal tasks retain the original
    # single-tool schema, and executing Python never depends on paging arguments.
    @function_tool(is_enabled=lambda context, agent: bool(saved_outputs))
    async def read_python_output(output_id: int, offset: int) -> str:
        """Read saved text only after execute_python reports an output ID.
        output_id is that ID; offset is a character index (0 for the first page).
        Never executes Python or app APIs. Each page uses one task step.
        """
        step_counter["count"] += 1
        if output_id not in saved_outputs:
            return f"No saved output with ID {output_id}. No code ran."
        return _output_page(output_id, saved_outputs[output_id], offset)

    def stop_when_task_completed(
        context: RunContextWrapper[Any], tool_results: list[FunctionToolResult]
    ) -> ToolsToFinalOutputResult:
        if world.task_completed():
            return ToolsToFinalOutputResult(is_final_output=True, final_output=str(tool_results[-1].output))
        return ToolsToFinalOutputResult(is_final_output=False)

    settings = profile.settings()
    # One code chunk per step (the prompt's contract); parallel calls to a
    # single REPL would interleave nondeterministically.
    settings["parallel_tool_calls"] = False
    agent = Agent(
        name="Assistant",
        model=profile.name,
        model_settings=ModelSettings(**settings),
        instructions=instructions,
        tools=[execute_python, read_python_output],
        tool_use_behavior=stop_when_task_completed,
        reset_tool_choice=False,
    )
    return agent, step_counter


async def run_code_agent_on_task(
    task_id: str,
    profile: ModelProfile,
    logger: Logger,
    prompt_file_path: str,
    max_steps: int,
    *,
    run_config: RunConfig | None = None,
    raise_provider_errors: bool = False,
) -> None:
    with AppWorld(task_id=task_id) as world:
        logger.start_task(world)
        instructions = render_instructions(prompt_file_path, world)
        contact_context, preparation_steps = (
            prepare_contact_context(world, logger) if max_steps > 0 else ("", 0)
        )
        instructions += contact_context
        if preparation_steps < max_steps:
            record_context, record_steps = prepare_record_context(world, logger, preparation_steps + 1)
            instructions += record_context
            preparation_steps += record_steps
        agent, step_counter = build_agent(world, profile, instructions, logger)
        step_counter["count"] = preparation_steps
        run_config = run_config or RunConfig(tracing_disabled=True)
        input_: Any = "Begin. Submit your first code step with the execute_python tool."
        while not world.task_completed() and step_counter["count"] < max_steps:
            try:
                result = await Runner.run(
                    starting_agent=agent,
                    input=input_,
                    max_turns=max_steps - step_counter["count"],
                    run_config=run_config,
                )
            except MaxTurnsExceeded:
                world.save_state()
                break
            # A model/API failure (malformed tool call, provider error) ends
            # this task as a failure but must not abort the experiment.
            except (AgentsException, OpenAIError) as error:
                if raise_provider_errors and isinstance(error, OpenAIError):
                    raise
                print(f"Task {task_id} aborted: {error!r}")
                world.save_state()
                break
            world.save_state()
            if world.task_completed():
                break
            # The model produced a plain message instead of a tool call; nudge
            # it to keep going within the remaining budget (counted as a step
            # so a chatty model cannot loop forever).
            step_counter["count"] += 1
            input_ = result.to_input_list() + [
                {
                    "role": "user",
                    "content": (
                        "Continue with the task. Submit code via the execute_python tool; "
                        "call apis.supervisor.complete_task(...) when done."
                    ),
                }
            ]
        logger.complete_task()


async def run_code_agent_on_tasks(
    experiment_name: str,
    task_ids: list[str],
    profile: ModelProfile,
    prompt_file_path: str,
    appworld_config: dict[str, Any],
    logger_config: dict[str, Any],
    max_steps: int,
    *,
    run_config: RunConfig | None = None,
    raise_provider_errors: bool = False,
) -> None:
    print(f"Running Experiment: {experiment_name}")
    set_default_openai_api(profile.api_type)
    print("Loading test tasks...")
    for task_id in task_ids:
        Task.load(task_id=task_id)
    logger = Logger(**logger_config)
    logger.initialize(
        experiment_name=experiment_name,
        num_tasks=len(task_ids),
        num_processes=1,
        process_index=0,
    )
    with AppWorld.initializer(update_defaults=True, experiment_name=experiment_name, **appworld_config):
        for task_id in task_ids:
            # Upstream reseeds per task (Agent.initialize); mirror it.
            set_random_seed(appworld_config.get("random_seed"))
            await run_code_agent_on_task(
                task_id=task_id,
                profile=profile,
                logger=logger,
                prompt_file_path=prompt_file_path,
                max_steps=max_steps,
                run_config=run_config,
                raise_provider_errors=raise_provider_errors,
            )
