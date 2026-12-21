"""The provider agent: a chat-completions tool loop over the simulator's tools and the case's policy documents."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from beaker.sdk.utils import to_json_safe
from beaker.tracing import current_trace
from openai import AsyncOpenAI

from chi_prior_auth.world import World


MAX_TURNS = 80
TOOL_OUTPUT_CHAR_LIMIT = 20_000
GREP_MATCH_LIMIT = 100

# Replaces the instruction's workspace table, which points at a container and a handbook this harness lacks.
ENVIRONMENT_NOTES = """\
## Harness notes

- The `healthverse` tools are available directly as functions named `<namespace>__<method>`
  (for example `cases.create_from_order` is `cases__create_from_order`).
- The managed-care-operations handbook is not available. In its place, the `handbook__*` tools read
  this case's payer and utilization-management policy documents.
- No filesystem is mounted: read case documents with the `docs__*` tools and pass content as arguments.
- Work until the case reaches the right state, then reply with a short summary and no tool call.
"""


class PolicyLibrary:
    """Read-only tools over one task's policy documents, standing in for the handbook."""

    def __init__(self, policies_dir: Path) -> None:
        self._files = {path.name: path for path in sorted(policies_dir.glob("*.md"))}

    def specs(self) -> list[dict[str, Any]]:
        name_param = {"type": "string", "description": "A file name from handbook__list_files."}
        return [
            _function("handbook__list_files", "List the policy documents for this case.", _object({})),
            _function(
                "handbook__read_file",
                "Read part of a policy document, by character offset.",
                _object({"name": name_param, "offset": {"type": "integer"}, "limit": {"type": "integer"}}, ["name"]),
            ),
            _function(
                "handbook__grep",
                "Search the policy documents for a case-insensitive regular expression; returns matching lines.",
                _object({"pattern": {"type": "string"}, "name": name_param}, ["pattern"]),
            ),
        ]

    def call(self, name: str, arguments: dict[str, Any]) -> str:
        """Run one handbook tool; bad arguments raise ``ValueError``, ``KeyError`` or ``re.error``."""
        if name == "handbook__list_files":
            return "\n".join(f"{file} ({path.stat().st_size} bytes)" for file, path in self._files.items())
        if name == "handbook__read_file":
            text = self._read(arguments["name"])
            offset = max(int(arguments.get("offset", 0)), 0)
            limit = min(max(int(arguments.get("limit", TOOL_OUTPUT_CHAR_LIMIT)), 1), TOOL_OUTPUT_CHAR_LIMIT)
            return f"[chars {offset}-{min(offset + limit, len(text))} of {len(text)}]\n{text[offset : offset + limit]}"
        if name == "handbook__grep":
            pattern = re.compile(arguments["pattern"], re.IGNORECASE)
            names = [arguments["name"]] if arguments.get("name") else list(self._files)
            matches = [
                f"{file}:{number}: {line}"
                for file in names
                for number, line in enumerate(self._read(file).splitlines(), start=1)
                if pattern.search(line)
            ]
            return "\n".join(matches[:GREP_MATCH_LIMIT]) or "No matches."
        raise ValueError(f"Unknown tool {name!r}.")

    def _read(self, name: str) -> str:
        if name not in self._files:
            raise ValueError(f"Unknown policy document {name!r}; use handbook__list_files.")
        return self._files[name].read_text(encoding="utf-8")


@dataclass
class Transcript:
    final_message: str | None = None
    turns: int = 0
    tool_calls: list[str] = field(default_factory=list)
    stop_reason: str = "max_turns"


def _object(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": required or []}


def _function(name: str, description: str, parameters: dict[str, Any]) -> dict[str, Any]:
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}


def _truncate(text: str) -> str:
    if len(text) <= TOOL_OUTPUT_CHAR_LIMIT:
        return text
    return text[:TOOL_OUTPUT_CHAR_LIMIT] + f"\n[truncated {len(text) - TOOL_OUTPUT_CHAR_LIMIT} chars]"


def user_message(task_dir: Path) -> str:
    instruction = (task_dir / "instruction.md").read_text(encoding="utf-8")
    tool_reference = (task_dir / "tool_reference.md").read_text(encoding="utf-8")
    return f"{instruction}\n\n{ENVIRONMENT_NOTES}\n{tool_reference}"


async def run_agent(
    *,
    client: AsyncOpenAI,
    model: str,
    reasoning_effort: str | None,
    system_prompt: str,
    task_dir: Path,
    world: World,
) -> Transcript:
    library = PolicyLibrary(task_dir / "fixtures" / "judge" / "policies")
    world_specs = await world.tool_specs()
    world_tools = {spec.name for spec in world_specs}
    tools: list[Any] = [_function(spec.name, spec.description, spec.parameters) for spec in world_specs]
    tools += library.specs()
    # Plain dicts: assistant turns are echoed back from `model_dump`, which the SDK's TypedDicts don't cover.
    messages: list[Any] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message(task_dir)},
    ]
    options = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}
    transcript = Transcript()
    trace = current_trace()
    while transcript.turns < MAX_TURNS:
        transcript.turns += 1
        with trace.model_call(
            operation="chat.completions",
            provider="openai",
            model=model,
            input_messages=messages,
            server_address=client.base_url.host,
        ) as call:
            response = await client.chat.completions.create(
                model=model, messages=messages, tools=tools, extra_body=options
            )
            call.output(to_json_safe(response.model_dump(mode="json")))
        message = response.choices[0].message
        tool_calls = [tool_call for tool_call in message.tool_calls or [] if tool_call.type == "function"]
        messages.append(message.model_dump(mode="json", exclude_none=True))
        if not tool_calls:
            transcript.final_message = message.content
            transcript.stop_reason = "final_message"
            break
        for tool_call in tool_calls:
            name = tool_call.function.name
            transcript.tool_calls.append(name)
            with trace.tool_call(name, arguments=tool_call.function.arguments, call_id=tool_call.id) as span:
                output = _truncate(await _call(name, tool_call.function.arguments, world, world_tools, library))
                span.output(output)
            messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": output})
    return transcript


async def _call(name: str, raw_arguments: str, world: World, world_tools: set[str], library: PolicyLibrary) -> str:
    try:
        arguments = json.loads(raw_arguments or "{}")
    except json.JSONDecodeError as error:
        return f"Error: arguments are not valid JSON ({error})."
    if not isinstance(arguments, dict):
        return "Error: arguments must be a JSON object."
    if name in world_tools:
        return await world.call_tool(name, arguments)
    try:
        return library.call(name, arguments)
    except KeyError as error:
        return f"Error: missing argument {error}."
    except (ValueError, TypeError, re.error) as error:
        return f"Error: {error}"
