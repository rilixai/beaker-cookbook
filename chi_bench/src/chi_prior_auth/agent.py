"""The provider agent Beaker edits: a tool loop over the simulator's tools and the case's policy documents."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from beaker.tracing import current_trace

from chi_prior_auth.model_session import ModelSession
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
- Large tool results are saved in this session. Use `context__read_tool_output` with the returned
  result_id and character offset to read omitted content without repeating a provider call.
  A compact patient roster retains every returned patient's identity; full details remain in the saved result.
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
    return {"name": name, "description": description, "parameters": parameters}


class ToolOutputStore:
    """Keep oversized tool results retrievable without repeating state-changing calls."""

    def __init__(self) -> None:
        self._outputs: dict[str, str] = {}

    def specs(self) -> list[dict[str, Any]]:
        return [
            _function(
                "context__read_tool_output",
                "Read a saved tool result from this session by character offset. This only reads a previous "
                "response; it does not call the provider again. Follow next_offset for more content.",
                _object(
                    {
                        "result_id": {"type": "string"},
                        "offset": {"type": "integer", "minimum": 0},
                        "limit": {"type": "integer", "minimum": 1},
                    },
                    ["result_id"],
                ),
            )
        ]

    def format(self, name: str, text: str) -> str:
        if len(text) <= TOOL_OUTPUT_CHAR_LIMIT:
            return text
        try:
            value = json.loads(text)
        except (ValueError, TypeError):
            value = None
        if value is not None:
            text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        if len(text) <= TOOL_OUTPUT_CHAR_LIMIT:
            return text

        result_id = f"result-{len(self._outputs) + 1}"
        self._outputs[result_id] = text
        if name == "chart__search_patients" and isinstance(value, dict) and isinstance(value.get("items"), list):
            # Show the entire roster for discovery, with omitted demographics still available on demand.
            identity_keys = ("id", "member_id", "patient_name", "first_name", "last_name", "dob", "sex",
                             "order_count", "recent_orders")
            if all(isinstance(item, dict) for item in value["items"]):
                roster = {
                    **value,
                    "items": [{key: item[key] for key in identity_keys if key in item} for item in value["items"]],
                }
                overview = (
                    f"[Compact patient roster: all returned items. Full response: {result_id}; "
                    "use context__read_tool_output for coverage/address details.]\n"
                    + json.dumps(roster, ensure_ascii=False, separators=(",", ":"))
                )
                if len(overview) <= TOOL_OUTPUT_CHAR_LIMIT:
                    return overview
        return self.read({"result_id": result_id})

    def read(self, arguments: dict[str, Any]) -> str:
        result_id = arguments["result_id"]
        if result_id not in self._outputs:
            raise ValueError(f"Unknown saved result {result_id!r}.")
        text = self._outputs[result_id]
        offset = min(max(int(arguments.get("offset", 0)), 0), len(text))
        limit = min(max(int(arguments.get("limit", TOOL_OUTPUT_CHAR_LIMIT - 300)), 1), TOOL_OUTPUT_CHAR_LIMIT - 300)
        end = min(offset + limit, len(text))
        next_offset = str(end) if end < len(text) else "none"
        return (
            f"[Saved result {result_id}: chars {offset}-{end} of {len(text)}; next_offset={next_offset}. "
            "Read further with context__read_tool_output.]\n" + text[offset:end]
        )


class ComponentHoldReview:
    """Offer one review when a proposed hold requests separate component justification."""

    _COMMITMENTS = {
        "docs__create_submission_bundle",
        "auth__finalize_provider_determination",
        "auth__submit_authorization",
    }
    _COMPONENT_REASON = re.compile(
        r"\b(?:separate|independent|component[-\s]+specific)\b.{0,80}"
        r"\b(?:clinical|risk|diagnos(?:is|es)|indication|rationale)\b",
        re.IGNORECASE | re.DOTALL,
    )

    def __init__(self) -> None:
        self._reviewed: set[str] = set()
        self._pending: set[str] = set()

    def begin_turn(self) -> None:
        self._reviewed.update(self._pending)
        self._pending.clear()

    def defer(self, name: str, arguments: dict[str, Any]) -> str | None:
        case_id = arguments.get("case_id")
        if name not in self._COMMITMENTS or not isinstance(case_id, str) or not case_id.strip():
            return None
        if case_id in self._reviewed:
            return None
        if case_id not in self._pending:
            reason = arguments.get("override_reason")
            if (
                name != "auth__finalize_provider_determination"
                or arguments.get("final_action") != "gather_more_evidence"
                or not isinstance(reason, str)
                or not re.search(r"\bcombined\b", reason, re.IGNORECASE)
                or re.search(r"\bnot\s+(?:a\s+)?combined\b", reason, re.IGNORECASE)
                or not self._COMPONENT_REASON.search(reason)
            ):
                return None
            self._pending.add(case_id)
        # Once triggered, same-reply commitments must wait until the model sees the notice.
        return json.dumps({
            "status": "review_required",
            "action_performed": False,
            "case_id": case_id,
            "message": (
                "No provider action was performed. Review the proposed action using the retrieved chart and "
                "supplied policy before repeating or changing it. When the signed plan explicitly specifies a "
                "combined procedure and code, assess the complete service under the supplied policy. Before "
                "holding solely for a component-specific diagnosis, risk factor or clinical rationale, identify "
                "the policy provision requiring it or an actual contradiction between the planned service and "
                "chart. Normal incidental findings alone do not create that requirement or a need for separate "
                "component justification. A code-table descriptor alone does not require a separately documented "
                "measurement if the signed plan already specifies that code. Preserve explicit component-specific "
                "prerequisites, evidence requirements and actual contradictions between code, service and chart. "
                "This checkpoint does not establish eligibility or require a change of disposition. Use lookup "
                "tools if needed; if the proposed action remains correct, repeat the call. This review is shown "
                "only once for this case."
            ),
        })


async def run_agent(
    *,
    session: ModelSession,
    system_prompt: str,
    instruction: str,
    tool_reference: str,
    policies_dir: Path,
    world: World,
) -> Transcript:
    library = PolicyLibrary(policies_dir)
    outputs = ToolOutputStore()
    component_review = ComponentHoldReview()
    world_specs = await world.tool_specs()
    world_tools = {spec.name for spec in world_specs}
    tools = (
        [_function(spec.name, spec.description, spec.parameters) for spec in world_specs]
        + library.specs()
        + outputs.specs()
    )
    session.add_message("system", system_prompt)
    session.add_message("user", f"{instruction}\n\n{ENVIRONMENT_NOTES}\n{tool_reference}")
    transcript = Transcript()
    trace = current_trace()
    while transcript.turns < MAX_TURNS:
        transcript.turns += 1
        component_review.begin_turn()
        reply = await session.next_reply(tools)
        if not reply.tool_calls:
            transcript.final_message = reply.text
            transcript.stop_reason = "final_message"
            break
        for tool_call in reply.tool_calls:
            transcript.tool_calls.append(tool_call.name)
            with trace.tool_call(tool_call.name, arguments=tool_call.arguments, call_id=tool_call.id) as span:
                output = outputs.format(
                    tool_call.name,
                    await _call(
                        tool_call.name, tool_call.arguments, world, world_tools, library, outputs, component_review
                    ),
                )
                span.output(output)
            session.add_tool_output(tool_call.id, output)
    return transcript


async def _call(
    name: str, raw_arguments: str, world: World, world_tools: set[str], library: PolicyLibrary,
    outputs: ToolOutputStore, component_review: ComponentHoldReview,
) -> str:
    try:
        arguments = json.loads(raw_arguments or "{}")
    except json.JSONDecodeError as error:
        return f"Error: arguments are not valid JSON ({error})."
    if not isinstance(arguments, dict):
        return "Error: arguments must be a JSON object."
    if name in world_tools:
        review = component_review.defer(name, arguments)
        if review is not None:
            return review
        return await world.call_tool(name, arguments)
    try:
        if name == "context__read_tool_output":
            return outputs.read(arguments)
        return library.call(name, arguments)
    except KeyError as error:
        return f"Error: missing argument {error}."
    except (ValueError, TypeError, re.error) as error:
        return f"Error: {error}"
