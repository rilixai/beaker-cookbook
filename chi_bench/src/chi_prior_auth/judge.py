"""Stand-in for upstream's Claude Code judge session: the same prompt and file tools, driven by the scoring model."""

from __future__ import annotations

import fnmatch
import json
import re
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from beaker.sdk.utils import to_json_safe
from beaker.tracing import current_trace
from openai import OpenAI


MAX_TURNS = 60
READ_LINE_LIMIT = 400
GREP_MATCH_LIMIT = 100
# Room for a full verdicts.json write; Anthropic models otherwise get a small default.
MAX_OUTPUT_TOKENS = 32_000
# Times the judge is reminded when it stops before verdicts.json covers every rubric.
MAX_REMINDERS = 2


def _tool(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    parameters = {"type": "object", "properties": properties, "required": required}
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}


_PATH = {"type": "string", "description": "Path relative to the workspace root."}
TOOLS = [
    _tool(
        "Read",
        "Read a workspace file with line numbers.",
        {"file_path": _PATH, "offset": {"type": "integer"}, "limit": {"type": "integer"}},
        ["file_path"],
    ),
    _tool(
        "Glob",
        "List workspace files matching a glob pattern such as `policies/*.md`.",
        {"pattern": _PATH},
        ["pattern"],
    ),
    _tool(
        "Grep",
        "Search workspace files for a case-insensitive regular expression.",
        {"pattern": {"type": "string"}, "path": _PATH},
        ["pattern"],
    ),
    _tool(
        "Write",
        "Write a workspace file.",
        {"file_path": _PATH, "content": {"type": "string"}},
        ["file_path", "content"],
    ),
    _tool(
        "Edit",
        "Replace one exact occurrence of old_string with new_string in a workspace file.",
        {"file_path": _PATH, "old_string": {"type": "string"}, "new_string": {"type": "string"}},
        ["file_path", "old_string", "new_string"],
    ),
]


class Workspace:
    """File tools confined to the judge's workspace directory."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    def resolve(self, path: str) -> Path:
        candidate = (self.root / path).resolve()
        if not candidate.is_relative_to(self.root):
            raise ValueError(f"{path!r} is outside the workspace.")
        return candidate

    def files(self) -> list[Path]:
        return sorted(path for path in self.root.rglob("*") if path.is_file())

    def call(self, name: str, arguments: dict[str, Any]) -> str:
        """Run one tool; bad arguments raise ``ValueError``, ``KeyError``, ``OSError`` or ``re.error``."""
        if name == "Read":
            lines = self.resolve(arguments["file_path"]).read_text(encoding="utf-8").splitlines()
            offset = max(int(arguments.get("offset") or 1), 1)
            limit = min(max(int(arguments.get("limit") or READ_LINE_LIMIT), 1), READ_LINE_LIMIT)
            window = lines[offset - 1 : offset - 1 + limit]
            numbered = "\n".join(f"{number}\t{line}" for number, line in enumerate(window, start=offset))
            return f"[lines {offset}-{offset + len(window) - 1} of {len(lines)}]\n{numbered}"
        if name == "Glob":
            relative = [str(path.relative_to(self.root)) for path in self.files()]
            return "\n".join(path for path in relative if fnmatch.fnmatch(path, arguments["pattern"])) or "No files."
        if name == "Grep":
            pattern = re.compile(arguments["pattern"], re.IGNORECASE)
            scope = self.resolve(arguments.get("path") or ".")
            paths = [scope] if scope.is_file() else [path for path in self.files() if path.is_relative_to(scope)]
            matches = [
                f"{path.relative_to(self.root)}:{number}: {line}"
                for path in paths
                for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
                if pattern.search(line)
            ]
            return "\n".join(matches[:GREP_MATCH_LIMIT]) or "No matches."
        if name == "Write":
            target = self.resolve(arguments["file_path"])
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(arguments["content"], encoding="utf-8")
            return f"Wrote {target.relative_to(self.root)}."
        if name == "Edit":
            target = self.resolve(arguments["file_path"])
            text = target.read_text(encoding="utf-8")
            if text.count(arguments["old_string"]) != 1:
                raise ValueError("old_string must occur exactly once in the file.")
            target.write_text(text.replace(arguments["old_string"], arguments["new_string"]), encoding="utf-8")
            return f"Edited {target.relative_to(self.root)}."
        raise ValueError(f"Unknown tool {name!r}.")


def missing_rubrics(workspace: Workspace) -> list[str]:
    rubric_ids = [
        rubric["rubric_id"] for rubric in json.loads(workspace.resolve("rubrics.json").read_text())["rubrics"]
    ]
    try:
        verdicts = json.loads(workspace.resolve("verdicts.json").read_text())["rubric_verdicts"]
    except (OSError, ValueError, KeyError, TypeError):
        return rubric_ids
    return [rubric_id for rubric_id in rubric_ids if rubric_id not in verdicts]


class ScoringModelJudge:
    """Implements upstream's judge-runner ``run_session`` with a chat-completions tool loop."""

    def __init__(self, client: OpenAI, model: str, reasoning_effort: str | None, policies_dir: Path) -> None:
        self._client = client
        self._model = model
        self._options = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}
        self._policies_dir = policies_dir
        self.votes: list[dict[str, Any]] = []

    def run_session(self, prompt: str, *, cwd: Path, allowed_tools: Sequence[str] = (), **_: Any) -> None:
        workspace = Workspace(Path(cwd))
        # Upstream finds no policy files for these tasks; give the judge the policies the agent saw.
        policies = workspace.resolve("policies")
        policies.mkdir(exist_ok=True)
        for path in sorted(self._policies_dir.glob("*.md")):
            shutil.copy2(path, policies / path.name)
        tools: list[Any] = [tool for tool in TOOLS if not allowed_tools or tool["function"]["name"] in allowed_tools]
        messages: list[Any] = [{"role": "user", "content": prompt}]
        reminders = 0
        for _turn in range(MAX_TURNS):
            with current_trace().model_call(
                operation="chat.completions",
                provider=self._model.partition(":")[0] if ":" in self._model else "openai",
                model=self._model,
                input_messages=messages,
                server_address=self._client.base_url.host,
            ) as call:
                response = self._client.chat.completions.create(
                    model=self._model,
                    messages=messages,
                    tools=tools,
                    max_completion_tokens=MAX_OUTPUT_TOKENS,
                    extra_body=self._options,
                )
                call.output(to_json_safe(response.model_dump(mode="json")))
            message = response.choices[0].message
            messages.append(message.model_dump(mode="json", exclude_none=True))
            tool_calls = [tool_call for tool_call in message.tool_calls or [] if tool_call.type == "function"]
            if not tool_calls:
                missing = missing_rubrics(workspace)
                if not missing or reminders >= MAX_REMINDERS:
                    break
                reminders += 1
                messages.append({"role": "user", "content": f"verdicts.json still lacks verdicts for: {missing}."})
                continue
            for tool_call in tool_calls:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": _run_tool(workspace, tool_call.function.name, tool_call.function.arguments),
                    }
                )
        try:
            verdicts = json.loads(workspace.resolve("verdicts.json").read_text()).get("rubric_verdicts", {})
        except (OSError, ValueError, AttributeError):
            return
        if isinstance(verdicts, dict):
            self.votes.append(verdicts)


def _run_tool(workspace: Workspace, name: str, raw_arguments: str) -> str:
    try:
        arguments = json.loads(raw_arguments or "{}")
        if not isinstance(arguments, dict):
            return "Error: arguments must be a JSON object."
        return workspace.call(name, arguments)
    except KeyError as error:
        return f"Error: missing argument {error}."
    except (ValueError, TypeError, OSError, re.error) as error:
        return f"Error: {error}"
