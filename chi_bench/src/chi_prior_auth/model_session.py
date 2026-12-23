"""One agent conversation with the model, over the Responses API or Chat Completions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from beaker.sdk.utils import to_json_safe
from beaker.tracing import current_trace
from openai import AsyncOpenAI


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ModelReply:
    text: str | None
    tool_calls: list[ToolCall]


class ModelSession(Protocol):
    """Keeps the message history; the agent loop only adds messages and asks for the next reply."""

    def add_message(self, role: str, content: str) -> None: ...

    def add_tool_output(self, call_id: str, output: str) -> None: ...

    async def next_reply(self, tools: list[dict[str, Any]]) -> ModelReply: ...


class ResponsesSession:
    """The default path: GPT-6 Luna can only reason between tool calls through the Responses API."""

    def __init__(self, client: AsyncOpenAI, model: str, reasoning_effort: str) -> None:
        self._client = client
        self._model = model
        self._reasoning_effort = reasoning_effort
        self._items: list[Any] = []

    def add_message(self, role: str, content: str) -> None:
        self._items.append({"role": role, "content": content})

    def add_tool_output(self, call_id: str, output: str) -> None:
        self._items.append({"type": "function_call_output", "call_id": call_id, "output": output})

    async def next_reply(self, tools: list[dict[str, Any]]) -> ModelReply:
        response_tools: list[Any] = [{"type": "function", "strict": False, **tool} for tool in tools]
        reasoning: Any = {"effort": self._reasoning_effort}
        with current_trace().model_call(
            operation="responses",
            provider="openai",
            model=self._model,
            input_messages=self._items,
            server_address=self._client.base_url.host,
        ) as call:
            response = await self._client.responses.create(
                model=self._model,
                input=self._items,
                tools=response_tools,
                reasoning=reasoning,
                store=False,
                include=["reasoning.encrypted_content"],
            )
            call.output(to_json_safe(response.model_dump(mode="json")))
        if response.status != "completed":
            raise RuntimeError(f"Model response ended as {response.status}: {response.incomplete_details}")
        self._items += [item.model_dump(mode="json", exclude_none=True) for item in response.output]
        return ModelReply(
            text=response.output_text or None,
            tool_calls=[
                ToolCall(item.call_id, item.name, item.arguments)
                for item in response.output
                if item.type == "function_call"
            ],
        )


class ChatSession:
    """The path for a selected model: Beaker's inference gateway serves rollouts over Chat Completions."""

    def __init__(self, client: AsyncOpenAI, model: str) -> None:
        self._client = client
        self._model = model
        self._messages: list[Any] = []

    def add_message(self, role: str, content: str) -> None:
        self._messages.append({"role": role, "content": content})

    def add_tool_output(self, call_id: str, output: str) -> None:
        self._messages.append({"role": "tool", "tool_call_id": call_id, "content": output})

    async def next_reply(self, tools: list[dict[str, Any]]) -> ModelReply:
        chat_tools: list[Any] = [{"type": "function", "function": tool} for tool in tools]
        with current_trace().model_call(
            operation="chat.completions",
            provider="openai",
            model=self._model,
            input_messages=self._messages,
            server_address=self._client.base_url.host,
        ) as call:
            response = await self._client.chat.completions.create(
                model=self._model, messages=self._messages, tools=chat_tools
            )
            call.output(to_json_safe(response.model_dump(mode="json")))
        message = response.choices[0].message
        self._messages.append(message.model_dump(mode="json", exclude_none=True))
        return ModelReply(
            text=message.content,
            tool_calls=[
                ToolCall(tool_call.id, tool_call.function.name, tool_call.function.arguments)
                for tool_call in message.tool_calls or []
                if tool_call.type == "function"
            ],
        )
