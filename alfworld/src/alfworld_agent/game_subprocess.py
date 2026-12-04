"""Give each hosted episode a private TextWorld interpreter."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Self

from alfworld_agent.env import EnvError, InadmissibleCommand, Step, View


class SubprocessGame:
    def __init__(self, process: asyncio.subprocess.Process) -> None:
        self._process = process
        self._view: View
        self._won = False

    @classmethod
    async def open(cls, path: Path) -> Self:
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "alfworld_agent.game_worker",
            str(path),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            limit=1024 * 1024,
        )
        game = cls(process)
        try:
            await game._read_view(())
        except BaseException:
            await game.aclose()
            raise
        return game

    @property
    def won(self) -> bool:
        return self._won

    def view(self) -> View:
        return self._view

    async def advance(self, command: str) -> None:
        if not isinstance(command, str) or command not in self._view.admissible_commands:
            raise InadmissibleCommand(repr(command)[:200])
        writer = self._process.stdin
        assert writer is not None
        try:
            writer.write((json.dumps(command) + "\n").encode())
            await writer.drain()
        except (BrokenPipeError, ConnectionResetError) as exc:
            raise EnvError("TextWorld subprocess closed its input") from exc
        await self._read_view(self._view.history, command=command)

    async def _read_view(self, history: tuple[Step, ...], *, command: str | None = None) -> None:
        reader = self._process.stdout
        assert reader is not None
        line = await reader.readline()
        if not line:
            raise EnvError("TextWorld subprocess closed its output before returning a game state")
        state = json.loads(line)
        if "error" in state:
            raise EnvError(state["error"])
        observation = state["observation"]
        if command is not None:
            history = (*history, Step(command, observation))
        self._view = View(
            goal=state["goal"],
            observation=observation,
            history=history,
            admissible_commands=tuple(state["admissible_commands"]),
            step=len(history),
            step_limit=state["step_limit"],
        )
        self._won = state["won"]

    async def aclose(self) -> None:
        process = self._process
        assert process.stdin is not None
        process.stdin.close()
        try:
            await asyncio.wait_for(process.wait(), timeout=2)
        except TimeoutError:
            pass
        finally:
            if process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
                await process.wait()
