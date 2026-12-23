"""Run the upstream CHI-Bench provider world and its MCP tool surface in-process."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from chi_prior_auth.data import ensure_data


# Tool names become `<namespace>__<method>`, valid OpenAI function names.
TOOL_NAME_SEPARATOR = "__"
PDF_ASSETS_DIR = Path(__file__).parent / "pdf_assets"


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]


class World:
    """One task's simulated provider workspace, reachable through the upstream MCP tools."""

    def __init__(self, context: Any, mcp: Any) -> None:
        self._context = context
        self._mcp = mcp

    async def tool_specs(self) -> list[ToolSpec]:
        tools = await self._mcp.list_tools()
        return [ToolSpec(tool.name, tool.description or "", tool.inputSchema) for tool in tools]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        """Call one tool off the event loop; tool errors come back as text for the agent."""
        from mcp.server.fastmcp.exceptions import ToolError

        try:
            result = await asyncio.to_thread(asyncio.run, self._mcp.call_tool(name, arguments))
        except ToolError as error:
            return f"Error: {error}"
        content = result[0] if isinstance(result, tuple) else result
        return "\n".join(getattr(block, "text", "") for block in content)

    def export_state(self) -> dict[str, Any]:
        """The world state the upstream verifier scores, made JSON-safe."""
        from chi_bench.services.service import WorldService

        exported = WorldService(self._context.runtime_dir, _ctx=self._context).export_state()
        return dict(json.loads(json.dumps(exported, default=str)))


def _configure_upstream() -> None:
    os.environ["CHI_BENCH_WORLDS_DIR"] = str(ensure_data() / "shared" / "worlds")
    os.environ["CHI_BENCH_MCP_TOOL_SEP"] = TOOL_NAME_SEPARATOR
    _use_bundled_pdf_assets()
    system_chromium = shutil.which("chromium")
    if system_chromium:
        _use_system_chromium(system_chromium)


def _use_bundled_pdf_assets() -> None:
    from chi_bench.core import pdf
    from jinja2 import FileSystemLoader

    pdf._STYLES_DIR = PDF_ASSETS_DIR / "styles"
    pdf._env.loader = FileSystemLoader(str(PDF_ASSETS_DIR / "templates"))


def _use_system_chromium(executable_path: str) -> None:
    """Render case PDFs with the image's apt Chromium; Playwright has no setting for this."""
    from chi_bench.core.pdf import engine

    async def get_browser() -> Any:
        if engine._browser is None:
            from playwright.async_api import async_playwright

            engine._playwright_instance = await async_playwright().start()
            engine._browser = await engine._playwright_instance.chromium.launch(
                headless=True, executable_path=executable_path
            )
        return engine._browser

    engine._get_browser = get_browser


def _open_context(task_dir: Path, runtime_dir: Path) -> Any:
    _configure_upstream()
    from chi_bench.core.context import ServiceContext

    context = ServiceContext.build(runtime_dir=runtime_dir, fixtures_dir=task_dir / "fixtures")
    context.bootstrap()
    return context


@asynccontextmanager
async def open_world(task_dir: Path, runtime_dir: Path) -> AsyncIterator[World]:
    context = await asyncio.to_thread(_open_context, task_dir, runtime_dir)
    try:
        from chi_bench.mcp.server import build_provider_mcp

        yield World(context, build_provider_mcp(ctx=context))
    finally:
        context.close()
