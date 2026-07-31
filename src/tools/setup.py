"""
Wires the concrete tools (WebSearchTool, FileTools, CodeExecutionTool)
into a single shared ToolRegistry instance, built once at import time.

Responsibility: decide which tools exist and who's allowed to use them.
This is the only file that should import the tool classes directly --
everywhere else (agents) imports `registry` from here instead.

Called by: Researcher, Writer, CodeExecutor (via `registry.invoke(...)`).
Calls: WebSearchTool, FileTools, CodeExecutionTool -- lazily, inside each
wrapper function, so a missing optional package (serpapi, markitdown)
only breaks the one tool that needs it, not the whole registry.
"""
from __future__ import annotations

from src.schemas.models import SpecialistName
from src.tools.registry import ToolRegistry, ToolSpec

registry = ToolRegistry()


def _web_search(query: str, num_results: int = 5):
    from src.tools.web_search import WebSearchTool
    return WebSearchTool().search(query, num_results)


def _write_text(path: str, content: str):
    from src.tools.file_tools import FileTools
    return FileTools.write_text(path, content)


def _run_code(code: str):
    from src.tools.code_execution import CodeExecutionTool
    return CodeExecutionTool().run(code)


registry.register(ToolSpec(
    name="web_search",
    description="Search the web and return simplified results (title/url/snippet).",
    allowed_specialists=[SpecialistName.research],
    func=_web_search,
    rate_limit_per_minute=20,
))

registry.register(ToolSpec(
    name="write_text",
    description="Write text content to a file on disk.",
    allowed_specialists=[SpecialistName.writing],
    func=_write_text,
    rate_limit_per_minute=30,
))

registry.register(ToolSpec(
    name="run_code",
    description="Run a short Python snippet in a subprocess and return stdout/stderr.",
    allowed_specialists=[SpecialistName.code_execution],
    func=_run_code,
    rate_limit_per_minute=15,
))
