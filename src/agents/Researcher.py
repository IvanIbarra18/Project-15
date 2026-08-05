"""
Researcher -- the "research" specialist.

Responsibility: gather background information for a single SubTask.
It only ever handles subtasks routed to it, i.e. where
subtask.assigned_specialist == SpecialistName.research.

Called by: LangGraph, when dispatching a SubTask assigned to "research".
Calls: the shared ToolRegistry (src/tools/setup.py) to run "web_search",
then the llm to turn raw results into the subtask's expected_output_format.

The registry enforces that only "research" may call "web_search", tracks
its rate limit, and logs every call -- Researcher itself doesn't have to
know any of that.
"""
from __future__ import annotations

from src.llm.utils import as_text
from src.schemas.models import SpecialistName, SubTask
from src.tools.setup import registry


class Researcher:

    def __init__(self, llm):
        self.llm = llm

    def research(self, subtask: SubTask) -> str:
        findings = []
        try:
            findings = registry.invoke("web_search", SpecialistName.research, subtask.description)
        except (RuntimeError, ImportError):
            # No SERPAPI_API_KEY configured, or the `serpapi` package
            # isn't installed yet -- degrade gracefully so the rest of
            # the pipeline can still be exercised end-to-end.
            pass

        prompt = (
            f"Task:\n{subtask.description}\n\n"
            f"Expected format:\n{subtask.expected_output_format}\n\n"
            f"Search results (empty if no search tool is configured):\n{findings}"
        )

        return as_text(self.llm.invoke(prompt))
