"""
Researcher -- the "research" specialist.

Responsibility: gather background information for a single SubTask.
It only ever handles subtasks routed to it, i.e. where
subtask.assigned_specialist == SpecialistName.research.

Called by: LangGraph, when dispatching a SubTask assigned to "research"
(dispatch logic not built yet).
Calls: WebSearchTool (src/tools/web_search.py) to look things up, then
the llm to turn raw results into the subtask's expected_output_format.

TODO (Tool Registry): this imports WebSearchTool directly. Once the
formal Tool Registry exists (name/schema/rate-limits/logging per
specialist, per the Phase 1 guidelines), this should ask the registry
for its allowed tools instead of importing them by hand.
"""
from __future__ import annotations

from typing import Any

from src.schemas.models import SubTask


class Researcher:

    def __init__(self, llm, search_tool: Any = None):
        self.llm = llm
        # Not constructed eagerly: building a WebSearchTool raises if
        # SERPAPI_API_KEY isn't set, and importing it raises if the
        # `serpapi` package isn't installed. Neither should happen just
        # from building a Researcher.
        self.search_tool = search_tool

    def research(self, subtask: SubTask) -> str:
        findings = []
        try:
            if self.search_tool is not None:
                tool = self.search_tool
            else:
                from src.tools.web_search import WebSearchTool
                tool = WebSearchTool()
            findings = tool.search(subtask.description)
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

        return self.llm.invoke(prompt)
