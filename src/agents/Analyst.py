"""
Analyst -- the "data_analysis" specialist.

Responsibility: analyze the outputs of upstream subtasks (usually the
Researcher's findings, identified by subtask.depends_on) and extract key
insights. Only handles subtasks routed to it, i.e. where
subtask.assigned_specialist == SpecialistName.data_analysis.

Called by: LangGraph, when dispatching a SubTask assigned to
"data_analysis", after its dependencies have already produced output.
Calls: the llm directly -- no tool yet. The guidelines mention a
database query tool for this kind of work, but it hasn't been built.

TODO (Tool Registry): once src/tools has a database/query tool, wire it
in here the same way Researcher wires in WebSearchTool.
"""
from __future__ import annotations

from src.schemas.models import SubTask


class Analyst:

    def __init__(self, llm):
        self.llm = llm

    def analyze(self, subtask: SubTask, upstream_outputs: dict[str, str]) -> str:
        # upstream_outputs maps a SubTask.id -> that subtask's output.
        # Only pull in the ones this subtask actually depends on.
        context = "\n\n".join(
            f"[{dep_id}]:\n{upstream_outputs.get(dep_id, '')}"
            for dep_id in subtask.depends_on
        )

        prompt = (
            f"Task:\n{subtask.description}\n\n"
            f"Expected format:\n{subtask.expected_output_format}\n\n"
            f"Inputs from previous steps:\n{context}"
        )

        return self.llm.invoke(prompt)
