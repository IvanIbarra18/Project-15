"""
Writer -- the "writing" specialist.

Responsibility: combine the outputs of upstream subtasks (research +
analysis, identified by subtask.depends_on) into a single polished piece
of writing. Only handles subtasks routed to it, i.e. where
subtask.assigned_specialist == SpecialistName.writing.

Called by: LangGraph, when dispatching a SubTask assigned to "writing" --
usually the last subtask in a plan, since it depends on the others.
Calls: the llm directly. Optionally uses the shared ToolRegistry to run
"write_text" and persist the final draft to disk (e.g. for a later
"delivery" step). The registry enforces that only "writing" may call
"write_text", tracks its rate limit, and logs every call.
"""
from __future__ import annotations

from src.llm.utils import as_text
from src.schemas.models import SpecialistName, SubTask
from src.tools.setup import registry


class Writer:

    def __init__(self, llm):
        self.llm = llm

    def write(self, subtask: SubTask, upstream_outputs: dict[str, str]) -> str:
        context = "\n\n".join(
            f"[{dep_id}]:\n{upstream_outputs.get(dep_id, '')}"
            for dep_id in subtask.depends_on
        )

        prompt = (
            f"Task:\n{subtask.description}\n\n"
            f"Expected format:\n{subtask.expected_output_format}\n\n"
            f"Material to draw from:\n{context}"
        )

        return as_text(self.llm.invoke(prompt))

    def save(self, path: str, content: str) -> None:
        """Optional: persist the final draft to disk via the registry."""
        registry.invoke("write_text", SpecialistName.writing, path, content)
