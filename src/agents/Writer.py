"""
Writer -- the "writing" specialist.

Responsibility: combine the outputs of upstream subtasks (research +
analysis, identified by subtask.depends_on) into a single polished piece
of writing. Only handles subtasks routed to it, i.e. where
subtask.assigned_specialist == SpecialistName.writing.

Called by: LangGraph, when dispatching a SubTask assigned to "writing" --
usually the last subtask in a plan, since it depends on the others.
Calls: the llm directly. Optionally uses FileTools to persist the final
draft to disk (e.g. for a later "delivery" step).
"""
from __future__ import annotations

from src.schemas.models import SubTask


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

        return self.llm.invoke(prompt)

    def save(self, path: str, content: str) -> None:
        """Optional: persist the final draft to disk via FileTools."""
        from src.tools.file_tools import FileTools  # local import: keeps
        # the `markitdown` dependency optional for anyone who never calls save()
        FileTools.write_text(path, content)
