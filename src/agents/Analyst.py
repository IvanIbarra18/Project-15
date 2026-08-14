"""
Analyst -- the "data_analysis" specialist.

Responsibility: analyze the outputs of upstream subtasks (usually the
Researcher's findings, identified by subtask.depends_on), pull in any
relevant local data, and extract key insights. Only handles subtasks
routed to it, i.e. where subtask.assigned_specialist == SpecialistName.data_analysis.

Called by: LangGraph, when dispatching a SubTask assigned to
"data_analysis", after its dependencies have already produced output.
Calls: the shared ToolRegistry (src/tools/setup.py) to run
"database_query", then the llm to synthesize everything. The registry
enforces that only "data_analysis" may call "database_query", tracks
its rate limit, and logs every call.
"""
from __future__ import annotations

from src.llm.utils import as_text
from src.schemas.models import SpecialistName, SubTask
from src.tools.setup import registry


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

        db_facts = []
        try:
            db_facts = registry.invoke(
                "database_query",
                SpecialistName.data_analysis,
                "SELECT name, value FROM metrics",
            )
        except Exception:
            # No local data available for some reason -- degrade
            # gracefully, same pattern as Researcher with web_search.
            pass

        prompt = (
            f"Task:\n{subtask.description}\n\n"
            f"Expected format:\n{subtask.expected_output_format}\n\n"
            f"Inputs from previous steps:\n{context}\n\n"
            f"Data from the local database (a small generic test dataset -- "
            f"NOT a live market/pricing feed, and may be unrelated to this "
            f"task):\n{db_facts}\n\n"
            f"If this task asks for real-world figures (prices, specs, "
            f"availability, dates) that aren't actually backed by the "
            f"database above or the inputs above, do not invent specific "
            f"numbers from memory. Say plainly that no verified real-time "
            f"source was consulted for those figures, and mark them as "
            f"unverified/approximate instead of stating them as fact."
        )

        return as_text(self.llm.invoke(prompt))
