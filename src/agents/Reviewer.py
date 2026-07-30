"""
Reviewer -- the third layer of the hierarchy, validates specialist output.

Responsibility: decide whether a completed subtask's output is good
enough (approved + quality_score + feedback). It never redoes the work
itself -- if it rejects, LangGraph is the one that routes the subtask
back to its specialist with the feedback attached.

Called by: the LangGraph "review" node, right after a specialist
finishes a subtask.
Calls: the llm via with_structured_output(ReviewResult).

TODO (Phase 3 - human-in-the-loop): the threshold that decides
"approve vs. retry vs. escalate to a human" is a graph-level conditional
edge, not this class's job -- that logic belongs in src/graph, not here.
This class only ever reports a quality_score; it doesn't act on it.
"""
from __future__ import annotations

from src.schemas.models import ReviewResult, SubTask


class Reviewer:

    def __init__(self, llm):
        self.llm = llm

    def review(self, subtask: SubTask, specialist_output: str) -> ReviewResult:
        prompt = (
            f"Subtask:\n{subtask.description}\n\n"
            f"Expected format:\n{subtask.expected_output_format}\n\n"
            f"Specialist output:\n{specialist_output}"
        )

        reviewer = self.llm.with_structured_output(ReviewResult)
        result = reviewer.invoke(prompt)

        # Don't trust the LLM to fill this in correctly -- we already
        # know which subtask we're reviewing, so set it ourselves.
        result.subtask_id = subtask.id

        return result
