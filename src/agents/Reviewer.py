"""
Reviewer -- the third layer of the hierarchy, validates specialist output.

Responsibility: decide whether a completed subtask's output is good
enough (approved + quality_score + feedback) AND, separately, whether
it makes factual claims that need a human's eyes before anyone trusts
them (needs_human_verification). Those are two different questions --
well-written text can still be full of unverified numbers. It never
redoes the work itself -- if it rejects, LangGraph is the one that
routes the subtask back to its specialist with the feedback attached;
if it flags needs_human_verification, LangGraph routes to escalate_node
instead, regardless of approved (see route_after_review in graph.py).

Called by: the LangGraph "review" node, right after a specialist
finishes a subtask.
Calls: the llm via with_structured_output(ReviewResult).

This class only ever reports its judgment (approved / quality_score /
needs_human_verification); it never acts on it -- routing based on
that judgment is a graph-level concern, not this class's job.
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
            f"Specialist output:\n{specialist_output}\n\n"
            f"Judge two separate things. First, quality/format: does this "
            f"satisfy the subtask and the expected format? Set approved, "
            f"feedback, and quality_score on a 0.0-1.0 scale (0.0 = unusable, "
            f"1.0 = perfect). Second, factual risk: set "
            f"needs_human_verification=true if the output states specific "
            f"factual claims -- prices, specifications, dates, statistics -- "
            f"without citing where they came from. A well-written output "
            f"can still need_human_verification=true; those are independent "
            f"judgments, not the same score."
        )

        reviewer = self.llm.with_structured_output(ReviewResult)
        result = reviewer.invoke(prompt)

        # Don't trust the LLM to fill this in correctly -- we already
        # know which subtask we're reviewing, so set it ourselves.
        result.subtask_id = subtask.id

        return result
