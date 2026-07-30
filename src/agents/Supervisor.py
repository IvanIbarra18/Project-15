"""
Supervisor -- decomposes an incoming request into an ExecutionPlan.

Responsibility: decide WHAT the plan is (subtasks, their assigned
specialist, dependencies, confidence). It does not execute any subtask
itself, and it does not decide WHEN each subtask runs -- that routing is
LangGraph's job, based on `plan.subtasks[i].depends_on`.

Called by: the LangGraph "plan" node (not built yet).
Calls: the llm it was constructed with (real or MockLLM, chosen by
LLMProvider) via with_structured_output(ExecutionPlan).

TODO (Phase 2 - memory): before building the prompt, query ChromaDB
long-term memory for similar past requests, approaches that worked, and
user preferences, then inject them here -- see guidelines "memory
retrieval for planning". Left as a comment below, not implemented yet.
"""
from __future__ import annotations

from src.schemas.models import ExecutionPlan


class Supervisor:

    def __init__(self, llm):
        self.llm = llm

    def create_plan(self, request: str) -> ExecutionPlan:
        # TODO: once ChromaDB memory exists, prepend retrieved memories:
        #   prompt = f"Relevant past tasks:\n{memories}\n\nRequest:\n{request}"
        # For now the mock/real LLM only sees the raw request.
        prompt = f"Request:\n{request}"

        planner = self.llm.with_structured_output(ExecutionPlan)
        plan = planner.invoke(prompt)

        return plan
