"""
Supervisor -- decomposes an incoming request into an ExecutionPlan.

Responsibility: decide WHAT the plan is (subtasks, their assigned
specialist, dependencies, confidence). It does not execute any subtask
itself, and it does not decide WHEN each subtask runs -- that routing is
LangGraph's job, based on `plan.subtasks[i].depends_on`.

Called by: the LangGraph "plan" node (src/graph/graph.py).
Calls: the llm it was constructed with (real or MockLLM, chosen by
LLMProvider) via with_structured_output(ExecutionPlan); optionally
LongTermMemory (src/memory/long_term.py) first, to pull similar past
tasks into the planning prompt.
"""
from __future__ import annotations

from src.schemas.models import ExecutionPlan

# The memory context injected below (src/memory/long_term.py) is built
# from a hardcoded English template (see graph.py's consolidate_node),
# regardless of what language the original request was in. Without this
# instruction, a Spanish request that retrieves an English memory can
# come back with an English plan -- observed for real in testing. This
# is plain text prepended to the prompt, not a real system message,
# so it works identically against MockLLM (which only accepts a string)
# and a real chat model.
LANGUAGE_INSTRUCTION = (
    "Always respond in the same language as the request below, even if "
    "any reference material above it is written in a different language.\n\n"
)

# Phase 3 escalation trigger #2 (sensitive operations). This is the one
# place in the whole codebase where an agent is told about a concept
# that exists for the SYSTEM's benefit, not the task's -- every other
# instruction in every agent's prompt (grounding, honesty, format) is
# about doing the task correctly. This one exists purely so graph.py's
# plan_node has something to check. Without it, the Supervisor has no
# way to know "sensitive" is even a thing it should be watching for.
SENSITIVE_OPS_INSTRUCTION = (
    "If satisfying this request would involve any of the following, set "
    "involves_sensitive_operations=true on the plan and briefly say why "
    "in sensitivity_reason: moving money or making a purchase; deleting "
    "or overwriting existing data; sending a message, email, or post "
    "that a real person or external system would actually receive or "
    "see; or any other action that can't be undone once taken. If none "
    "of those apply, leave involves_sensitive_operations=false.\n\n"
)


class Supervisor:

    def __init__(self, llm, long_term_memory=None):
        self.llm = llm
        self.long_term_memory = long_term_memory

    def create_plan(self, request: str, user_id: str = "default_user") -> ExecutionPlan:
        memory_context = self._build_memory_context(request, user_id)
        prompt = f"{LANGUAGE_INSTRUCTION}{SENSITIVE_OPS_INSTRUCTION}{memory_context}Request:\n{request}"

        planner = self.llm.with_structured_output(ExecutionPlan)
        plan = planner.invoke(prompt)

        return plan

    def _build_memory_context(self, request: str, user_id: str) -> str:
        if self.long_term_memory is None or not self.long_term_memory.available:
            return ""

        memories = self.long_term_memory.query_similar(request, user_id=user_id, n_results=3)
        if not memories:
            return ""

        lines = [f"- {m['summary']}" for m in memories]
        return "Relevant past tasks (use these to inform this plan):\n" + "\n".join(lines) + "\n\n"
