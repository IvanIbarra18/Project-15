"""
Graph -- wires the agent hierarchy into a runnable LangGraph state machine.

Responsibility: decide the ORDER agents run in, and the RULES for when
to retry, loop back, or escalate. It never decides WHAT to do -- that's
each agent's job. It only calls out to Supervisor / Researcher / Analyst
/ CodeExecutor / Writer / Reviewer and threads their outputs through the
shared AgentState.

Called by: a driver script (e.g. scripts/run_demo.py), which builds the
initial AgentState and calls app.invoke(...).
Calls: Supervisor.create_plan, Researcher.research, Analyst.analyze,
CodeExecutor.execute, Writer.write, Reviewer.review -- one call per node.

Conditional edges (Phase 1 point 4 / Phase 3 human-in-the-loop):
  - low plan confidence -> escalate (stub node, Phase 3 will replace it
    with a real approval-queue pause)
  - a specialist node raises an exception -> retry itself, up to
    MAX_SPECIALIST_RETRIES times, then give up and record the failure
    as that subtask's output instead of crashing the whole run
  - the reviewer rejects the Writer's output -> loop back to "write",
    up to MAX_REVIEW_RETRIES times, then give up and proceed anyway

Tuned for today's MockLLM:
  - the confidence check NEVER escalates under mock, by construction:
    _mock_plan hardcodes confidence=0.75, well above the 0.5 threshold.
  - the retry-on-failure check NEVER retries under mock, by
    construction: nothing in Researcher/Analyst/CodeExecutor/Writer
    raises under MockLLM (Researcher already swallows its own tool
    errors), so `state.error` never becomes truthy.
  - the reviewer-reject loop is the one exception: _mock_review's
    approval depends on whether the text it sees contains "error", so
    it COULD reject in theory (e.g. if a real Python traceback from
    CodeExecutor leaked all the way through). In practice this is very
    unlikely to happen -- MockLLM.invoke only echoes the first 200
    characters of its prompt, and by the time the Writer's prompt
    reaches the code-execution output, it's almost always already past
    that cutoff. The MAX_REVIEW_RETRIES cap exists as a safety net for
    the rare case it does happen, so the run still finishes instead of
    looping.
"""
from __future__ import annotations

from typing import Callable, Optional

from langgraph.graph import StateGraph, START, END

from src.schemas.models import AgentState, ExecutionPlan, SpecialistName, SubTask
from src.llm.provider import LLMProvider
from src.agents.Supervisor import Supervisor
from src.agents.Researcher import Researcher
from src.agents.Analyst import Analyst
from src.agents.CodeExecutor import CodeExecutor
from src.agents.Writer import Writer
from src.agents.Reviewer import Reviewer

# Built once at import time and reused for every task -- same idea as a
# Spring @Service bean: constructed once, injected, reused everywhere.
llm = LLMProvider.get_llm()
supervisor = Supervisor(llm)
researcher = Researcher(llm)
analyst = Analyst(llm)
code_executor = CodeExecutor(llm)
writer = Writer(llm)
reviewer = Reviewer(llm)

MAX_SPECIALIST_RETRIES = 2
MAX_REVIEW_RETRIES = 1
CONFIDENCE_ESCALATION_THRESHOLD = 0.5


def _find_subtask(plan: ExecutionPlan, specialist: SpecialistName) -> Optional[SubTask]:
    # Returns None if the plan simply didn't ask for this specialist --
    # a real LLM won't always use all four, unlike the old hardcoded
    # mock plan. Callers must handle None by skipping, not crashing.
    return next((s for s in plan.subtasks if s.assigned_specialist == specialist), None)


def plan_node(state: AgentState) -> dict:
    plan = supervisor.create_plan(state.request)
    return {"plan": plan}


def route_after_plan(state: AgentState) -> str:
    if state.plan.confidence < CONFIDENCE_ESCALATION_THRESHOLD:
        return "escalate"
    return "continue"


def escalate_node(state: AgentState) -> dict:
    # Stub: Phase 3 replaces this with a real approval-queue pause
    # (package context, notify a human, wait for approve/reject/modify).
    return {"escalated": True}


def _make_specialist_node(specialist: SpecialistName, run: Callable[[SubTask, dict], str]):
    """
    Factory shared by all four specialist nodes: find the right subtask,
    run it, and track retries on failure -- instead of letting an
    exception crash the whole graph.
    """
    def node(state: AgentState) -> dict:
        subtask = _find_subtask(state.plan, specialist)
        if subtask is None:
            # This plan doesn't need this specialist -- nothing to do,
            # move on. Don't touch `error` so route_after_specialist
            # treats this exactly like a normal success.
            return {}
        retry_count = state.retries.get(subtask.id, 0)
        try:
            output = run(subtask, state.outputs)
            return {"outputs": {**state.outputs, subtask.id: output}, "error": None}
        except Exception as exc:
            if retry_count >= MAX_SPECIALIST_RETRIES:
                fallback = f"[gave up after {retry_count} retries: {exc}]"
                return {"outputs": {**state.outputs, subtask.id: fallback}, "error": None}
            return {
                "retries": {**state.retries, subtask.id: retry_count + 1},
                "error": str(exc),
            }
    return node


def route_after_specialist(state: AgentState) -> str:
    return "retry" if state.error else "continue"


research_node = _make_specialist_node(
    SpecialistName.research, lambda subtask, outputs: researcher.research(subtask)
)
analyze_node = _make_specialist_node(
    SpecialistName.data_analysis, lambda subtask, outputs: analyst.analyze(subtask, outputs)
)
code_execution_node = _make_specialist_node(
    SpecialistName.code_execution, lambda subtask, outputs: code_executor.execute(subtask, outputs)
)
write_node = _make_specialist_node(
    SpecialistName.writing, lambda subtask, outputs: writer.write(subtask, outputs)
)


def review_node(state: AgentState) -> dict:
    subtask = _find_subtask(state.plan, SpecialistName.writing)
    if subtask is None or subtask.id not in state.outputs:
        # Nothing to review -- either the plan skipped "writing", or it
        # hasn't produced output yet. Either way, don't crash.
        return {"review": None}
    result = reviewer.review(subtask, state.outputs[subtask.id])
    review_attempts = state.retries.get("review", 0)
    return {
        "review": result,
        "retries": {**state.retries, "review": review_attempts + 1},
    }


def route_after_review(state: AgentState) -> str:
    if state.review is None:
        return "approved"  # nothing to review -- just finish
    if state.review.approved:
        return "approved"
    if state.retries.get("review", 0) > MAX_REVIEW_RETRIES:
        return "approved"  # give up gracefully instead of looping forever
    return "rejected"


graph = StateGraph(AgentState)

graph.add_node("plan", plan_node)
graph.add_node("escalate", escalate_node)
graph.add_node("research", research_node)
graph.add_node("analyze", analyze_node)
graph.add_node("code_execution", code_execution_node)
graph.add_node("write", write_node)
graph.add_node("review", review_node)

graph.add_edge(START, "plan")
graph.add_conditional_edges("plan", route_after_plan, {"escalate": "escalate", "continue": "research"})
graph.add_edge("escalate", END)

graph.add_conditional_edges("research", route_after_specialist, {"retry": "research", "continue": "analyze"})
graph.add_conditional_edges("analyze", route_after_specialist, {"retry": "analyze", "continue": "code_execution"})
graph.add_conditional_edges("code_execution", route_after_specialist, {"retry": "code_execution", "continue": "write"})
graph.add_conditional_edges("write", route_after_specialist, {"retry": "write", "continue": "review"})

graph.add_conditional_edges("review", route_after_review, {"approved": END, "rejected": "write"})

app = graph.compile()
