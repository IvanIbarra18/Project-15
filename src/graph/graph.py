"""
Graph -- wires the agent hierarchy into a runnable LangGraph state machine.

Responsibility: decide the ORDER agents run in (today: a fixed linear
happy path, no retries/branches yet). It never decides WHAT to do --
that's each agent's job. It only calls out to Supervisor / Researcher /
Analyst / Writer / Reviewer and threads their outputs through the shared
AgentState.

Called by: a driver script (e.g. scripts/run_demo.py), which builds the
initial AgentState and calls app.invoke(...).
Calls: Supervisor.create_plan, Researcher.research, Analyst.analyze,
Writer.write, Reviewer.review -- one call per node.

TODO (Phase 1 conditional edges / Phase 3 human-in-the-loop): every edge
below is a fixed add_edge(). Retry-on-failure, "reviewer rejects -> back
to specialist", and escalation-to-human all become
add_conditional_edges() once that logic exists -- not built yet.
"""
from __future__ import annotations

from langgraph.graph import StateGraph, START, END

from src.schemas.models import AgentState, ExecutionPlan, SpecialistName, SubTask
from src.llm.provider import LLMProvider
from src.agents.Supervisor import Supervisor
from src.agents.Researcher import Researcher
from src.agents.Analyst import Analyst
from src.agents.Writer import Writer
from src.agents.Reviewer import Reviewer

# Built once at import time and reused for every task -- same idea as a
# Spring @Service bean: constructed once, injected, reused everywhere.
llm = LLMProvider.get_llm()
supervisor = Supervisor(llm)
researcher = Researcher(llm)
analyst = Analyst(llm)
writer = Writer(llm)
reviewer = Reviewer(llm)


def _find_subtask(plan: ExecutionPlan, specialist: SpecialistName) -> SubTask:
    # NOTE: raises StopIteration if no subtask matches. Fine for the
    # mock plan (always has all three), but a real LLM-generated plan
    # could omit one -- revisit once plans stop being mocked.
    return next(s for s in plan.subtasks if s.assigned_specialist == specialist)


def plan_node(state: AgentState) -> dict:
    plan = supervisor.create_plan(state.request)
    return {"plan": plan}


def research_node(state: AgentState) -> dict:
    subtask = _find_subtask(state.plan, SpecialistName.research)
    output = researcher.research(subtask)
    return {"outputs": {**state.outputs, subtask.id: output}}


def analyze_node(state: AgentState) -> dict:
    subtask = _find_subtask(state.plan, SpecialistName.data_analysis)
    output = analyst.analyze(subtask, state.outputs)
    return {"outputs": {**state.outputs, subtask.id: output}}


def write_node(state: AgentState) -> dict:
    subtask = _find_subtask(state.plan, SpecialistName.writing)
    output = writer.write(subtask, state.outputs)
    return {"outputs": {**state.outputs, subtask.id: output}}


def review_node(state: AgentState) -> dict:
    subtask = _find_subtask(state.plan, SpecialistName.writing)
    result = reviewer.review(subtask, state.outputs[subtask.id])
    return {"review": result}


graph = StateGraph(AgentState)

graph.add_node("plan", plan_node)
graph.add_node("research", research_node)
graph.add_node("analyze", analyze_node)
graph.add_node("write", write_node)
graph.add_node("review", review_node)

graph.add_edge(START, "plan")
graph.add_edge("plan", "research")
graph.add_edge("research", "analyze")
graph.add_edge("analyze", "write")
graph.add_edge("write", "review")
graph.add_edge("review", END)

app = graph.compile()
