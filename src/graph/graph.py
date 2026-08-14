"""
Graph -- wires the agent hierarchy into a runnable LangGraph state machine.

Responsibility: decide the ORDER agents run in, and the RULES for when
to retry, loop back, or escalate. It never decides WHAT to do -- that's
each agent's job. It only calls out to Supervisor / Researcher / Analyst
/ CodeExecutor / Writer / Reviewer and threads their outputs through the
shared AgentState.

Execution order is DYNAMIC, driven by each SubTask's depends_on
(_next_ready_specialist / _route_to_next_or_review): after "plan" and
after every specialist finishes, the router picks whichever pending
subtask's dependencies are already in state.outputs, and runs that
specialist next -- not a fixed research -> analyze -> code_execution ->
write chain like before. Under MockLLM this produces the exact same
order as before (its dependencies already happen to be linear), so
nothing about mock behavior changes; a real LLM's plan can now
genuinely reorder or parallelize-in-sequence based on what it actually
declared as dependent on what. A dependency on a subtask id that isn't
in the plan (hallucinated) is dropped rather than waited on. A genuine
cycle (A needs B, B needs A) can't deadlock the graph -- it gets logged
to working memory as skipped and the run proceeds to review with
whatever output does exist.

Known limitation, not fixed here: this still assumes at most ONE
subtask per specialist (four total) -- _find_subtask always grabs the
first match. A plan with two "research" subtasks would silently only
ever run the first one. Handling that would mean specialist nodes
looping over every ready subtask assigned to them, not just one; left
as future work.

Called by: a driver script (e.g. scripts/run_demo.py), which builds the
initial AgentState and calls app.invoke(...).
Calls: Supervisor.create_plan, Researcher.research, Analyst.analyze,
CodeExecutor.execute, Writer.write, Reviewer.review -- one call per node.

Memory (Phase 2, src/memory/): plan_node opens a working-memory record
for state.task_id and every specialist node writes its output/error
into it as it runs; consolidate_node (new, sits between "review" and
END on the happy path) embeds a summary of the whole run into
long-term memory and clears the working-memory record. Supervisor
itself queries long-term memory before planning -- see
Supervisor._build_memory_context.

Conditional edges (Phase 1 point 4 / Phase 3 human-in-the-loop):
  - low plan confidence -> escalate (stub node, Phase 3 will replace it
    with a real approval-queue pause)
  - a specialist node raises an exception -> retry itself, up to
    MAX_SPECIALIST_RETRIES times, then give up and record the failure
    as that subtask's output instead of crashing the whole run
  - the reviewer rejects the Writer's output -> loop back to "write",
    up to MAX_REVIEW_RETRIES times, then give up and proceed anyway
  - the reviewer sets needs_human_verification=True (unverified factual
    claims -- prices, specs, dates -- independent of approved) -> escalate,
    same stub node as low-confidence, with escalation_reason set so it's
    clear which trigger fired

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
  - needs_human_verification also never fires under mock: _mock_review
    always sets it to False, same "never escalates by construction"
    invariant as the confidence check above.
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
from src.memory import long_term_memory, working_memory
from src.tools.setup import registry

# Built once at import time and reused for every task -- same idea as a
# Spring @Service bean: constructed once, injected, reused everywhere.
llm = LLMProvider.get_llm()
supervisor = Supervisor(llm, long_term_memory=long_term_memory)
researcher = Researcher(llm)
analyst = Analyst(llm)
code_executor = CodeExecutor(llm)
writer = Writer(llm)
reviewer = Reviewer(llm)

MAX_SPECIALIST_RETRIES = 2
MAX_REVIEW_RETRIES = 1
CONFIDENCE_ESCALATION_THRESHOLD = 0.5

# The node name each specialist runs as. Used both to look up "what
# comes next" and as the path_map LangGraph needs for conditional edges.
_SPECIALIST_NODES = {
    SpecialistName.research: "research",
    SpecialistName.data_analysis: "analyze",
    SpecialistName.code_execution: "code_execution",
    SpecialistName.writing: "write",
}

_ROUTE_MAP = {
    "escalate": "escalate",
    "research": "research",
    "analyze": "analyze",
    "code_execution": "code_execution",
    "write": "write",
    "review": "review",
}


def _with_retry(retry_target: str) -> dict:
    # Each specialist's own conditional edges need "retry" to point
    # back at ITSELF, on top of the shared next-node map.
    return {**_ROUTE_MAP, "retry": retry_target}


def _find_subtask(plan: ExecutionPlan, specialist: SpecialistName) -> Optional[SubTask]:
    # Returns None if the plan simply didn't ask for this specialist --
    # a real LLM won't always use all four, unlike the old hardcoded
    # mock plan. Callers must handle None by skipping, not crashing.
    return next((s for s in plan.subtasks if s.assigned_specialist == specialist), None)


def _next_ready_specialist(state: AgentState) -> Optional[SpecialistName]:
    """
    The actual scheduler: picks the next subtask whose dependencies are
    already satisfied -- i.e. every id in its depends_on already has an
    entry in state.outputs -- skipping subtasks that are already done.
    Replaces the old fixed research -> analyze -> code_execution ->
    write chain, which ignored depends_on entirely.

    A dependency id that doesn't match any real subtask in the plan
    (the LLM can hallucinate these) is dropped rather than waited on,
    so it can never block progress forever.
    """
    if state.plan is None:
        return None
    done_ids = set(state.outputs.keys())
    real_ids = {s.id for s in state.plan.subtasks}
    for subtask in state.plan.subtasks:
        if subtask.id in done_ids:
            continue
        if subtask.assigned_specialist not in _SPECIALIST_NODES:
            continue  # not one of the 4 specialists this graph knows how to run
        deps = [d for d in subtask.depends_on if d in real_ids]
        if all(d in done_ids for d in deps):
            return subtask.assigned_specialist
    return None


def _route_to_next_or_review(state: AgentState) -> str:
    next_specialist = _next_ready_specialist(state)
    if next_specialist is not None:
        return _SPECIALIST_NODES[next_specialist]

    # Nothing ready. If subtasks are still pending, they never became
    # ready -- almost always a circular dependency (A needs B, B needs
    # A). Don't deadlock: log it and move on to review with whatever
    # output exists so far, same as any other gap in the plan.
    done_ids = set(state.outputs.keys())
    stuck = [
        s.id for s in state.plan.subtasks
        if s.id not in done_ids and s.assigned_specialist in _SPECIALIST_NODES
    ] if state.plan else []
    if stuck:
        working_memory.log_error(
            state.task_id,
            f"{len(stuck)} subtask(s) never became ready (likely a circular "
            f"or unresolved dependency) and were skipped: {stuck}",
        )
    return "review"


def plan_node(state: AgentState) -> dict:
    # Opens this task's working-memory record (Phase 2 point 1), then
    # asks the Supervisor to plan -- which itself queries long-term
    # memory for similar past tasks before it prompts the llm
    # (Phase 2 point 3, see Supervisor._build_memory_context).
    working_memory.start(state.task_id, state.request)
    plan = supervisor.create_plan(state.request, user_id=state.user_id)
    working_memory.set_plan(state.task_id, {
        "subtasks": [s.description for s in plan.subtasks],
        "confidence": plan.confidence,
    })
    return {"plan": plan}


def route_after_plan(state: AgentState) -> str:
    if state.plan.confidence < CONFIDENCE_ESCALATION_THRESHOLD:
        return "escalate"
    return _route_to_next_or_review(state)


def escalate_node(state: AgentState) -> dict:
    # Stub: Phase 3 replaces this with a real approval-queue pause
    # (package context, notify a human, wait for approve/reject/modify).
    # The task never finished, so there's no outcome worth remembering
    # long-term -- just free the working-memory scratch space for it.
    if state.review is not None and state.review.needs_human_verification:
        reason = "reviewer flagged unverified factual claims"
    elif state.plan is not None and state.plan.confidence < CONFIDENCE_ESCALATION_THRESHOLD:
        reason = "low plan confidence"
    else:
        reason = "escalated"
    working_memory.clear(state.task_id)
    return {"escalated": True, "escalation_reason": reason}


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
            working_memory.add_output(state.task_id, subtask.id, output)
            return {"outputs": {**state.outputs, subtask.id: output}, "error": None}
        except Exception as exc:
            working_memory.log_error(state.task_id, f"{specialist.value}/{subtask.id}: {exc}")
            if retry_count >= MAX_SPECIALIST_RETRIES:
                fallback = f"[gave up after {retry_count} retries: {exc}]"
                working_memory.add_output(state.task_id, subtask.id, fallback)
                return {"outputs": {**state.outputs, subtask.id: fallback}, "error": None}
            return {
                "retries": {**state.retries, subtask.id: retry_count + 1},
                "error": str(exc),
            }
    return node


def route_after_specialist(state: AgentState) -> str:
    if state.error:
        return "retry"
    return _route_to_next_or_review(state)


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
    if state.review.needs_human_verification:
        # Independent of approved -- good writing can still be full of
        # unverified numbers. Always send this to a human, don't let a
        # high quality_score wave it straight through.
        return "escalate"
    if state.review.approved:
        return "approved"
    if state.retries.get("review", 0) > MAX_REVIEW_RETRIES:
        return "approved"  # give up gracefully instead of looping forever
    return "rejected"


def consolidate_node(state: AgentState) -> dict:
    """
    Runs once, right before the task ends successfully. Closes the
    loop on Phase 2 point 2: extract what happened (approach, tools,
    outcome) and embed it into long-term memory, then free this task's
    working-memory record now that nothing needs it anymore.

    Only persists to long-term memory if a Reviewer actually approved
    the result. If no "writing" subtask existed, there was never a
    Reviewer pass -- state.review is None -- and previously that got
    treated as "succeeded" by default, which meant unreviewed (and
    potentially wrong) runs were being remembered as trustworthy
    precedent for future planning. Now: no review, no memory.
    """
    working_memory.clear(state.task_id)

    reviewed_and_approved = state.review is not None and state.review.approved
    if not reviewed_and_approved:
        return {}

    specialists_used = [s.assigned_specialist.value for s in state.plan.subtasks] if state.plan else []
    tools_used = sorted({entry.tool_name for entry in registry.logs})

    summary = (
        f"Request: {state.request}. "
        f"Specialists used: {', '.join(specialists_used) or 'none'}. "
        f"Tools called: {', '.join(tools_used) or 'none'}. "
        f"Outcome: succeeded."
    )
    long_term_memory.store_task(
        user_id=state.user_id,
        request=state.request,
        specialists_used=specialists_used,
        tools_used=tools_used,
        succeeded=True,
        summary=summary,
    )
    return {}


graph = StateGraph(AgentState)

graph.add_node("plan", plan_node)
graph.add_node("escalate", escalate_node)
graph.add_node("research", research_node)
graph.add_node("analyze", analyze_node)
graph.add_node("code_execution", code_execution_node)
graph.add_node("write", write_node)
graph.add_node("review", review_node)
graph.add_node("consolidate", consolidate_node)

graph.add_edge(START, "plan")
graph.add_conditional_edges("plan", route_after_plan, _ROUTE_MAP)
graph.add_edge("escalate", END)

graph.add_conditional_edges("research", route_after_specialist, _with_retry("research"))
graph.add_conditional_edges("analyze", route_after_specialist, _with_retry("analyze"))
graph.add_conditional_edges("code_execution", route_after_specialist, _with_retry("code_execution"))
graph.add_conditional_edges("write", route_after_specialist, _with_retry("write"))

graph.add_conditional_edges(
    "review", route_after_review, {"approved": "consolidate", "rejected": "write", "escalate": "escalate"}
)
graph.add_edge("consolidate", END)

app = graph.compile()
