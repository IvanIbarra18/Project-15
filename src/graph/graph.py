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

Escalation triggers (Phase 3 human-in-the-loop), five total. Each is
detected by whichever NODE first has enough information to know it
fired, and that node sets state.escalation_reason directly -- escalate_node
itself doesn't infer anything anymore, it just reads whatever reason is
already there:
  1. low plan confidence (plan_node)
  2. plan involves a sensitive operation -- money, deleting data,
     external communications, anything irreversible (plan_node; the
     Supervisor itself decides this, see Supervisor.SENSITIVE_OPS_INSTRUCTION)
  3. a specialist fails MAX_SPECIALIST_RETRIES times in a row on the
     same subtask (_make_specialist_node's give-up branch) -- used to
     silently ship a "[gave up...]" fallback string instead; now escalates
  4. review_node: needs_human_verification, OR quality_score below
     QUALITY_SCORE_ESCALATION_THRESHOLD, OR force_human_review echoed
     back -- all three fire immediately, no retry-then-give-up first.
     needs_human_verification/quality-too-low are treated as a
     different kind of failure than an ordinary rejection: a blind
     rewrite loop won't fix "the numbers aren't grounded" or "this is
     just bad," so don't waste retries on it, get a human.
  5. force_human_review (AgentState field, set by the CALLER --
     e.g. run_demo.py's --review flag -- not inferred by any LLM).
     Checked in review_node rather than plan_node so the human sees a
     finished draft, not an empty plan.

escalate_node now actually pauses the run rather than ending it --
interrupt() (see its docstring) suspends the graph, checkpointed under
thread_id == state.task_id via MemorySaver, until someone resumes it
with Command(resume=decision). Still not the full picture: no granular
approval levels yet (decision is just a raw string, not acted on), and
MemorySaver only survives within one process -- walking away and
resuming from a separate script later needs a persistent checkpointer,
left for the review-interface piece.

The normal per-subtask retry loops (a specialist exception, or the
reviewer's ordinary approved=False rejection) are unchanged: retry up
to a cap, then give up and proceed rather than escalate -- those stay
"softer" failures on purpose, distinct from the five triggers above.

Tuned for today's MockLLM -- none of the five fire under mock unless
force_human_review is passed in explicitly:
  - confidence: _mock_plan hardcodes confidence=0.75, well above 0.5.
  - sensitive operations: _mock_plan never sets
    involves_sensitive_operations (defaults to False).
  - specialist-fails-twice: nothing in Researcher/Analyst/CodeExecutor/
    Writer raises under MockLLM, so retry_count never reaches the cap.
  - needs_human_verification: _mock_review always sets it False.
  - quality_score: _mock_review's 0.3/0.8 placeholders (see mock.py)
    both sit above QUALITY_SCORE_ESCALATION_THRESHOLD (0.2) on purpose.
  - force_human_review: the one trigger that's deterministic rather
    than LLM-inferred, so it DOES fire under mock too if you pass it.
"""
from __future__ import annotations

import logging
import os
import warnings
from typing import Callable, Optional

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt

from src.schemas.models import AgentState, ApprovalLevel, ExecutionPlan, SpecialistName, SubTask
from src.llm.provider import LLMProvider
from src.agents.Supervisor import Supervisor
from src.agents.Researcher import Researcher
from src.agents.Analyst import Analyst
from src.agents.CodeExecutor import CodeExecutor
from src.agents.Writer import Writer
from src.agents.Reviewer import Reviewer
from src.memory import long_term_memory, working_memory
from src.tools.setup import registry

# langgraph-checkpoint's serializer emits a noisy warning every time it
# deserializes one of our custom Pydantic models/Enums from a checkpoint
# (SpecialistName, Complexity, ExecutionPlan, ReviewResult, AgentState) --
# harmless today (nothing sets LANGGRAPH_STRICT_MSGPACK), just loud
# enough to bury everything else run_demo.py/review_queue.py print.
# "Properly" fixing this means registering each type via whatever
# allowed_msgpack_modules mechanism the warning references -- not
# attempted here, since that API couldn't be verified against the
# actual installed langgraph-checkpoint version (no network in the dev
# sandbox that wrote this). Filtering by message content instead: works
# whether LangGraph raises this via the `warnings` module or `logging`
# (unclear which without the real package in hand), doesn't require
# knowing an exact logger name, and can't accidentally suppress an
# unrelated message since the match string is specific.
warnings.filterwarnings("ignore", message=r"Deserializing unregistered type.*")


class _SuppressDeserializeNoise(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return "Deserializing unregistered type" not in record.getMessage()


logging.getLogger().addFilter(_SuppressDeserializeNoise())

# Built once at import time and reused for every task -- same idea as a
# Spring @Service bean: constructed once, injected, reused everywhere.
llm = LLMProvider.get_llm()
supervisor = Supervisor(llm, long_term_memory=long_term_memory)
researcher = Researcher(llm)
analyst = Analyst(llm)
code_executor = CodeExecutor(llm)
writer = Writer(llm)
reviewer = Reviewer(llm)

def _build_checkpointer():
    """
    Required for interrupt()/Command(resume=...) to work at all --
    without a checkpointer, calling interrupt() inside a node raises
    instead of pausing.

    Persistent by default (SqliteSaver, a file on disk) rather than
    MemorySaver, specifically so scripts/review_queue.py -- a SEPARATE
    process from whatever run_demo.py invocation paused this run -- can
    still list it and resume it later. Same "degrade, don't crash"
    pattern as WorkingMemory (Redis) and LongTermMemory (ChromaDB): if
    the optional langgraph-checkpoint-sqlite package isn't installed,
    fall back to MemorySaver (works fine, just doesn't survive the
    process exiting -- review_queue.py won't see anything paused from a
    different process in that case).

    Untested against a real SqliteSaver in this sandbox (no network to
    install langgraph-checkpoint-sqlite here) -- if the constructor
    signature below doesn't match your installed version, that's the
    first thing to check.

    journal_mode=DELETE (not SqliteSaver's WAL default): this project's
    folder lives inside OneDrive sync, and WAL mode splits the database
    into a main file plus a `-wal`/`-shm` pair that depend on real
    cross-process file locking / shared memory to stay in sync -- cloud
    sync clients (OneDrive, Dropbox, etc.) are a known-bad combination
    with that (confirmed while testing review_queue.py: a second
    connection to the same file got "disk I/O error" trying to read the
    WAL). DELETE mode keeps everything in the single .sqlite file, no
    -wal/-shm, so a separate process (review_queue.py) reading it while
    run_demo.py's process is still alive is far more likely to actually
    work. Costs some write concurrency -- irrelevant at this scale.
    """
    db_path = os.getenv("CHECKPOINT_DB_PATH", "./checkpoints.sqlite")
    try:
        import sqlite3
        from langgraph.checkpoint.sqlite import SqliteSaver
        conn = sqlite3.connect(db_path, check_same_thread=False)
        try:
            conn.execute("PRAGMA journal_mode=DELETE")
        except sqlite3.OperationalError:
            # Switching journal modes needs exclusive access to the
            # file -- if another connection already has it open (e.g. a
            # paused run_demo.py, still alive, waiting on its input()
            # prompt), that exclusive lock isn't available right now.
            # Not fatal: proceed with whatever mode is already active
            # rather than crash review_queue.py just for opening a
            # second connection. Worst case, still WAL -- the OneDrive
            # risk above stands, but a crash on startup is worse.
            pass
        saver = SqliteSaver(conn)
        saver.setup()  # creates its tables if they don't exist yet; idempotent
        return saver
    except ImportError:
        return MemorySaver()


checkpointer = _build_checkpointer()

MAX_SPECIALIST_RETRIES = 2
MAX_REVIEW_RETRIES = 1
CONFIDENCE_ESCALATION_THRESHOLD = 0.5
# 0.0-1.0 scale, same convention as CONFIDENCE_ESCALATION_THRESHOLD --
# quality_score and confidence used to be on different scales (0-10 vs
# 0-1), unified to avoid exactly that kind of confusion when picking
# thresholds. Deliberately low (proportionally the same cutoff as the
# old 2.0-out-of-10): meant to catch "the reviewer thinks this is
# basically unusable," not "needs a normal revision" -- the latter is
# already handled by the ordinary rejected -> retry loop. Also stays
# below MockLLM's placeholder "rejected" score (0.3, see mock.py) on
# purpose, so this trigger still never fires under mock.
QUALITY_SCORE_ESCALATION_THRESHOLD = 0.2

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


# escalate's own conditional edges (route_after_escalate) need every
# target _ROUTE_MAP already has (a take_over or approve_plan-approve
# resume reuses _route_to_next_or_review, which can point at any
# specialist or "review"), plus two more: "consolidate" (an
# approve_action approval finishing the run the same way an ordinary
# Reviewer approval does) and "end" -- not a real node, LangGraph's own
# END sentinel, for the genuine dead ends (a rejection before anything
# ran, or a take_over that never got a usable answer).
_ESCALATE_ROUTE_MAP = {**_ROUTE_MAP, "end": END, "consolidate": "consolidate"}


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

    update: dict = {"plan": plan}
    if plan.confidence < CONFIDENCE_ESCALATION_THRESHOLD:
        update["escalation_reason"] = (
            f"low plan confidence ({plan.confidence:.2f} < {CONFIDENCE_ESCALATION_THRESHOLD})"
        )
        update["approval_level"] = ApprovalLevel.approve_plan.value
    elif plan.involves_sensitive_operations:
        update["escalation_reason"] = (
            f"plan involves a sensitive operation: {plan.sensitivity_reason or 'unspecified'}"
        )
        update["approval_level"] = ApprovalLevel.approve_plan.value
    return update


def route_after_plan(state: AgentState) -> str:
    if state.escalation_reason:
        return "escalate"
    return _route_to_next_or_review(state)


def _is_rejected(decision) -> bool:
    # Deliberately loose matching -- run_demo.py/review_queue.py just
    # take whatever a human types verbatim, no fixed vocabulary enforced
    # at the input() prompt. Anything NOT recognized as a rejection is
    # treated as approval (including notify's own auto-generated
    # "auto-notified, no pause" decision -- notify means "don't block,
    # treat as approved," so it needs to fall on the approve side here).
    text = str(decision or "").strip().lower()
    return text.startswith("reject") or text in {"no", "deny", "denied", "cancel"}


def _escalate_continues(state: AgentState, decision) -> bool:
    """
    True if resuming should hand control back into the graph instead of
    ending the run. Shared by escalate_node (to decide whether to clear
    escalation_reason/approval_level/escalated_subtask_id, and whether
    to clear working memory) and route_after_escalate (to decide where
    to actually go) so the two can't drift apart -- they did, once: a
    bug where escalate_node forgot to clear escalation_reason on every
    "continuing" path. It stayed truthy in state, and every downstream
    route_after_* function checks escalation_reason FIRST -- so the
    very next node, even a completely ordinary success, immediately
    re-escalated with the SAME stale reason, over and over, instead of
    only escalating again if something NEW actually triggered it.
    Confirmed live: a one-subtask plan took 3 approvals in a row to
    finish, each one reporting the identical original reason.
    """
    if state.approval_level == ApprovalLevel.take_over.value:
        return bool(state.escalated_subtask_id and state.escalated_subtask_id in state.outputs)
    if state.review is not None:
        return True  # approve -> consolidate, reject -> write -- both continue
    return not _is_rejected(decision)  # approve_plan: approve continues, reject ends


def escalate_node(state: AgentState) -> dict:
    """
    The real pause, not a stub anymore -- and now branches on
    ApprovalLevel (src/schemas/models.py), AND on approve vs. reject,
    instead of doing the same thing regardless of what a human types.
    route_after_escalate (right below) is where that branching actually
    sends the run; this node's job is just to pause (or not, for
    notify) and record what came back.

    notify: skip interrupt() entirely -- log and don't block. Treated
    as an automatic approval by route_after_escalate (see _is_rejected).
    (No trigger defaults to this today; see ApprovalLevel's docstring
    for why it's still implemented.)

    Everything else: interrupt(payload) suspends this run right here --
    app.invoke(...) returns immediately with payload tucked under
    result["__interrupt__"][0].value, and the run stays paused
    (checkpointed under thread_id == state.task_id) until someone calls
    app.invoke(Command(resume=decision), config=...).

    What actually happens on resume, mechanically: LangGraph replays
    this node function from the top using the checkpointed state. The
    interrupt() call does NOT pause a second time -- it immediately
    returns whatever `decision` was passed to Command(resume=decision),
    and everything after that line runs for the first time.

    take_over specifically: `decision` is treated as the actual
    replacement output text for `escalated_subtask_id` (set by
    _make_specialist_node's give-up branch), folded straight into
    state.outputs, and there's no separate approve/reject for it -- the
    human WAS asked for content, not a yes/no.

    working_memory.clear() timing: only for the genuine dead ends
    (_escalate_continues(...) is False) -- every other outcome
    continues on to another node (the scheduler, "write", or
    "consolidate"), which still needs the working-memory record alive.
    consolidate_node clears it too, unconditionally, on the ordinary
    happy path, so approve-at-review-level doesn't need to clear it
    here as well.

    escalation_reason/approval_level/escalated_subtask_id ARE cleared
    whenever continuing, though (kept only when truly ending, so
    run_demo.py's final "*** NEEDED HUMAN INPUT ***" print still has
    something to report) -- see _escalate_continues's docstring for the
    bug this fixes: leaving them set let every downstream routing
    function mistake old, already-resolved state for a brand new
    trigger and re-escalate immediately, for no reason, on every single
    node after the first resume.
    """
    level = state.approval_level or ApprovalLevel.approve_action.value

    if level == ApprovalLevel.notify.value:
        working_memory.log_error(state.task_id, f"[notify-only, no pause] {state.escalation_reason}")
        decision = "auto-notified, no pause"
    else:
        payload = {
            "task_id": state.task_id,
            "reason": state.escalation_reason or "escalated",
            "approval_level": level,
            "request": state.request,
            "plan": state.plan.model_dump() if state.plan else None,
            "outputs": state.outputs,
            "review": state.review.model_dump() if state.review else None,
        }
        decision = interrupt(payload)

    reason = state.escalation_reason or "escalated"
    update = {
        "escalated": True,
        "escalation_reason": reason,
        # Recorded here, before any clearing below -- this is the ONLY
        # place a reason gets appended, so it survives even when
        # escalation_reason itself gets wiped for routing correctness.
        "escalation_history": state.escalation_history + [f"[{level}] {reason}"],
        "human_decision": str(decision),
    }

    if level == ApprovalLevel.take_over.value and state.escalated_subtask_id and decision:
        subtask_id = state.escalated_subtask_id
        answer = str(decision)
        update["outputs"] = {**state.outputs, subtask_id: answer}
        working_memory.add_output(state.task_id, subtask_id, answer)

    continuing = _escalate_continues(state, decision)
    if continuing:
        update["escalation_reason"] = None
        update["approval_level"] = None
        update["escalated_subtask_id"] = None
    else:
        working_memory.clear(state.task_id)

    return update


def route_after_escalate(state: AgentState) -> str:
    """
    Where a resumed run goes -- genuinely different by level AND by
    approve/reject now, not just "always end unless take_over". Reuses
    _escalate_continues for the yes/no part; this function only adds
    WHICH node to continue into.

    take_over -- no approve/reject, the human's answer either landed in
    state.outputs (continue via the normal scheduler, same as any other
    specialist success) or it didn't (defensive "end").

    Escalated during/after review_node (state.review is not None --
    covers needs_human_verification, low quality_score, and
    force_human_review): the whole pipeline already ran once. Approve
    -> "consolidate", finish normally, same destination an ordinary
    Reviewer approval reaches. Reject -> "write", the SAME retry loop
    an ordinary Reviewer rejection already uses -- reuses existing
    edges/graph wiring, nothing new needed there.

    Escalated in plan_node, before any specialist ran (state.review is
    None -- low confidence or a sensitive operation): approve -> now
    actually run the plan, via the same dynamic scheduler take_over
    uses. Reject -> "end" -- nothing ran yet, nothing to undo.
    """
    if not _escalate_continues(state, state.human_decision):
        return "end"

    if state.approval_level == ApprovalLevel.take_over.value:
        return _route_to_next_or_review(state)

    if state.review is not None:
        return "write" if _is_rejected(state.human_decision) else "consolidate"

    return _route_to_next_or_review(state)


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
                # Escalation trigger #3: used to silently ship a
                # "[gave up...]" string as this subtask's output and
                # let the run continue as if nothing happened. Now:
                # stop and get a human, since the rest of the pipeline
                # (Analyst, Writer...) would otherwise build on a
                # subtask that never actually succeeded.
                fallback = f"[gave up after {retry_count} retries: {exc}]"
                working_memory.add_output(state.task_id, subtask.id, fallback)
                return {
                    # This placeholder is what's in state.outputs while
                    # paused; escalate_node's take_over branch overwrites
                    # it with whatever the human actually supplies.
                    "outputs": {**state.outputs, subtask.id: fallback},
                    "error": None,
                    "escalation_reason": (
                        f"{specialist.value} failed {retry_count} times on "
                        f"subtask {subtask.id}: {exc}"
                    ),
                    "approval_level": ApprovalLevel.take_over.value,
                    "escalated_subtask_id": subtask.id,
                }
            return {
                "retries": {**state.retries, subtask.id: retry_count + 1},
                "error": str(exc),
            }
    return node


def route_after_specialist(state: AgentState) -> str:
    if state.escalation_reason:
        return "escalate"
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
        # hasn't produced output yet. Either way, don't crash. Still
        # honor an explicit --review request even here, though -- a
        # human who asked to be looped in shouldn't be silently skipped
        # just because this particular plan had no "writing" subtask.
        if state.force_human_review:
            return {
                "review": None,
                "escalation_reason": "human review explicitly requested",
                "approval_level": ApprovalLevel.approve_action.value,
            }
        return {"review": None}
    result = reviewer.review(subtask, state.outputs[subtask.id])
    review_attempts = state.retries.get("review", 0)
    update = {
        "review": result,
        "retries": {**state.retries, "review": review_attempts + 1},
    }

    # Three triggers converge here, checked in this priority order.
    # All three are immediate -- no retry-then-give-up first -- because
    # none of them are "the writing needs polish" problems that a
    # rewrite loop would actually fix.
    # All three of review_node's triggers are approve_action level: a
    # human looks at this ONE finished piece of writing, not the whole
    # plan (approve_plan) and not a missing output (take_over).
    if state.force_human_review:
        # Trigger #5: the caller asked for this explicitly. Checked
        # first -- an explicit human request outranks the Reviewer's
        # own opinion either way.
        update["escalation_reason"] = "human review explicitly requested"
        update["approval_level"] = ApprovalLevel.approve_action.value
    elif result.needs_human_verification:
        # Trigger #4a: independent of approved -- good writing can
        # still be full of unverified numbers.
        update["escalation_reason"] = "reviewer flagged unverified factual claims"
        update["approval_level"] = ApprovalLevel.approve_action.value
    elif result.quality_score < QUALITY_SCORE_ESCALATION_THRESHOLD:
        # Trigger #4b: scored as basically unusable, not just "needs a
        # revision" -- see QUALITY_SCORE_ESCALATION_THRESHOLD's comment.
        update["escalation_reason"] = (
            f"quality score too low to auto-approve or auto-retry "
            f"({result.quality_score:.2f} < {QUALITY_SCORE_ESCALATION_THRESHOLD})"
        )
        update["approval_level"] = ApprovalLevel.approve_action.value
    return update


def route_after_review(state: AgentState) -> str:
    if state.escalation_reason:
        # Checked before the "nothing to review" shortcut below --
        # force_human_review can fire even when review_node had nothing
        # to actually review (see review_node's early-return branch).
        return "escalate"
    if state.review is None:
        return "approved"  # nothing to review -- just finish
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
graph.add_conditional_edges("escalate", route_after_escalate, _ESCALATE_ROUTE_MAP)

graph.add_conditional_edges("research", route_after_specialist, _with_retry("research"))
graph.add_conditional_edges("analyze", route_after_specialist, _with_retry("analyze"))
graph.add_conditional_edges("code_execution", route_after_specialist, _with_retry("code_execution"))
graph.add_conditional_edges("write", route_after_specialist, _with_retry("write"))

graph.add_conditional_edges(
    "review", route_after_review, {"approved": "consolidate", "rejected": "write", "escalate": "escalate"}
)
graph.add_edge("consolidate", END)

app = graph.compile(checkpointer=checkpointer)
