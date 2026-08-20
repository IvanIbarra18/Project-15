"""
run_demo -- minimal terminal entry point.

This is the "main.py" the project doesn't have yet, scoped down to just
enough to see the graph run end-to-end -- including pausing for human
review instead of just stopping, and (for take_over specifically)
actually continuing afterward instead of ending.

Called by: you, from the terminal.
Calls: the compiled graph (`app`) from src/graph/graph.py -- nothing else.

Usage:
    python -m scripts.run_demo "Write a short report on renewable energy trends"
    python -m scripts.run_demo            # prompts for input instead
    python -m scripts.run_demo --review "..."   # force human-review escalation
                                                  # (Phase 3 trigger #5 -- a human
                                                  # asked to sign off, regardless
                                                  # of what the Reviewer decides)

If any escalation trigger fires, the graph genuinely pauses (LangGraph's
interrupt(), see escalate_node's docstring) instead of just ending. This
script detects that pause, prints what a human would need to see to
decide, asks for a decision right here in the terminal, and resumes the
SAME run with Command(resume=decision).

Most levels end there. take_over is the exception: if a specialist gave
up twice, whatever you type is treated as the actual missing output and
the run CONTINUES from that point (see route_after_escalate in
graph.py) -- which is why this loops instead of handling one pause and
stopping: a take_over resume can itself run into a second, unrelated
pause further down the pipeline.

For a run you can walk away from mid-pause and come back to later (from
a separate process), see scripts/review_queue.py instead -- this script
only handles pauses live, in the same terminal session that started them.
"""
from __future__ import annotations

import sys

from langgraph.types import Command

from src.graph.graph import app
from src.schemas.models import AgentState
from src.tools.setup import registry


def main() -> None:
    args = sys.argv[1:]
    force_review = "--review" in args
    args = [a for a in args if a != "--review"]

    # You can type your request either at the terminal with the script, or after executing the script by expecting input
    request = " ".join(args) or input("Request: ")

    initial_state = AgentState(request=request, force_human_review=force_review)
    # Required once the graph has a checkpointer (src/graph/graph.py) --
    # thread_id is how LangGraph knows which paused run to resume later.
    # AgentState.task_id already exists and uniquely IDs this run, so
    # it doubles as thread_id rather than inventing a second identifier.
    config = {"configurable": {"thread_id": initial_state.task_id}}

    # invoke method comes from the compiled graph, app
    # Result is a dictionary
    result = app.invoke(initial_state, config=config)

    # A take_over resume can run straight into ANOTHER pause further
    # down the pipeline (a different specialist, or the Reviewer) --
    # loop until a call to invoke() actually finishes instead of
    # pausing again.
    while result.get("__interrupt__"):
        result = _handle_pause(result, config)

    _print_result(result)


def _handle_pause(result: dict, config: dict) -> dict:
    # __interrupt__ is a tuple of Interrupt objects; escalate_node only
    # ever pauses once per invoke() call, so there's exactly one here.
    payload = result["__interrupt__"][0].value
    level = payload.get("approval_level", "approve_action")

    print(f"\n*** PAUSED FOR HUMAN REVIEW [{level}]: {payload['reason']} ***")
    print(f"Task ID: {payload['task_id']}")
    print(f"Request: {payload['request']}")

    if payload.get("plan"):
        print("Plan so far:")
        for subtask in payload["plan"]["subtasks"]:
            print(f"  - [{subtask['assigned_specialist']}] {subtask['description']}")

    if payload.get("outputs"):
        print("Outputs produced before escalation:")
        for subtask_id, output in payload["outputs"].items():
            preview = output[:200] + ("..." if len(output) > 200 else "")
            print(f"  [{subtask_id}] {preview}")

    if payload.get("review"):
        print(f"Reviewer said: {payload['review']}")

    if level == "take_over":
        # Not a yes/no decision -- this specialist never produced
        # anything usable, so the human IS the output for this subtask.
        # Whatever gets typed here goes straight into state.outputs and
        # the run continues (route_after_escalate in graph.py).
        decision = input("\nThis specialist gave up -- type the output yourself so the run can continue:\n> ")
    elif level == "approve_plan":
        decision = input(
            "\nApprove to actually RUN this plan, or reject to stop here "
            "(nothing has executed yet): "
        ).strip() or "approve"
    else:  # approve_action
        decision = input(
            "\nApprove to finish normally (saved to memory), or reject to "
            "send it back to the Writer for another pass: "
        ).strip() or "approve"

    return app.invoke(Command(resume=decision), config=config)


def _print_result(result: dict) -> None:
    print("\n=== PLAN ===")
    for subtask in result["plan"].subtasks:
        print(f"- [{subtask.assigned_specialist.value}] {subtask.description}")

    print("\n=== OUTPUTS ===")
    for subtask_id, output in result["outputs"].items():
        print(f"[{subtask_id}]\n{output}\n")

    print("=== REVIEW ===")
    print(result["review"])

    if result.get("escalated"):
        # This run needed a human at some point -- true whether it then
        # continued to a normal finish (take_over) or ended right there
        # (every other level), so the wording below doesn't claim either.
        # Uses escalation_history, not escalation_reason -- the latter
        # gets cleared by escalate_node once a resume continues the run
        # (so the NEXT node doesn't mistake it for a fresh trigger), so
        # it can't be trusted here anymore. A run that escalated more
        # than once (e.g. take_over, then later a review escalation)
        # shows every reason, in order.
        for entry in result.get("escalation_history", []):
            print(f"\n*** NEEDED HUMAN INPUT: {entry} ***")
        print(f"Last decision recorded: {result.get('human_decision', 'n/a')}")

    print("\n=== TOOL CALL LOG ===")
    if not registry.logs:
        print("(no tools were called this run -- the plan didn't need any specialist that uses one)")
    for entry in registry.logs:
        status = "OK" if entry.success else "FAILED"
        print(f"[{status}] {entry.tool_name} -- called by {entry.specialist.value} -- {entry.latency_seconds:.3f}s")
        # Preview of what the tool actually returned -- lets you check
        # whether a specialist's final text was actually grounded in
        # this, or just came from the model's own training knowledge.
        output_str = str(entry.output)
        preview = output_str[:300] + ("..." if len(output_str) > 300 else "")
        print(f"    output: {preview}")


if __name__ == "__main__":
    main()
