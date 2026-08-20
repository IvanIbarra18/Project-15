"""
review_queue -- Phase 3's review interface: a SEPARATE process that can
list, inspect, and resume paused runs, without needing to be the same
terminal session that paused them.

This only works cross-process if the graph's checkpointer resolved to a
real SqliteSaver (src/graph/graph.py's _build_checkpointer) writing to
CHECKPOINT_DB_PATH -- with the MemorySaver fallback (langgraph-checkpoint-sqlite
not installed), checkpoints only exist in whatever process created them,
so this script would just see nothing.

Called by: you, from the terminal -- any time you want to check what's
waiting on a human, or to resume a run that paused in a run_demo.py
session you already closed.
Calls: the compiled graph (`app`) and its `checkpointer` from
src/graph/graph.py -- same graph, same on-disk state, different process.

Usage:
    python -m scripts.review_queue            # list paused runs
    python -m scripts.review_queue <task_id>   # inspect + resume one

Mirrors the same "CLI stand-in instead of a web UI" pattern Phase 2 used
for scripts/memory_dashboard.py and scripts/forget_user.py.
"""
from __future__ import annotations

import sys

from langgraph.types import Command

from src.graph.graph import app, checkpointer


def _list_paused_thread_ids() -> list[str]:
    """
    Every checkpoint on disk belongs to some thread_id -- checkpointer.list(None)
    (no config = no thread_id filter) walks ALL of them across every run
    that's ever touched this database. Collect the distinct thread_ids,
    then ask the graph itself whether each one is CURRENTLY sitting on a
    pending interrupt (as opposed to a run that already finished
    normally) -- that's what get_state(...).tasks[i].interrupts tells us.
    """
    seen_thread_ids = set()
    for checkpoint_tuple in checkpointer.list(None):
        seen_thread_ids.add(checkpoint_tuple.config["configurable"]["thread_id"])

    paused = []
    for thread_id in seen_thread_ids:
        snapshot = app.get_state({"configurable": {"thread_id": thread_id}})
        if any(task.interrupts for task in snapshot.tasks):
            paused.append(thread_id)
    return paused


def _print_payload(payload: dict) -> None:
    print(f"Reason: {payload['reason']}  (level: {payload.get('approval_level', 'approve_action')})")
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


def _show_and_resume(task_id: str) -> None:
    config = {"configurable": {"thread_id": task_id}}
    snapshot = app.get_state(config)

    pending_interrupts = [i for task in snapshot.tasks for i in task.interrupts]
    if not pending_interrupts:
        print(f"Task {task_id} isn't currently paused (already finished, taken over "
              f"and completed, or the id doesn't exist in this database).")
        return

    payload = pending_interrupts[0].value
    print(f"\n=== {task_id} ===")
    _print_payload(payload)

    level = payload.get("approval_level", "approve_action")
    if level == "take_over":
        # Not a yes/no decision -- this specialist never produced
        # anything usable, so the human IS the output for this subtask.
        decision = input("\nType the output yourself so the run can continue:\n> ")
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

    result = app.invoke(Command(resume=decision), config=config)

    if result.get("__interrupt__"):
        print(
            f"\nStill paused -- take_over resumed straight into another "
            f"trigger. Run `python -m scripts.review_queue {task_id}` "
            f"again to keep going."
        )
    else:
        print(f"\nRun finished. escalated={result.get('escalated')}")
        if result.get("review"):
            print(f"review={result['review']}")


def main() -> None:
    args = sys.argv[1:]
    if not args:
        paused = _list_paused_thread_ids()
        if not paused:
            print("No paused runs waiting for review.")
            print(
                "(If you expected some: this only sees runs checkpointed to "
                "CHECKPOINT_DB_PATH, and only if langgraph-checkpoint-sqlite is "
                "installed -- see graph.py's _build_checkpointer. Without it, "
                "paused runs only exist inside the process that paused them.)"
            )
            return
        print(f"{len(paused)} run(s) waiting for review:")
        for task_id in paused:
            print(f"  {task_id}")
        print("\nInspect and resume one:")
        print("  python -m scripts.review_queue <task_id>")
        return

    _show_and_resume(args[0])


if __name__ == "__main__":
    main()
