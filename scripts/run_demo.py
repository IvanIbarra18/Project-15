"""
run_demo -- minimal terminal entry point.

This is the "main.py" the project doesn't have yet, scoped down to just
enough to see the graph run end-to-end.

Called by: you, from the terminal.
Calls: the compiled graph (`app`) from src/graph/graph.py -- nothing else.

Usage:
    python -m scripts.run_demo "Write a short report on renewable energy trends"
    python -m scripts.run_demo            # prompts for input instead
"""
from __future__ import annotations

import sys

from src.graph.graph import app
from src.schemas.models import AgentState
from src.tools.setup import registry


def main() -> None:
    # You can type your request either at the terminal with the script, or after executing the script by expecting input
    request = " ".join(sys.argv[1:]) or input("Request: ")

    # invoke method comes from the compiled graph, app
    # Result is a dictionary
    result = app.invoke(AgentState(request=request))

    print("\n=== PLAN ===")
    for subtask in result["plan"].subtasks:
        print(f"- [{subtask.assigned_specialist.value}] {subtask.description}")

    print("\n=== OUTPUTS ===")
    for subtask_id, output in result["outputs"].items():
        print(f"[{subtask_id}]\n{output}\n")

    print("=== REVIEW ===")
    print(result["review"])

    print("\n=== TOOL CALL LOG ===")
    if not registry.logs:
        print("(no tools were called this run -- the plan didn't need any specialist that uses one)")
    for entry in registry.logs:
        status = "OK" if entry.success else "FAILED"
        print(f"[{status}] {entry.tool_name} -- called by {entry.specialist.value} -- {entry.latency_seconds:.3f}s")


if __name__ == "__main__":
    main()
