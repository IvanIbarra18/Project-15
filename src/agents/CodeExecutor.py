"""
CodeExecutor -- the "code_execution" specialist.

Responsibility: turn a subtask into a runnable Python snippet, run it,
and report back the result in the subtask's expected format. Only
handles subtasks routed to it, i.e. where
subtask.assigned_specialist == SpecialistName.code_execution.

Called by: LangGraph, when dispatching a SubTask assigned to
"code_execution".
Calls: the llm twice -- once to turn the subtask description into code,
once to turn the raw execution result into readable output -- and the
shared ToolRegistry (src/tools/setup.py) in between to run "run_code".
The registry enforces that only "code_execution" may call "run_code",
tracks its rate limit, and logs every call.

TODO (real sandboxing): CodeExecutionTool runs a subprocess with a
timeout, but it is NOT isolated from the filesystem/network. Do not
point this at untrusted input until a real sandbox exists.

NOTE: with MockLLM, `code` below will be a synthetic string, not real
Python -- CodeExecutionTool will report a syntax error, and that's
expected until a real LLM is wired in.
"""
from __future__ import annotations

import re
from typing import Dict

from src.llm.utils import as_text
from src.schemas.models import SpecialistName, SubTask
from src.tools.setup import registry

_CODE_FENCE = re.compile(r"^```(?:python)?\s*|\s*```$", re.MULTILINE)


def _strip_code_fence(text: str) -> str:
    # Real LLMs almost always wrap code in ```python ... ``` markdown
    # fences -- MockLLM never does, so this is a no-op under mock.
    return _CODE_FENCE.sub("", text).strip()


class CodeExecutor:

    def __init__(self, llm):
        self.llm = llm

    def execute(self, subtask: SubTask, upstream_outputs: Dict[str, str]) -> str:
        context = "\n\n".join(
            f"[{dep_id}]:\n{upstream_outputs.get(dep_id, '')}"
            for dep_id in subtask.depends_on
        )

        code_prompt = (
            f"Write a short Python snippet (standard library only, "
            f"print() the final result) that accomplishes this task:\n"
            f"{subtask.description}\n\n"
            f"Context from previous steps:\n{context}"
        )
        code = _strip_code_fence(as_text(self.llm.invoke(code_prompt)))

        run_result = registry.invoke("run_code", SpecialistName.code_execution, code)

        summary_prompt = (
            f"Task:\n{subtask.description}\n\n"
            f"Expected format:\n{subtask.expected_output_format}\n\n"
            f"Code that was run:\n{code}\n\n"
            f"Execution result:\n{run_result}"
        )
        return as_text(self.llm.invoke(summary_prompt))
