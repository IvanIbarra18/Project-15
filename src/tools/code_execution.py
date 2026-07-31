"""
Code execution tool used by AI agents.

NOTE: this runs code in a separate `python` subprocess with a timeout,
which at least keeps it out of this app's own memory/process, but it is
NOT a real sandbox -- it still has full filesystem/network access. A
proper sandbox (container, no network, resource limits) is a TODO
before this ever runs untrusted or LLM-generated code for real, per the
Phase 1 guidelines ("code execution (sandboxed)").
"""
from __future__ import annotations

import subprocess
import sys
from typing import Optional, TypedDict


class ExecutionResult(TypedDict):
    stdout: str
    stderr: str
    returncode: Optional[int]


class CodeExecutionTool:
    """Runs a short Python snippet and returns its stdout/stderr."""

    def __init__(self, timeout_seconds: int = 5):
        self.timeout_seconds = timeout_seconds

    def run(self, code: str) -> ExecutionResult:
        try:
            result = subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
            )
            return {
                "stdout": result.stdout,
                "stderr": result.stderr,
                "returncode": result.returncode,
            }
        except subprocess.TimeoutExpired:
            return {
                "stdout": "",
                "stderr": f"Execution timed out after {self.timeout_seconds}s",
                "returncode": None,
            }
