"""
ToolRegistry -- the central place every tool call goes through.

Responsibility: know which tools exist, which specialists are allowed to
use each one, and enforce/observe the two things every tool call should
have regardless of which tool it is -- a rate limit, and a log entry
(inputs, outputs, latency, success/failure). Agents no longer import
tool classes directly; they ask the registry to run a tool by name.

Called by: specialist agents (Researcher, Writer, CodeExecutor) via
`registry.invoke(tool_name, specialist, ...)`.
Calls: the actual tool functions registered in src/tools/setup.py.

TODO: `database query` and generic `API calls` tools from the Phase 1
guidelines aren't implemented yet -- only the tools that already existed
(web_search, write_text, run_code) get registered.
TODO: logs are in-memory only (self.logs); a real backend (DB /
OpenTelemetry, per Phase 4 observability) is future work.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from src.schemas.models import SpecialistName


@dataclass
class ToolLogEntry:
    tool_name: str
    specialist: SpecialistName
    inputs: Any
    output: Any
    latency_seconds: float
    success: bool
    error: Optional[str] = None


@dataclass
class ToolSpec:
    name: str
    description: str
    allowed_specialists: List[SpecialistName]
    func: Callable[..., Any]
    rate_limit_per_minute: int = 30


class RateLimitExceeded(Exception):
    pass


class ToolNotAllowed(Exception):
    pass


class ToolRegistry:

    def __init__(self) -> None:
        self._tools: Dict[str, ToolSpec] = {}
        self._call_times: Dict[str, List[float]] = {}
        self.logs: List[ToolLogEntry] = []

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec
        self._call_times[spec.name] = []

    def tools_for(self, specialist: SpecialistName) -> List[ToolSpec]:
        """What can this specialist call? Useful for prompting an LLM
        with only the tools it's actually allowed to use."""
        return [t for t in self._tools.values() if specialist in t.allowed_specialists]

    def invoke(self, tool_name: str, specialist: SpecialistName, *args: Any, **kwargs: Any) -> Any:
        spec = self._tools.get(tool_name)
        if spec is None:
            raise KeyError(f"No tool registered as '{tool_name}'")
        if specialist not in spec.allowed_specialists:
            raise ToolNotAllowed(f"{specialist.value} is not allowed to use '{tool_name}'")

        self._enforce_rate_limit(spec)

        start = time.monotonic()
        try:
            result = spec.func(*args, **kwargs)
            self._log(spec, specialist, args or kwargs, result, start, success=True)
            return result
        except Exception as exc:
            self._log(spec, specialist, args or kwargs, None, start, success=False, error=str(exc))
            raise

    def _enforce_rate_limit(self, spec: ToolSpec) -> None:
        now = time.monotonic()
        window_start = now - 60
        recent = [t for t in self._call_times[spec.name] if t >= window_start]
        if len(recent) >= spec.rate_limit_per_minute:
            raise RateLimitExceeded(
                f"'{spec.name}' exceeded {spec.rate_limit_per_minute} calls/minute"
            )
        recent.append(now)
        self._call_times[spec.name] = recent

    def _log(
        self,
        spec: ToolSpec,
        specialist: SpecialistName,
        inputs: Any,
        output: Any,
        start: float,
        success: bool,
        error: Optional[str] = None,
    ) -> None:
        self.logs.append(ToolLogEntry(
            tool_name=spec.name,
            specialist=specialist,
            inputs=inputs,
            output=output,
            latency_seconds=time.monotonic() - start,
            success=success,
            error=error,
        ))
