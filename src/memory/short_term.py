"""
Short-term working memory -- shared scratch space for a single task's
execution, readable/writable by every node that touches that task.

Responsibility: give any node in the graph fast read/write access to
the plan, outputs so far, and errors for ONE task_id, backed by Redis
so it survives outside LangGraph's own in-memory state (e.g. visible
to another process, or recoverable after a crash) -- not just a copy
of what AgentState already carries internally.

Falls back to an in-process dict if REDIS_URL isn't set, or Redis
isn't reachable -- the same pattern LLMProvider uses to fall back to
MockLLM when no API key is configured, so nothing else in the app has
to check "is Redis up?" itself.

Called by: src/graph/graph.py (every node writes through here as it
runs; consolidate_node / escalate_node clear it when a task ends),
scripts/memory_dashboard.py (reads, indirectly, via LongTermMemory).
Calls: redis-py, lazily, only if REDIS_URL is set.

Scope: one record per task_id, cleared when the task finishes -- this
is deliberately NOT where cross-task memory lives, see long_term.py
for that.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, Optional

def _empty_record() -> Dict[str, Any]:
    # A function, not a module-level dict -- {**_EMPTY_RECORD} or
    # _empty_record() would only be a SHALLOW copy: "outputs" and
    # "errors" would still point at the exact same dict/list object
    # every call, so add_output()/log_error() on one task_id would
    # silently leak into every other "empty" record (and into this
    # template itself). Building fresh containers each call avoids that.
    return {"request": None, "plan": None, "outputs": {}, "errors": []}


class WorkingMemory:
    _PREFIX = "task:"
    _TTL_SECONDS = 60 * 60 * 6  # safety net in case a task never clears itself

    def __init__(self, redis_url: Optional[str] = None):
        self._redis = None
        self._local: Dict[str, Dict[str, Any]] = {}  # fallback store

        redis_url = redis_url or os.getenv("REDIS_URL")
        if redis_url:
            try:
                import redis  # lazy import -- same pattern as serpapi/markitdown
                client = redis.from_url(redis_url, decode_responses=True)
                client.ping()
                self._redis = client
            except Exception:
                # Configured but unreachable, or the package isn't
                # installed -- degrade instead of crashing every run.
                self._redis = None

    @property
    def backend(self) -> str:
        return "redis" if self._redis is not None else "in-memory (fallback)"

    def start(self, task_id: str, request: str) -> None:
        record = _empty_record()
        record["request"] = request
        record["started_at"] = time.time()
        self._write(task_id, record)

    def set_plan(self, task_id: str, plan_summary: dict) -> None:
        record = self._read(task_id)
        record["plan"] = plan_summary
        self._write(task_id, record)

    def add_output(self, task_id: str, subtask_id: str, output: str) -> None:
        record = self._read(task_id)
        record["outputs"][subtask_id] = output
        self._write(task_id, record)

    def log_error(self, task_id: str, error: str) -> None:
        record = self._read(task_id)
        record["errors"].append({"error": error, "at": time.time()})
        self._write(task_id, record)

    def get(self, task_id: str) -> Dict[str, Any]:
        return self._read(task_id)

    def clear(self, task_id: str) -> None:
        if self._redis is not None:
            self._redis.delete(self._PREFIX + task_id)
        self._local.pop(task_id, None)

    def _read(self, task_id: str) -> Dict[str, Any]:
        if self._redis is not None:
            raw = self._redis.get(self._PREFIX + task_id)
            return json.loads(raw) if raw else _empty_record()
        return self._local.get(task_id, _empty_record())

    def _write(self, task_id: str, record: Dict[str, Any]) -> None:
        if self._redis is not None:
            self._redis.set(self._PREFIX + task_id, json.dumps(record), ex=self._TTL_SECONDS)
        else:
            self._local[task_id] = record
