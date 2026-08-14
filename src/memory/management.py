"""
Memory management -- importance scoring, consolidation, expiration,
and a text dashboard over LongTermMemory.

None of this runs automatically on every task (consolidation/expiration
are too expensive to do that often) -- it's meant to be called from a
maintenance script by hand. scripts/memory_dashboard.py and
scripts/forget_user.py are the two pieces of this actually wired up to
something runnable today.

Called by: scripts/memory_dashboard.py (dashboard), scripts/forget_user.py
(indirectly, via LongTermMemory.delete_for_user).
Calls: LongTermMemory's read/write methods -- nothing here talks to
ChromaDB directly.
"""
from __future__ import annotations

import time
from typing import Dict, List

from src.memory.long_term import LongTermMemory

_DAY = 60 * 60 * 24


def importance_score(memory: Dict) -> float:
    """
    Cheap heuristic, not a trained model: more frequently retrieved +
    more recent = more important. Both terms are scaled to roughly
    0..1 so the weights are easy to reason about and retune later once
    there's real usage data to look at.
    """
    access_count = memory.get("access_count", 0)
    stored_at = memory.get("stored_at", time.time())
    age_days = max((time.time() - stored_at) / _DAY, 0)

    recency = 1 / (1 + age_days / 7)        # halves roughly every week
    frequency = min(access_count / 5, 1.0)  # saturates at 5 retrievals
    return round(0.5 * recency + 0.5 * frequency, 3)


def expire_stale_memories(
    memory: LongTermMemory, user_id: str, max_age_days: int = 30, min_importance: float = 0.15
) -> int:
    """Delete memories that are both old AND rarely retrieved."""
    stale_ids = [
        m["id"]
        for m in memory.all_for_user(user_id)
        if (time.time() - m.get("stored_at", time.time())) / _DAY > max_age_days
        and importance_score(m) < min_importance
    ]
    memory.delete_ids(stale_ids)
    return len(stale_ids)


def consolidate_memories(
    memory: LongTermMemory, user_id: str, distance_threshold: float = 0.15
) -> int:
    """
    Merge near-duplicate memories (the same user hitting a very similar
    request repeatedly) into a single summary, so the store doesn't
    just keep growing with copies of the same lesson.

    Approach: for each memory, ask the store for its nearest neighbors
    and merge in whichever ones come back close enough (distance below
    `distance_threshold` -- smaller = more similar). Good enough at
    portfolio scale; a production system would batch/cluster this
    instead of doing it one memory at a time.
    """
    memories = memory.all_for_user(user_id)
    seen = set()
    merged_count = 0

    for m in memories:
        if m["id"] in seen:
            continue
        neighbors = memory.query_similar(m["request"], user_id=user_id, n_results=3)
        duplicates = [
            n for n in neighbors
            if n["id"] != m["id"] and n["id"] not in seen
            and n.get("distance") is not None and n["distance"] <= distance_threshold
        ]
        if not duplicates:
            continue

        combined_summary = m["summary"] + " | " + " | ".join(d["summary"] for d in duplicates)
        merged_ids = [m["id"]] + [d["id"] for d in duplicates]
        memory.delete_ids(merged_ids)
        memory.store_task(
            user_id=user_id,
            request=m["request"],
            specialists_used=(m.get("specialists_used") or "").split(","),
            tools_used=(m.get("tools_used") or "").split(","),
            succeeded=m.get("succeeded", True),
            summary=f"[consolidated x{len(merged_ids)}] {combined_summary}",
        )
        seen.update(merged_ids)
        merged_count += 1

    return merged_count


def dashboard(memory: LongTermMemory, user_id: str) -> str:
    """Plain-text report of what the system 'remembers' about a user."""
    memories = memory.all_for_user(user_id)
    if not memories:
        return f"No memories stored for user '{user_id}' yet."

    lines = [f"=== Memory dashboard: {user_id} ({len(memories)} memories) ==="]
    for m in sorted(memories, key=importance_score, reverse=True):
        status = "OK" if m.get("succeeded") else "FAILED"
        lines.append(
            f"- [{status}] importance={importance_score(m)} "
            f"accessed={m.get('access_count', 0)}x -- \"{m.get('request', '')[:60]}\""
        )
    return "\n".join(lines)
