"""
Long-term semantic memory -- lessons that persist ACROSS tasks, not
just within one (that's short_term.py's job).

Responsibility: after a task finishes, save a short summary of what
was asked, which specialists/tools were used, and whether it
succeeded -- embedded and stored in ChromaDB. Before planning a NEW
task, the Supervisor queries this store for similar past tasks and
folds the results into the planning prompt.

Called by: src/graph/graph.py's consolidate_node (write, once a task
finishes) and src/agents/Supervisor.py (read, before planning).
Calls: chromadb, lazily -- it runs embedded/local (no server process
to start, unlike Redis), persisted to disk at CHROMA_PERSIST_DIR.

Degrades gracefully: if chromadb isn't installed, every method becomes
a no-op / returns an empty list, matching the pattern already used for
optional tool dependencies (serpapi, markitdown) elsewhere in this repo.
Check `.available` if you need to know which mode you're in.
"""
from __future__ import annotations

import os
import time
import uuid
from typing import Any, Dict, List, Optional


class LongTermMemory:
    _COLLECTION = "task_memories"

    def __init__(self, persist_dir: Optional[str] = None):
        self._collection = None
        persist_dir = persist_dir or os.getenv("CHROMA_PERSIST_DIR", "./data/chroma")
        try:
            import chromadb  # lazy import -- optional dependency
            client = chromadb.PersistentClient(path=persist_dir)
            self._collection = client.get_or_create_collection(self._COLLECTION)
        except Exception:
            self._collection = None  # chromadb missing, or failed to init

    @property
    def available(self) -> bool:
        return self._collection is not None

    def store_task(
        self,
        user_id: str,
        request: str,
        specialists_used: List[str],
        tools_used: List[str],
        succeeded: bool,
        summary: str,
    ) -> None:
        if not self.available:
            return
        memory_id = str(uuid.uuid4())
        self._collection.add(
            ids=[memory_id],
            documents=[summary],
            metadatas=[{
                "user_id": user_id,
                "request": request,
                "specialists_used": ",".join(specialists_used),
                "tools_used": ",".join(tools_used),
                "succeeded": succeeded,
                "stored_at": time.time(),
                "access_count": 0,
            }],
        )

    def query_similar(
        self, request: str, user_id: Optional[str] = None, n_results: int = 3
    ) -> List[Dict[str, Any]]:
        """
        Returns similar past memories, most-similar first. Each result
        also gets `access_count` bumped by one -- retrieval IS usage,
        which is the signal importance_score() (management.py) uses.
        """
        if not self.available:
            return []
        where = {"user_id": user_id} if user_id else None
        try:
            result = self._collection.query(query_texts=[request], n_results=n_results, where=where)
        except Exception:
            return []

        ids = result.get("ids", [[]])[0]
        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0] if result.get("distances") else [None] * len(ids)

        memories = []
        for memory_id, doc, meta, distance in zip(ids, docs, metas, distances):
            memories.append({"id": memory_id, "summary": doc, "distance": distance, **meta})
            self._collection.update(
                ids=[memory_id],
                metadatas=[{**meta, "access_count": meta.get("access_count", 0) + 1}],
            )
        return memories

    def all_for_user(self, user_id: str) -> List[Dict[str, Any]]:
        if not self.available:
            return []
        result = self._collection.get(where={"user_id": user_id})
        return [
            {"id": i, "summary": d, **m}
            for i, d, m in zip(result["ids"], result["documents"], result["metadatas"])
        ]

    def delete_for_user(self, user_id: str) -> int:
        memories = self.all_for_user(user_id)
        if memories:
            self._collection.delete(ids=[m["id"] for m in memories])
        return len(memories)

    def delete_ids(self, ids: List[str]) -> None:
        if self.available and ids:
            self._collection.delete(ids=ids)
