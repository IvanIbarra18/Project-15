"""
Public entry point for the memory system -- one shared singleton per
store, same pattern src/tools/setup.py uses for the Tool Registry.

Import `working_memory` / `long_term_memory` from here. Nothing else
should construct WorkingMemory or LongTermMemory directly.
"""
from __future__ import annotations

from src.memory.long_term import LongTermMemory
from src.memory.short_term import WorkingMemory

working_memory = WorkingMemory()
long_term_memory = LongTermMemory()
