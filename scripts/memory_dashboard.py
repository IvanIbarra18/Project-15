"""
memory_dashboard -- CLI stand-in for the guideline's "memory dashboard".

There's no web UI in this project yet (that's Phase 3's review UI /
Phase 4's trace explorer), so this just prints what a dashboard page
would show: every long-term memory stored for a user, ranked by
importance score (src/memory/management.py).

Usage:
    python -m scripts.memory_dashboard [user_id]
    (defaults to "default_user", which is what every run uses today
    since there's no auth system yet)
"""
from __future__ import annotations

import sys

from src.memory import long_term_memory
from src.memory.management import dashboard


def main() -> None:
    user_id = sys.argv[1] if len(sys.argv) > 1 else "default_user"

    if not long_term_memory.available:
        print("Long-term memory is unavailable (chromadb not installed) -- nothing to show.")
        return

    print(dashboard(long_term_memory, user_id))


if __name__ == "__main__":
    main()
