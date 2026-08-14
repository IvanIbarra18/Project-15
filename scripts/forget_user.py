"""
forget_user -- CLI stand-in for the guideline's "delete endpoint" for
user data requests. Deletes every long-term memory stored for a user.
There's no web server in this project yet, so this is a script instead
of a real DELETE route -- src/memory/long_term.py's delete_for_user is
the part an actual endpoint would call.

Usage:
    python -m scripts.forget_user <user_id>
"""
from __future__ import annotations

import sys

from src.memory import long_term_memory


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python -m scripts.forget_user <user_id>")
        return

    user_id = sys.argv[1]
    if not long_term_memory.available:
        print("Long-term memory is unavailable (chromadb not installed) -- nothing to delete.")
        return

    deleted = long_term_memory.delete_for_user(user_id)
    print(f"Deleted {deleted} memories for user '{user_id}'.")


if __name__ == "__main__":
    main()
