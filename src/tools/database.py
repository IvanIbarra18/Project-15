"""
Lightweight local database tool used by AI agents.

Uses SQLite (Python stdlib, no server to set up) so this works out of
the box. Read-only by design -- agents can query, not mutate, the
database, on the assumption that any write path to shared data should
go through a reviewed/human-approved step, not a specialist directly.

On first use it seeds a tiny demo table so Analyst has something real
to query without any manual setup.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Union

DEFAULT_DB_PATH = Path("data") / "app.db"


class DatabaseTool:
    """Runs read-only SQL queries against a local SQLite database."""

    def __init__(self, db_path: Union[str, Path] = DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_seed_data()

    def _ensure_seed_data(self) -> None:
        is_new = not self.db_path.exists()
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS metrics ("
                "id INTEGER PRIMARY KEY, name TEXT, value REAL)"
            )
            if is_new:
                conn.executemany(
                    "INSERT INTO metrics (name, value) VALUES (?, ?)",
                    [
                        ("renewable_energy_growth_pct", 12.5),
                        ("global_solar_capacity_gw", 1600.0),
                        ("global_wind_capacity_gw", 950.0),
                    ],
                )
            conn.commit()
        finally:
            conn.close()

    def query(self, sql: str) -> List[Dict[str, Any]]:
        if not sql.strip().lower().startswith("select"):
            raise ValueError("DatabaseTool only allows SELECT queries.")

        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            cursor = conn.execute(sql)
            return [dict(row) for row in cursor.fetchall()]
        finally:
            conn.close()
