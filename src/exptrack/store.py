"""SQLite storage for exptrack.

Schema (timestamps are ISO-8601 UTC text, filled in by SQLite):

- ``experiments(id, name UNIQUE, created_at)``
- ``runs(id, experiment_id -> experiments, name, status, start_time, end_time)``
  where ``status`` is one of RUNNING, FINISHED, FAILED and ``end_time`` is NULL while running.
- ``params(run_id -> runs, key, value)`` with one value per key per run.
- ``metrics(id, run_id -> runs, key, value, step, timestamp)``, one row per logged point.
- ``tags(run_id -> runs, key, value)`` with one value per key per run.

Every ``run_id`` foreign key uses ``ON DELETE CASCADE``, so deleting a run (or its
experiment) removes its params, metrics and tags.
"""

import os
import sqlite3
from pathlib import Path

DEFAULT_DB_PATH = "data/exptrack.db"

_NOW = "(strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))"

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS experiments (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL DEFAULT {_NOW}
);
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY,
    experiment_id INTEGER NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'RUNNING'
        CHECK (status IN ('RUNNING', 'FINISHED', 'FAILED')),
    start_time TEXT NOT NULL DEFAULT {_NOW},
    end_time TEXT
);
CREATE TABLE IF NOT EXISTS params (
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    key TEXT NOT NULL,
    value TEXT,
    PRIMARY KEY (run_id, key)
);
CREATE TABLE IF NOT EXISTS metrics (
    id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    key TEXT NOT NULL,
    value REAL NOT NULL,
    step INTEGER NOT NULL DEFAULT 0,
    timestamp TEXT NOT NULL DEFAULT {_NOW}
);
CREATE INDEX IF NOT EXISTS metrics_run_key_step ON metrics (run_id, key, step);
CREATE TABLE IF NOT EXISTS tags (
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    key TEXT NOT NULL,
    value TEXT,
    PRIMARY KEY (run_id, key)
);
"""


def connect(path: str | os.PathLike | None = None) -> sqlite3.Connection:
    """Open the exptrack database, creating the file and tables if missing.

    The path defaults to ``EXPTRACK_DB_PATH``, falling back to ``data/exptrack.db``.
    Rows are returned as ``sqlite3.Row``; foreign keys and WAL mode are enabled.
    """
    path = Path(path or os.environ.get("EXPTRACK_DB_PATH") or DEFAULT_DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.executescript(SCHEMA)
    return conn


def get_or_create_experiment(conn: sqlite3.Connection, name: str) -> int:
    """Return the id of the experiment called ``name``, creating it if needed."""
    if not name:
        raise ValueError("experiment name must be a non-empty string")
    conn.execute("INSERT INTO experiments (name) VALUES (?) ON CONFLICT (name) DO NOTHING", (name,))
    conn.commit()
    return conn.execute("SELECT id FROM experiments WHERE name = ?", (name,)).fetchone()["id"]


def list_experiments(conn: sqlite3.Connection) -> list[dict]:
    """Return all experiments, oldest first, with id, name, created_at and run_count."""
    rows = conn.execute(
        """
        SELECT e.id, e.name, e.created_at, COUNT(r.id) AS run_count
        FROM experiments e LEFT JOIN runs r ON r.experiment_id = e.id
        GROUP BY e.id
        ORDER BY e.id
        """
    )
    return [dict(row) for row in rows]
