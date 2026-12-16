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

import math
import numbers
import os
import sqlite3
from datetime import UTC, datetime, timedelta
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


FINAL_STATUSES = ("FINISHED", "FAILED")
_RUN_COLUMNS = "id, experiment_id, name, status, start_time, end_time"


def create_run(conn: sqlite3.Connection, experiment_id: int, name: str | None = None) -> int:
    """Start a run in ``experiment_id`` with status RUNNING and return its id.

    Without a ``name`` the run is called ``run-<id>``.
    """
    cur = conn.execute(
        "INSERT INTO runs (experiment_id, name) VALUES (?, ?)", (experiment_id, name or "")
    )
    run_id = cur.lastrowid
    if not name:
        conn.execute("UPDATE runs SET name = ? WHERE id = ?", (f"run-{run_id}", run_id))
    conn.commit()
    return run_id


def finish_run(conn: sqlite3.Connection, run_id: int, status: str = "FINISHED") -> None:
    """Set the final ``status`` (FINISHED or FAILED) and the end time of a run."""
    if status not in FINAL_STATUSES:
        raise ValueError(f"invalid run status {status!r}, expected FINISHED or FAILED")
    cur = conn.execute(
        f"UPDATE runs SET status = ?, end_time = {_NOW} WHERE id = ?", (status, run_id)
    )
    if cur.rowcount == 0:
        raise KeyError(f"no run with id {run_id}")
    conn.commit()


def get_run(conn: sqlite3.Connection, run_id: int) -> dict | None:
    """Return the run as a dict with ``params`` and ``tags`` mappings, or ``None`` if missing."""
    row = conn.execute(f"SELECT {_RUN_COLUMNS} FROM runs WHERE id = ?", (run_id,)).fetchone()
    if row is None:
        return None
    params = conn.execute("SELECT key, value FROM params WHERE run_id = ? ORDER BY key", (run_id,))
    tags = conn.execute("SELECT key, value FROM tags WHERE run_id = ? ORDER BY key", (run_id,))
    return dict(row) | {"params": dict(params.fetchall()), "tags": dict(tags.fetchall())}


def list_runs(conn: sqlite3.Connection, experiment_id: int | None = None) -> list[dict]:
    """Return runs newest first, optionally only those in ``experiment_id``."""
    rows = conn.execute(
        f"SELECT {_RUN_COLUMNS} FROM runs WHERE ?1 IS NULL OR experiment_id = ?1 ORDER BY id DESC",
        (experiment_id,),
    )
    return [dict(row) for row in rows]


def duration(run: dict) -> timedelta:
    """Whole seconds from start to end, or up to now for a run that is still RUNNING."""
    start = datetime.fromisoformat(run["start_time"])
    end = datetime.fromisoformat(run["end_time"]) if run["end_time"] else datetime.now(UTC)
    return timedelta(seconds=max(0, int((end - start).total_seconds())))


def delete_run(conn: sqlite3.Connection, run_id: int) -> bool:
    """Delete a run with its params, metrics and tags; return ``False`` if it did not exist."""
    with conn:
        return conn.execute("DELETE FROM runs WHERE id = ?", (run_id,)).rowcount > 0


def log_params(conn: sqlite3.Connection, run_id: int, params: dict) -> None:
    """Store ``params`` for a run in one transaction; values are saved as text.

    Re-logging a key with the same value is a no-op; a different value raises
    ``ValueError`` and nothing from this call is written.
    """
    with conn:
        for key, value in params.items():
            value = str(value)
            conn.execute(
                "INSERT INTO params (run_id, key, value) VALUES (?, ?, ?) "
                "ON CONFLICT (run_id, key) DO NOTHING",
                (run_id, key, value),
            )
            stored = conn.execute(
                "SELECT value FROM params WHERE run_id = ? AND key = ?", (run_id, key)
            ).fetchone()["value"]
            if stored != value:
                raise ValueError(
                    f"param {key!r} already logged as {stored!r}, cannot change it to {value!r}"
                )


def log_param(conn: sqlite3.Connection, run_id: int, key: str, value) -> None:
    """Store a single param for a run; see ``log_params``."""
    log_params(conn, run_id, {key: value})


def set_tag(conn: sqlite3.Connection, run_id: int, key: str, value) -> None:
    """Set a tag on a run, saved as text; setting an existing key overwrites its value."""
    with conn:
        conn.execute(
            "INSERT INTO tags (run_id, key, value) VALUES (?, ?, ?) "
            "ON CONFLICT (run_id, key) DO UPDATE SET value = excluded.value",
            (run_id, key, str(value)),
        )


def log_metric(
    conn: sqlite3.Connection, run_id: int, key: str, value: float, step: int | None = None
) -> None:
    """Record one metric point with the current UTC timestamp.

    Without a ``step`` the point gets the next step for ``key`` in this run (0 for the first).
    Non-numeric values raise ``TypeError``; NaN raises ``ValueError``.
    """
    if not isinstance(value, numbers.Real) or isinstance(value, bool):
        raise TypeError(f"metric {key!r} must be a number, got {type(value).__name__}")
    if math.isnan(value):
        raise ValueError(f"metric {key!r} is NaN")
    with conn:
        conn.execute(
            "INSERT INTO metrics (run_id, key, value, step) VALUES (?1, ?2, ?3, COALESCE(?4, "
            "(SELECT MAX(step) + 1 FROM metrics WHERE run_id = ?1 AND key = ?2), 0))",
            (run_id, key, float(value), step),
        )


def get_metric_history(conn: sqlite3.Connection, run_id: int, key: str) -> list[dict]:
    """Return the points of metric ``key`` for a run as dicts of step, value and timestamp,
    ordered by step (then by logging order)."""
    rows = conn.execute(
        "SELECT step, value, timestamp FROM metrics WHERE run_id = ? AND key = ? ORDER BY step, id",
        (run_id, key),
    )
    return [dict(row) for row in rows]


def latest_metrics(conn: sqlite3.Connection, run_id: int) -> dict[str, float]:
    """Return ``{key: value}`` with the latest value of every metric of a run, sorted by key.

    Latest means the highest step; ties go to the point logged last.
    """
    rows = conn.execute(
        """
        SELECT key, value FROM metrics m
        WHERE id = (SELECT id FROM metrics WHERE run_id = m.run_id AND key = m.key
                    ORDER BY step DESC, id DESC LIMIT 1)
          AND run_id = ?
        ORDER BY key
        """,
        (run_id,),
    )
    return dict(rows.fetchall())
