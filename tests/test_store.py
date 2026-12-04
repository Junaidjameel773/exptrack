import sqlite3

import pytest

from exptrack.store import connect

TABLES = {"experiments", "runs", "params", "metrics", "tags"}


def table_names(conn):
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    return {row["name"] for row in rows}


def test_connect_creates_file_and_tables(tmp_path):
    db = tmp_path / "nested" / "dir" / "exptrack.db"

    conn = connect(db)

    assert db.exists()
    assert table_names(conn) >= TABLES
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_connect_is_idempotent(tmp_path):
    db = tmp_path / "exptrack.db"
    conn = connect(db)
    conn.execute("INSERT INTO experiments (name) VALUES ('mnist')")
    conn.commit()
    conn.close()

    conn = connect(db)

    assert table_names(conn) >= TABLES
    assert conn.execute("SELECT name FROM experiments").fetchone()["name"] == "mnist"


def test_env_var_overrides_default_path(tmp_path, monkeypatch):
    db = tmp_path / "from_env.db"
    monkeypatch.setenv("EXPTRACK_DB_PATH", str(db))

    connect()

    assert db.exists()


def test_deleting_run_cascades(tmp_path):
    conn = connect(tmp_path / "exptrack.db")
    conn.execute("INSERT INTO experiments (name) VALUES ('mnist')")
    conn.execute("INSERT INTO runs (experiment_id, name) VALUES (1, 'r1')")
    conn.execute("INSERT INTO params (run_id, key, value) VALUES (1, 'lr', '0.001')")
    conn.execute("INSERT INTO metrics (run_id, key, value, step) VALUES (1, 'loss', 0.5, 0)")
    conn.execute("INSERT INTO tags (run_id, key, value) VALUES (1, 'gpu', 'a100')")

    conn.execute("DELETE FROM runs WHERE id = 1")

    for table in ("params", "metrics", "tags"):
        assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0


def test_run_status_is_constrained(tmp_path):
    conn = connect(tmp_path / "exptrack.db")
    conn.execute("INSERT INTO experiments (name) VALUES ('mnist')")
    conn.execute("INSERT INTO runs (experiment_id, name) VALUES (1, 'r1')")

    run = conn.execute("SELECT status, start_time, end_time FROM runs").fetchone()
    assert run["status"] == "RUNNING"
    assert run["start_time"]
    assert run["end_time"] is None

    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        conn.execute("UPDATE runs SET status = 'BOGUS'")
