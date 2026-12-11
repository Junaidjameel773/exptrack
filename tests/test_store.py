import sqlite3

import pytest

from exptrack.store import (
    connect,
    create_run,
    finish_run,
    get_metric_history,
    get_or_create_experiment,
    get_run,
    latest_metrics,
    list_experiments,
    list_runs,
    log_metric,
    log_param,
    log_params,
    set_tag,
)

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


def test_deleting_experiment_cascades_to_runs_and_their_data(tmp_path):
    conn = connect(tmp_path / "exptrack.db")
    mnist = get_or_create_experiment(conn, "mnist")
    cifar = get_or_create_experiment(conn, "cifar")
    doomed = create_run(conn, mnist)
    kept = create_run(conn, cifar)
    for run_id in (doomed, kept):
        log_param(conn, run_id, "lr", 0.001)
        log_metric(conn, run_id, "loss", 0.5)
        set_tag(conn, run_id, "gpu", "a100")

    conn.execute("DELETE FROM experiments WHERE id = ?", (mnist,))

    assert [r["id"] for r in list_runs(conn)] == [kept]
    for table in ("params", "metrics", "tags"):
        rows = conn.execute(f"SELECT run_id FROM {table}").fetchall()
        assert [row["run_id"] for row in rows] == [kept]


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


def test_get_or_create_experiment_returns_same_id(tmp_path):
    conn = connect(tmp_path / "exptrack.db")

    first = get_or_create_experiment(conn, "mnist")
    other = get_or_create_experiment(conn, "cifar")

    assert get_or_create_experiment(conn, "mnist") == first
    assert other != first
    assert conn.execute("SELECT COUNT(*) FROM experiments").fetchone()[0] == 2


def test_get_or_create_experiment_rejects_empty_name(tmp_path):
    conn = connect(tmp_path / "exptrack.db")

    with pytest.raises(ValueError):
        get_or_create_experiment(conn, "")


def test_experiment_name_is_unique(tmp_path):
    conn = connect(tmp_path / "exptrack.db")
    get_or_create_experiment(conn, "mnist")

    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
        conn.execute("INSERT INTO experiments (name) VALUES ('mnist')")


def test_list_experiments_includes_run_count(tmp_path):
    conn = connect(tmp_path / "exptrack.db")
    mnist = get_or_create_experiment(conn, "mnist")
    cifar = get_or_create_experiment(conn, "cifar")
    conn.executemany(
        "INSERT INTO runs (experiment_id, name) VALUES (?, ?)", [(mnist, "a"), (mnist, "b")]
    )

    experiments = list_experiments(conn)

    assert [(e["id"], e["name"], e["run_count"]) for e in experiments] == [
        (mnist, "mnist", 2),
        (cifar, "cifar", 0),
    ]
    assert all(e["created_at"] for e in experiments)


def test_list_experiments_empty(tmp_path):
    assert list_experiments(connect(tmp_path / "exptrack.db")) == []


def test_create_run_starts_running(tmp_path):
    conn = connect(tmp_path / "exptrack.db")
    exp = get_or_create_experiment(conn, "mnist")

    run = get_run(conn, create_run(conn, exp, name="baseline"))

    assert run["experiment_id"] == exp
    assert run["name"] == "baseline"
    assert run["status"] == "RUNNING"
    assert run["start_time"]
    assert run["end_time"] is None


def test_create_run_generates_name(tmp_path):
    conn = connect(tmp_path / "exptrack.db")
    exp = get_or_create_experiment(conn, "mnist")

    first = create_run(conn, exp)
    second = create_run(conn, exp)

    assert get_run(conn, first)["name"] == f"run-{first}"
    assert get_run(conn, second)["name"] == f"run-{second}"


@pytest.mark.parametrize("status", ["FINISHED", "FAILED"])
def test_finish_run_sets_status_and_end_time(tmp_path, status):
    conn = connect(tmp_path / "exptrack.db")
    run_id = create_run(conn, get_or_create_experiment(conn, "mnist"))

    finish_run(conn, run_id, status)

    run = get_run(conn, run_id)
    assert run["status"] == status
    assert run["end_time"] >= run["start_time"]


@pytest.mark.parametrize("status", ["RUNNING", "DONE", "finished", ""])
def test_finish_run_rejects_invalid_status(tmp_path, status):
    conn = connect(tmp_path / "exptrack.db")
    run_id = create_run(conn, get_or_create_experiment(conn, "mnist"))

    with pytest.raises(ValueError, match="invalid run status"):
        finish_run(conn, run_id, status)

    assert get_run(conn, run_id)["status"] == "RUNNING"


def test_finish_run_unknown_id(tmp_path):
    conn = connect(tmp_path / "exptrack.db")

    with pytest.raises(KeyError):
        finish_run(conn, 99)


def test_get_run_missing_returns_none(tmp_path):
    assert get_run(connect(tmp_path / "exptrack.db"), 1) is None


def test_list_runs_filters_and_orders_newest_first(tmp_path):
    conn = connect(tmp_path / "exptrack.db")
    mnist = get_or_create_experiment(conn, "mnist")
    cifar = get_or_create_experiment(conn, "cifar")
    a = create_run(conn, mnist)
    b = create_run(conn, cifar)
    c = create_run(conn, mnist)

    assert [r["id"] for r in list_runs(conn)] == [c, b, a]
    assert [r["id"] for r in list_runs(conn, mnist)] == [c, a]
    assert [r["id"] for r in list_runs(conn, cifar)] == [b]
    assert list_runs(conn, 999) == []


def new_run(tmp_path):
    conn = connect(tmp_path / "exptrack.db")
    return conn, create_run(conn, get_or_create_experiment(conn, "mnist"))


def test_log_params_stored_as_text_and_readable(tmp_path):
    conn, run_id = new_run(tmp_path)

    log_param(conn, run_id, "optimizer", "adam")
    log_params(conn, run_id, {"lr": 0.001, "batch_size": 64, "augment": True})

    assert get_run(conn, run_id)["params"] == {
        "augment": "True",
        "batch_size": "64",
        "lr": "0.001",
        "optimizer": "adam",
    }


def test_new_run_has_no_params(tmp_path):
    conn, run_id = new_run(tmp_path)

    assert get_run(conn, run_id)["params"] == {}


def test_relog_same_value_is_noop(tmp_path):
    conn, run_id = new_run(tmp_path)
    log_param(conn, run_id, "lr", 0.001)

    log_param(conn, run_id, "lr", 0.001)
    log_params(conn, run_id, {"lr": "0.001"})

    assert get_run(conn, run_id)["params"] == {"lr": "0.001"}


def test_relog_different_value_raises_naming_key(tmp_path):
    conn, run_id = new_run(tmp_path)
    log_param(conn, run_id, "lr", 0.001)

    with pytest.raises(ValueError, match="'lr'"):
        log_param(conn, run_id, "lr", 0.01)

    assert get_run(conn, run_id)["params"] == {"lr": "0.001"}


def test_log_params_is_atomic(tmp_path):
    conn, run_id = new_run(tmp_path)
    log_param(conn, run_id, "lr", 0.001)

    with pytest.raises(ValueError, match="'lr'"):
        log_params(conn, run_id, {"batch_size": 64, "lr": 0.01, "epochs": 10})

    assert get_run(conn, run_id)["params"] == {"lr": "0.001"}


def test_params_are_per_run(tmp_path):
    conn, first = new_run(tmp_path)
    second = create_run(conn, get_or_create_experiment(conn, "mnist"))

    log_param(conn, first, "lr", 0.001)
    log_param(conn, second, "lr", 0.1)

    assert get_run(conn, first)["params"] == {"lr": "0.001"}
    assert get_run(conn, second)["params"] == {"lr": "0.1"}


def test_log_metric_stores_point_with_timestamp(tmp_path):
    conn, run_id = new_run(tmp_path)

    log_metric(conn, run_id, "loss", 0.5, step=3)

    row = conn.execute("SELECT run_id, key, value, step, timestamp FROM metrics").fetchone()
    assert (row["run_id"], row["key"], row["value"], row["step"]) == (run_id, "loss", 0.5, 3)
    assert row["timestamp"].endswith("Z")


def test_log_metric_auto_increments_step_per_key(tmp_path):
    conn, run_id = new_run(tmp_path)

    log_metric(conn, run_id, "loss", 0.9)
    log_metric(conn, run_id, "loss", 0.7)
    log_metric(conn, run_id, "acc", 0.1)
    log_metric(conn, run_id, "loss", 0.5, step=10)
    log_metric(conn, run_id, "loss", 0.4)

    assert [p["step"] for p in get_metric_history(conn, run_id, "loss")] == [0, 1, 10, 11]
    assert [p["step"] for p in get_metric_history(conn, run_id, "acc")] == [0]


def test_metric_history_ordered_by_step(tmp_path):
    conn, run_id = new_run(tmp_path)
    for step, value in [(2, 0.3), (0, 0.9), (1, 0.6)]:
        log_metric(conn, run_id, "loss", value, step=step)

    history = get_metric_history(conn, run_id, "loss")

    assert [(p["step"], p["value"]) for p in history] == [(0, 0.9), (1, 0.6), (2, 0.3)]
    assert all(p["timestamp"] for p in history)


def test_metric_history_is_per_run_and_key(tmp_path):
    conn, first = new_run(tmp_path)
    second = create_run(conn, get_or_create_experiment(conn, "mnist"))
    log_metric(conn, first, "loss", 1)
    log_metric(conn, second, "loss", 2)

    assert [p["value"] for p in get_metric_history(conn, first, "loss")] == [1.0]
    assert [p["step"] for p in get_metric_history(conn, second, "loss")] == [0]
    assert get_metric_history(conn, first, "acc") == []


@pytest.mark.parametrize("value", ["0.5", None, True, [1.0]])
def test_log_metric_rejects_non_numeric(tmp_path, value):
    conn, run_id = new_run(tmp_path)

    with pytest.raises(TypeError, match="'loss'"):
        log_metric(conn, run_id, "loss", value)

    assert get_metric_history(conn, run_id, "loss") == []


def test_latest_metrics_uses_highest_step_then_last_logged(tmp_path):
    conn, run_id = new_run(tmp_path)
    other = create_run(conn, get_or_create_experiment(conn, "mnist"))
    assert latest_metrics(conn, run_id) == {}

    log_metric(conn, run_id, "loss", 0.3, step=5)
    log_metric(conn, run_id, "loss", 0.9, step=1)
    log_metric(conn, run_id, "acc", 0.1, step=2)
    log_metric(conn, run_id, "acc", 0.2, step=2)
    log_metric(conn, other, "loss", 7.0, step=99)

    assert latest_metrics(conn, run_id) == {"acc": 0.2, "loss": 0.3}
    assert list(latest_metrics(conn, run_id)) == ["acc", "loss"]


def test_log_metric_rejects_nan(tmp_path):
    conn, run_id = new_run(tmp_path)

    with pytest.raises(ValueError, match="NaN"):
        log_metric(conn, run_id, "loss", float("nan"))


def test_tags_returned_with_run(tmp_path):
    conn, run_id = new_run(tmp_path)
    assert get_run(conn, run_id)["tags"] == {}

    set_tag(conn, run_id, "gpu", "a100")
    set_tag(conn, run_id, "seed", 42)

    assert get_run(conn, run_id)["tags"] == {"gpu": "a100", "seed": "42"}


def test_set_tag_overwrites_single_row(tmp_path):
    conn, run_id = new_run(tmp_path)
    set_tag(conn, run_id, "stage", "dev")

    set_tag(conn, run_id, "stage", "prod")

    assert get_run(conn, run_id)["tags"] == {"stage": "prod"}
    assert conn.execute("SELECT COUNT(*) FROM tags").fetchone()[0] == 1


def test_tags_are_per_run(tmp_path):
    conn, first = new_run(tmp_path)
    second = create_run(conn, get_or_create_experiment(conn, "mnist"))

    set_tag(conn, first, "stage", "dev")

    assert get_run(conn, second)["tags"] == {}


def test_set_tag_unknown_run(tmp_path):
    conn = connect(tmp_path / "exptrack.db")

    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        set_tag(conn, 99, "stage", "dev")
