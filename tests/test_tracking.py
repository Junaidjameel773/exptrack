import pytest

import exptrack
from exptrack.store import connect, get_metric_history, get_run, list_experiments

# The autouse `db` fixture in conftest.py points EXPTRACK_DB_PATH at a temp file.


def test_start_run_logs_and_finishes(db):
    with exptrack.start_run(experiment="mnist", name="baseline") as run:
        run.log_param("optimizer", "adam")
        run.log_params({"lr": 0.001, "batch_size": 64})
        run.log_metric("loss", 0.9)
        run.log_metric("loss", 0.5)
        run.set_tag("gpu", "a100")
        assert get_run(connect(db), run.id)["status"] == "RUNNING"

    conn = connect(db)
    stored = get_run(conn, run.id)
    assert run.experiment == "mnist"
    assert stored["name"] == "baseline"
    assert stored["status"] == "FINISHED"
    assert stored["end_time"]
    assert stored["params"] == {"batch_size": "64", "lr": "0.001", "optimizer": "adam"}
    assert stored["tags"] == {"gpu": "a100"}
    assert [(p["step"], p["value"]) for p in get_metric_history(conn, run.id, "loss")] == [
        (0, 0.9),
        (1, 0.5),
    ]


def test_exception_marks_run_failed_and_propagates(db):
    with pytest.raises(RuntimeError, match="boom"), exptrack.start_run() as run:
        run.log_metric("loss", 1.0)
        raise RuntimeError("boom")

    stored = get_run(connect(db), run.id)
    assert stored["status"] == "FAILED"
    assert stored["end_time"]


def test_failed_run_keeps_data_logged_before_the_error(db):
    with pytest.raises(KeyError), exptrack.start_run(experiment="mnist") as run:
        exptrack.log_param("lr", 0.01)
        exptrack.log_metric("loss", 0.9)
        exptrack.log_metric("loss", 0.8)
        exptrack.set_tag("stage", "dev")
        raise KeyError("missing batch")

    conn = connect(db)
    stored = get_run(conn, run.id)
    assert stored["status"] == "FAILED"
    assert stored["params"] == {"lr": "0.01"}
    assert stored["tags"] == {"stage": "dev"}
    assert [p["value"] for p in get_metric_history(conn, run.id, "loss")] == [0.9, 0.8]


def test_helper_steps_auto_increment_per_key(db):
    with exptrack.start_run() as run:
        exptrack.log_metric("loss", 0.9)
        exptrack.log_metric("acc", 0.1)
        exptrack.log_metric("loss", 0.8)
        exptrack.log_metric("loss", 0.5, step=10)
        exptrack.log_metric("loss", 0.4)

    conn = connect(db)
    assert [p["step"] for p in get_metric_history(conn, run.id, "loss")] == [0, 1, 10, 11]
    assert [p["step"] for p in get_metric_history(conn, run.id, "acc")] == [0]


def test_step_numbering_restarts_for_each_run(db):
    for _ in range(2):
        with exptrack.start_run() as run:
            exptrack.log_metric("loss", 0.5)
            exptrack.log_metric("loss", 0.4)

        assert [p["step"] for p in get_metric_history(connect(db), run.id, "loss")] == [0, 1]


def test_default_experiment_and_generated_name(db):
    with exptrack.start_run() as run:
        pass

    assert run.experiment == "default"
    assert [e["name"] for e in list_experiments(connect(db))] == ["default"]
    assert get_run(connect(db), run.id)["name"] == f"run-{run.id}"


def test_module_helpers_log_to_active_run(db):
    with exptrack.start_run() as run:
        assert exptrack.active_run() is run
        exptrack.log_param("lr", 0.01)
        exptrack.log_metric("loss", 0.4)
        exptrack.log_metric("loss", 0.3, step=5)
        exptrack.set_tag("stage", "dev")

    conn = connect(db)
    stored = get_run(conn, run.id)
    assert stored["params"] == {"lr": "0.01"}
    assert stored["tags"] == {"stage": "dev"}
    assert [p["step"] for p in get_metric_history(conn, run.id, "loss")] == [0, 5]


def test_helpers_target_innermost_run(db):
    with exptrack.start_run(name="outer") as outer:
        exptrack.set_tag("level", "outer")
        with exptrack.start_run(name="inner") as inner:
            exptrack.set_tag("level", "inner")
        exptrack.log_param("after", "inner")

    conn = connect(db)
    assert get_run(conn, outer.id)["tags"] == {"level": "outer"}
    assert get_run(conn, outer.id)["params"] == {"after": "inner"}
    assert get_run(conn, inner.id)["tags"] == {"level": "inner"}
    assert get_run(conn, inner.id)["params"] == {}


@pytest.mark.parametrize(
    "call",
    [
        lambda: exptrack.log_param("lr", 0.1),
        lambda: exptrack.log_metric("loss", 0.1),
        lambda: exptrack.set_tag("stage", "dev"),
    ],
)
def test_helpers_without_active_run_raise(db, call):
    with pytest.raises(RuntimeError, match="no active run"):
        call()


def test_failed_run_is_no_longer_active(db):
    with pytest.raises(ValueError), exptrack.start_run():
        raise ValueError

    with pytest.raises(RuntimeError, match="no active run"):
        exptrack.active_run()
