import pytest

import exptrack
from exptrack.store import connect, get_metric_history, get_run, list_experiments


@pytest.fixture
def db(tmp_path, monkeypatch):
    path = tmp_path / "exptrack.db"
    monkeypatch.setenv("EXPTRACK_DB_PATH", str(path))
    return path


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


def test_default_experiment_and_generated_name(db):
    with exptrack.start_run() as run:
        pass

    assert run.experiment == "default"
    assert [e["name"] for e in list_experiments(connect(db))] == ["default"]
    assert get_run(connect(db), run.id)["name"] == f"run-{run.id}"
