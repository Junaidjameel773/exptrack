"""REST API tests. Each test gets its own temp DB (conftest), seeded through the Python API."""

import pytest
from fastapi.testclient import TestClient

import exptrack
from exptrack import store
from exptrack.app import app

client = TestClient(app)


@pytest.fixture
def seeded():
    """mnist: run a (FINISHED, params/tags/metrics), run b (RUNNING); cifar: run c (FAILED).

    Yields ``(a, b, c)`` run ids; b stays RUNNING until the test ends.
    """
    with exptrack.start_run(experiment="mnist", name="a") as a:
        a.log_params({"lr": 0.001, "batch_size": 64})
        a.set_tag("gpu", "a100")
        a.log_metric("loss", 0.9)
        a.log_metric("loss", 0.4)
        a.log_metric("acc", 0.8)
    with exptrack.start_run(experiment="mnist", name="b") as b:
        with pytest.raises(RuntimeError), exptrack.start_run(experiment="cifar", name="c") as c:
            raise RuntimeError("training crashed")
        yield a.id, b.id, c.id


def test_experiments_empty_db():
    response = client.get("/api/experiments")
    assert response.status_code == 200
    assert response.json() == []


def test_experiments_with_run_counts(db):
    # An experiment with no runs can only be made through the store.
    conn = store.connect(db)
    mnist = store.get_or_create_experiment(conn, "mnist")
    cifar = store.get_or_create_experiment(conn, "cifar")
    store.create_run(conn, mnist)
    store.create_run(conn, mnist)
    conn.close()

    experiments = client.get("/api/experiments").json()
    assert [(e["id"], e["name"], e["run_count"]) for e in experiments] == [
        (mnist, "mnist", 2),
        (cifar, "cifar", 0),
    ]
    assert set(experiments[0]) == {"id", "name", "created_at", "run_count"}
    assert experiments[0]["created_at"].endswith("Z")


def test_experiments_from_python_api(seeded):
    experiments = client.get("/api/experiments").json()
    assert [(e["name"], e["run_count"]) for e in experiments] == [("mnist", 2), ("cifar", 1)]


def test_unknown_api_path_returns_404():
    assert client.get("/api/nope").status_code == 404


def test_runs_empty_db():
    response = client.get("/api/runs")
    assert response.status_code == 200
    assert response.json() == []


def test_runs_newest_first_with_params_and_latest_metrics(seeded):
    a, b, c = seeded

    runs = client.get("/api/runs").json()
    assert [run["id"] for run in runs] == [c, b, a]
    run_a = runs[2]
    assert run_a["name"] == "a"
    assert run_a["experiment"] == "mnist"
    assert run_a["status"] == "FINISHED"
    assert run_a["end_time"] is not None
    assert run_a["params"] == {"batch_size": "64", "lr": "0.001"}
    assert run_a["tags"] == {"gpu": "a100"}
    assert run_a["metrics"] == {"acc": 0.8, "loss": 0.4}
    assert runs[1]["params"] == runs[1]["tags"] == runs[1]["metrics"] == {}
    assert runs[1]["end_time"] is None
    assert runs[0]["status"] == "FAILED"


def test_runs_filters(seeded):
    a, b, c = seeded

    def ids(**params):
        response = client.get("/api/runs", params=params)
        assert response.status_code == 200
        return [run["id"] for run in response.json()]

    assert ids(experiment="mnist") == [b, a]
    assert ids(status="FAILED") == [c]
    assert ids(status="RUNNING") == [b]
    assert ids(experiment="mnist", status="FINISHED") == [a]
    assert ids(experiment="cifar", status="RUNNING") == []
    assert ids(limit=2) == [c, b]
    assert ids(experiment="mnist", limit=1) == [b]


def test_runs_unknown_experiment_returns_empty_list(seeded):
    response = client.get("/api/runs", params={"experiment": "nope"})
    assert response.status_code == 200
    assert response.json() == []


def test_runs_rejects_bad_status_and_limit():
    assert client.get("/api/runs", params={"status": "DONE"}).status_code == 422
    assert client.get("/api/runs", params={"limit": 0}).status_code == 422


def test_run_detail(seeded):
    a, b, c = seeded

    response = client.get(f"/api/runs/{a}")
    assert response.status_code == 200
    run = response.json()
    assert run["id"] == a
    assert run["name"] == "a"
    assert run["experiment"] == "mnist"
    assert run["status"] == "FINISHED"
    assert run["start_time"].endswith("Z")
    assert run["end_time"].endswith("Z")
    assert run["params"] == {"batch_size": "64", "lr": "0.001"}
    assert run["tags"] == {"gpu": "a100"}
    assert run["metrics"] == {"acc": 0.8, "loss": 0.4}
    assert run["metric_keys"] == ["acc", "loss"]

    empty = client.get(f"/api/runs/{b}").json()
    assert empty["metrics"] == {}
    assert empty["metric_keys"] == []
    assert empty["end_time"] is None


def test_run_detail_matches_list_entry(seeded):
    for listed in client.get("/api/runs").json():
        detail = client.get(f"/api/runs/{listed['id']}").json()
        assert detail.pop("metric_keys") == list(listed["metrics"])
        assert detail == listed


def test_run_detail_unknown_id_returns_404(seeded):
    response = client.get("/api/runs/999")
    assert response.status_code == 404
    assert response.json() == {"detail": "run 999 not found"}


def test_run_detail_rejects_non_integer_id():
    assert client.get("/api/runs/abc").status_code == 422


def test_metric_series_auto_steps(seeded):
    a, b, c = seeded
    points = client.get(f"/api/runs/{a}/metrics/loss").json()
    assert [(p["step"], p["value"]) for p in points] == [(0, 0.9), (1, 0.4)]


def test_metric_series_ordered_by_step():
    with exptrack.start_run(experiment="mnist") as run:
        run.log_metric("loss", 0.5, step=2)
        run.log_metric("loss", 0.9, step=0)
        run.log_metric("loss", 0.7, step=1)
        run.log_metric("acc", 0.1)

    response = client.get(f"/api/runs/{run.id}/metrics/loss")
    assert response.status_code == 200
    points = response.json()
    assert [(p["step"], p["value"]) for p in points] == [(0, 0.9), (1, 0.7), (2, 0.5)]
    assert set(points[0]) == {"step", "value", "timestamp"}
    assert points[0]["timestamp"].endswith("Z")


def test_metric_series_key_with_slash():
    with exptrack.start_run(experiment="mnist") as run:
        run.log_metric("train/loss", 0.3)

    points = client.get(f"/api/runs/{run.id}/metrics/train/loss").json()
    assert [(p["step"], p["value"]) for p in points] == [(0, 0.3)]


def test_metric_series_unknown_run_or_key_returns_404(seeded):
    a, b, c = seeded

    response = client.get("/api/runs/999/metrics/loss")
    assert response.status_code == 404
    assert response.json() == {"detail": "run 999 not found"}

    response = client.get(f"/api/runs/{a}/metrics/nope")
    assert response.status_code == 404
    assert response.json() == {"detail": f"run {a} has no metric 'nope'"}

    # The key exists on another run, but not on this one.
    assert client.get(f"/api/runs/{b}/metrics/loss").status_code == 404
