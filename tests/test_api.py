from fastapi.testclient import TestClient

from exptrack import store
from exptrack.app import app

client = TestClient(app)


def test_experiments_empty_db():
    response = client.get("/api/experiments")
    assert response.status_code == 200
    assert response.json() == []


def test_experiments_with_run_counts(db):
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


def _seed_runs(db):
    """mnist: run a (FINISHED, params/tags/metrics), run b (RUNNING); cifar: run c (FAILED)."""
    conn = store.connect(db)
    mnist = store.get_or_create_experiment(conn, "mnist")
    cifar = store.get_or_create_experiment(conn, "cifar")
    a = store.create_run(conn, mnist, "a")
    store.log_params(conn, a, {"lr": 0.001, "batch_size": 64})
    store.set_tag(conn, a, "gpu", "a100")
    store.log_metric(conn, a, "loss", 0.9)
    store.log_metric(conn, a, "loss", 0.4)
    store.log_metric(conn, a, "acc", 0.8)
    store.finish_run(conn, a)
    b = store.create_run(conn, mnist, "b")
    c = store.create_run(conn, cifar, "c")
    store.finish_run(conn, c, "FAILED")
    conn.close()
    return a, b, c


def test_runs_empty_db():
    response = client.get("/api/runs")
    assert response.status_code == 200
    assert response.json() == []


def test_runs_newest_first_with_params_and_latest_metrics(db):
    a, b, c = _seed_runs(db)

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


def test_runs_filters(db):
    a, b, c = _seed_runs(db)

    def ids(**params):
        response = client.get("/api/runs", params=params)
        assert response.status_code == 200
        return [run["id"] for run in response.json()]

    assert ids(experiment="mnist") == [b, a]
    assert ids(status="FAILED") == [c]
    assert ids(experiment="mnist", status="FINISHED") == [a]
    assert ids(experiment="cifar", status="RUNNING") == []
    assert ids(limit=2) == [c, b]
    assert ids(experiment="mnist", limit=1) == [b]


def test_runs_unknown_experiment_returns_empty_list(db):
    _seed_runs(db)
    response = client.get("/api/runs", params={"experiment": "nope"})
    assert response.status_code == 200
    assert response.json() == []


def test_run_detail(db):
    a, b, c = _seed_runs(db)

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


def test_run_detail_unknown_id_returns_404(db):
    _seed_runs(db)
    response = client.get("/api/runs/999")
    assert response.status_code == 404
    assert response.json() == {"detail": "run 999 not found"}


def test_run_detail_rejects_non_integer_id():
    assert client.get("/api/runs/abc").status_code == 422


def test_metric_series_ordered_by_step(db):
    conn = store.connect(db)
    run = store.create_run(conn, store.get_or_create_experiment(conn, "mnist"))
    store.log_metric(conn, run, "loss", 0.5, step=2)
    store.log_metric(conn, run, "loss", 0.9, step=0)
    store.log_metric(conn, run, "loss", 0.7, step=1)
    store.log_metric(conn, run, "acc", 0.1)
    conn.close()

    response = client.get(f"/api/runs/{run}/metrics/loss")
    assert response.status_code == 200
    points = response.json()
    assert [(p["step"], p["value"]) for p in points] == [(0, 0.9), (1, 0.7), (2, 0.5)]
    assert set(points[0]) == {"step", "value", "timestamp"}
    assert points[0]["timestamp"].endswith("Z")


def test_metric_series_key_with_slash(db):
    conn = store.connect(db)
    run = store.create_run(conn, store.get_or_create_experiment(conn, "mnist"))
    store.log_metric(conn, run, "train/loss", 0.3)
    conn.close()

    points = client.get(f"/api/runs/{run}/metrics/train/loss").json()
    assert [(p["step"], p["value"]) for p in points] == [(0, 0.3)]


def test_metric_series_unknown_run_or_key_returns_404(db):
    a, b, c = _seed_runs(db)

    response = client.get("/api/runs/999/metrics/loss")
    assert response.status_code == 404
    assert response.json() == {"detail": "run 999 not found"}

    response = client.get(f"/api/runs/{a}/metrics/nope")
    assert response.status_code == 404
    assert response.json() == {"detail": f"run {a} has no metric 'nope'"}

    # The key exists on another run, but not on this one.
    assert client.get(f"/api/runs/{b}/metrics/loss").status_code == 404


def test_runs_rejects_bad_status_and_limit():
    assert client.get("/api/runs", params={"status": "DONE"}).status_code == 422
    assert client.get("/api/runs", params={"limit": 0}).status_code == 422
