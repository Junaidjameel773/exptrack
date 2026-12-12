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
