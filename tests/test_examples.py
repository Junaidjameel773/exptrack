import runpy
from pathlib import Path

from exptrack import store

EXAMPLE = Path(__file__).parent.parent / "examples" / "train_toy.py"


def test_train_toy_logs_one_comparable_run_per_learning_rate(capsys):
    namespace = runpy.run_path(str(EXAMPLE), run_name="__main__")
    assert "Logged runs [1, 2, 3, 4]" in capsys.readouterr().out

    conn = store.connect()
    experiment_id = store.get_or_create_experiment(conn, "toy-linreg")
    runs = [store.get_run(conn, r["id"]) for r in store.list_runs(conn, experiment_id)]
    assert len(runs) == len(namespace["LEARNING_RATES"])
    assert all(r["status"] == "FINISHED" for r in runs)
    assert sorted(float(r["params"]["lr"]) for r in runs) == namespace["LEARNING_RATES"]

    for r in runs:
        losses = store.get_metric_history(conn, r["id"], "train/loss")
        assert [p["step"] for p in losses] == list(range(namespace["EPOCHS"]))

    # The largest learning rate converges to the true line y = 3x + 2 within 50 epochs.
    best = next(r for r in runs if r["params"]["lr"] == "0.5")
    latest = store.latest_metrics(conn, best["id"])
    assert abs(latest["w"] - 3) < 0.1
    assert abs(latest["b"] - 2) < 0.1
