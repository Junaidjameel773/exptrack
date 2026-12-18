"""Export tests: `exptrack export` and GET /api/runs/export. Each test gets its own temp DB."""

import csv
import io
import json

import pytest
from fastapi.testclient import TestClient

import exptrack
from exptrack import export, store
from exptrack.app import app
from exptrack.cli import main

client = TestClient(app)


@pytest.fixture
def runs():
    """mnist: a (lr, loss 0.4 latest) and b (lr, dropout, acc); cifar: c with nothing logged."""
    with exptrack.start_run(experiment="mnist", name="a") as a:
        a.log_param("lr", 0.1)
        a.log_metric("loss", 0.9)
        a.log_metric("loss", 0.4)
    with exptrack.start_run(experiment="mnist", name="b") as b:
        b.log_params({"lr": 0.01, "dropout": 0.2})
        b.log_metric("acc", 0.97)
    with exptrack.start_run(experiment="cifar", name="c") as c:
        pass
    return a.id, b.id, c.id


def test_export_rows_flat_columns_newest_first(db, runs):
    a, b, c = runs
    conn = store.connect(db)
    rows = export.export_rows(conn)
    conn.close()
    assert [row["id"] for row in rows] == [c, b, a]
    assert list(rows[0]) == [
        *export.RUN_COLUMNS,
        "params.dropout",
        "params.lr",
        "metrics.acc",
        "metrics.loss",
    ]
    by_name = {row["name"]: row for row in rows}
    assert by_name["a"]["experiment"] == "mnist" and by_name["a"]["status"] == "FINISHED"
    assert by_name["a"]["params.lr"] == "0.1" and by_name["a"]["params.dropout"] is None
    assert by_name["a"]["metrics.loss"] == 0.4 and by_name["a"]["metrics.acc"] is None
    assert by_name["c"]["experiment"] == "cifar" and by_name["c"]["end_time"]


def test_cli_export_csv_to_stdout(runs, capsys):
    assert main(["export"]) == 0
    out = capsys.readouterr().out
    rows = list(csv.DictReader(io.StringIO(out)))
    assert [row["name"] for row in rows] == ["c", "b", "a"]
    assert rows[2]["metrics.loss"] == "0.4"
    # Missing values are empty cells.
    assert rows[2]["params.dropout"] == "" and rows[0]["params.lr"] == ""


def test_cli_export_json_with_experiment_filter(runs, capsys):
    assert main(["export", "--format", "json", "--experiment", "mnist"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [row["name"] for row in rows] == ["b", "a"]
    assert rows[0]["metrics.acc"] == 0.97 and rows[0]["metrics.loss"] is None


def test_cli_export_to_file(runs, tmp_path, capsys):
    target = tmp_path / "runs.csv"
    assert main(["export", "-o", str(target)]) == 0
    assert capsys.readouterr().out == ""
    with target.open(newline="") as f:
        assert len(list(csv.DictReader(f))) == 3

    target = tmp_path / "runs.json"
    assert main(["export", "--format", "json", "--output", str(target)]) == 0
    assert len(json.loads(target.read_text())) == 3


def test_cli_export_empty_db(capsys):
    assert main(["export"]) == 0
    assert capsys.readouterr().out.strip() == ",".join(export.RUN_COLUMNS)
    assert main(["export", "--format", "json"]) == 0
    assert json.loads(capsys.readouterr().out) == []


def test_export_infinite_metric_stays_valid(capsys):
    with exptrack.start_run(name="diverged") as run:
        run.log_metric("loss", float("inf"))
        run.log_metric("grad", float("-inf"))

    assert main(["export", "--format", "json"]) == 0
    out = capsys.readouterr().out
    # Strict parse: reject the non-standard Infinity token.
    (row,) = json.loads(out, parse_constant=lambda name: pytest.fail(f"invalid JSON {name}"))
    assert row["metrics.loss"] == "Infinity" and row["metrics.grad"] == "-Infinity"

    assert main(["export"]) == 0
    (row,) = csv.DictReader(io.StringIO(capsys.readouterr().out))
    assert float(row["metrics.loss"]) == float("inf")


def test_dumps_rejects_unknown_format():
    # The CLI and API validate the format first; dumps must not silently fall back to CSV.
    with pytest.raises(ValueError, match="unknown export format 'xml'"):
        export.dumps([], "xml")


def test_cli_export_errors(runs, tmp_path, capsys):
    assert main(["export", "--experiment", "nope"]) == 1
    assert "no experiment named 'nope'" in capsys.readouterr().err
    assert main(["export", "-o", str(tmp_path / "missing" / "runs.csv")]) == 1
    assert "cannot write" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        main(["export", "--format", "xml"])
    assert exc.value.code == 2


def test_api_export_csv_default(runs):
    response = client.get("/api/runs/export")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    assert response.headers["content-disposition"] == 'attachment; filename="runs.csv"'
    rows = list(csv.DictReader(io.StringIO(response.text)))
    assert [row["name"] for row in rows] == ["c", "b", "a"]


def test_api_export_json_by_experiment(runs):
    response = client.get("/api/runs/export?format=json&experiment=cifar")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    assert response.headers["content-disposition"] == 'attachment; filename="runs.json"'
    assert [row["name"] for row in response.json()] == ["c"]


def test_api_export_unknown_experiment_and_bad_format(runs):
    assert client.get("/api/runs/export?format=json&experiment=nope").json() == []
    assert client.get("/api/runs/export?format=xml").status_code == 422
    # The export route must not shadow run detail.
    assert client.get(f"/api/runs/{runs[0]}").json()["name"] == "a"
