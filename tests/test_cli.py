import os
import subprocess

import pytest

import exptrack
from exptrack import __version__, store
from exptrack.cli import main


def test_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"exptrack {__version__}"


def test_help_lists_subcommands(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    out = capsys.readouterr().out
    assert "runs" in out
    assert "--db" in out


def test_no_command_prints_help(capsys):
    assert main([]) == 0
    assert "usage: exptrack" in capsys.readouterr().out


def test_db_overrides_env(tmp_path, capsys):
    other = tmp_path / "other.db"
    conn = store.connect(other)
    _make_runs(conn, "only-in-other", 1)
    conn.close()

    assert main(["--db", str(other), "runs", "ls"]) == 0
    assert "only-in-other" in capsys.readouterr().out
    assert os.environ["EXPTRACK_DB_PATH"] == str(other)


def test_console_script_installed():
    out = subprocess.run(["exptrack", "--version"], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == f"exptrack {__version__}"


def _make_runs(conn, experiment, count):
    exp = store.get_or_create_experiment(conn, experiment)
    return [store.create_run(conn, exp, f"{experiment}-{i}") for i in range(count)]


def test_runs_without_subcommand_prints_help(capsys):
    assert main(["runs"]) == 0
    assert "usage: exptrack runs" in capsys.readouterr().out


def test_runs_ls_empty(capsys):
    assert main(["runs", "ls"]) == 0
    assert "No runs yet" in capsys.readouterr().out


def test_runs_ls_table(db, capsys):
    conn = store.connect(db)
    [finished] = _make_runs(conn, "mnist", 1)
    conn.execute(
        "UPDATE runs SET start_time = '2026-01-02T03:04:05.000Z', "
        "end_time = '2026-01-02T04:05:07.500Z', status = 'FINISHED' WHERE id = ?",
        (finished,),
    )
    conn.commit()
    [running] = _make_runs(conn, "cifar", 1)
    conn.close()

    assert main(["runs", "ls"]) == 0
    header, first, second = capsys.readouterr().out.splitlines()
    assert header.split() == ["ID", "EXPERIMENT", "NAME", "STATUS", "STARTED", "(UTC)", "DURATION"]
    assert first.split()[:4] == [str(running), "cifar", "cifar-0", "RUNNING"]
    assert second.split() == [
        str(finished),
        "mnist",
        "mnist-0",
        "FINISHED",
        "2026-01-02",
        "03:04:05",
        "1:01:02",
    ]
    # Columns are aligned: NAME starts at the same offset on every line.
    assert first.index("cifar-0") == second.index("mnist-0") == header.index("NAME")


def test_runs_ls_experiment_filter_and_limit(db, capsys):
    conn = store.connect(db)
    mnist = _make_runs(conn, "mnist", 3)
    _make_runs(conn, "cifar", 2)
    conn.close()

    assert main(["runs", "ls", "--experiment", "mnist", "--limit", "2"]) == 0
    ids = [line.split()[0] for line in capsys.readouterr().out.splitlines()[1:]]
    assert ids == [str(mnist[2]), str(mnist[1])]


def test_runs_ls_default_limit_is_20(db, capsys):
    conn = store.connect(db)
    _make_runs(conn, "mnist", 25)
    conn.close()

    assert main(["runs", "ls"]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 1 + 20


def test_runs_ls_unknown_experiment(capsys):
    assert main(["runs", "ls", "--experiment", "nope"]) == 1
    assert "no experiment named 'nope'" in capsys.readouterr().err


def test_runs_ls_rejects_non_positive_limit(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["runs", "ls", "--limit", "0"])
    assert exc.value.code == 2
    assert "must be at least 1" in capsys.readouterr().err


def test_runs_ls_rejects_non_integer_limit(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["runs", "ls", "--limit", "abc"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "argument --limit: invalid int value: 'abc'" in err
    assert "_positive_int" not in err


def test_runs_show_all_sections(db, capsys):
    conn = store.connect(db)
    [run_id] = _make_runs(conn, "mnist", 1)
    store.log_params(conn, run_id, {"lr": 0.001, "batch_size": 64})
    store.set_tag(conn, run_id, "gpu", "a100")
    store.log_metric(conn, run_id, "loss", 0.9)
    store.log_metric(conn, run_id, "loss", 0.25)
    store.log_metric(conn, run_id, "acc", 0.8)
    conn.execute(
        "UPDATE runs SET start_time = '2026-01-02T03:04:05.000Z', "
        "end_time = '2026-01-02T03:05:06.000Z', status = 'FINISHED' WHERE id = ?",
        (run_id,),
    )
    conn.commit()
    conn.close()

    assert main(["runs", "show", str(run_id)]) == 0
    out = capsys.readouterr().out
    assert out.splitlines()[0] == f"Run {run_id}: mnist-0"
    lines = [line.split() for line in out.splitlines()]
    assert ["experiment", "mnist"] in lines
    assert ["status", "FINISHED"] in lines
    assert ["started", "2026-01-02", "03:04:05", "UTC"] in lines
    assert ["ended", "2026-01-02", "03:05:06", "UTC"] in lines
    assert ["duration", "0:01:01"] in lines
    assert out.index("Params") < out.index("Tags") < out.index("Metrics (latest)")
    assert ["batch_size", "64"] in lines
    assert ["lr", "0.001"] in lines
    assert ["gpu", "a100"] in lines
    assert ["loss", "0.25"] in lines
    assert ["acc", "0.8"] in lines
    assert ["loss", "0.9"] not in lines


def test_runs_show_running_run_without_data(db, capsys):
    conn = store.connect(db)
    [run_id] = _make_runs(conn, "mnist", 1)
    conn.close()

    assert main(["runs", "show", str(run_id)]) == 0
    lines = [line.split() for line in capsys.readouterr().out.splitlines()]
    assert ["status", "RUNNING"] in lines
    assert ["ended", "-"] in lines
    assert lines.count(["(none)"]) == 3


def test_runs_compare_marks_differing_rows(db, capsys):
    conn = store.connect(db)
    first, second, third = _make_runs(conn, "mnist", 3)
    store.log_params(conn, first, {"lr": 0.001, "batch_size": 64})
    store.log_params(conn, second, {"lr": 0.0003, "batch_size": 64})
    store.log_params(conn, third, {"lr": 0.001, "batch_size": 64, "seed": 1})
    store.log_metric(conn, first, "loss", 0.9)
    store.log_metric(conn, first, "loss", 0.5)
    store.log_metric(conn, second, "loss", 0.5)
    store.log_metric(conn, third, "loss", 0.5)
    store.log_metric(conn, first, "acc", 0.8)
    conn.close()

    assert main(["runs", "compare", str(first), str(second), str(third)]) == 0
    header, *rows = capsys.readouterr().out.splitlines()
    assert header.split() == ["KEY", str(first), str(second), str(third)]
    assert [row.split() for row in rows] == [
        ["params.batch_size", "64", "64", "64"],
        ["*", "params.lr", "0.001", "0.0003", "0.001"],
        ["*", "params.seed", "-", "-", "1"],
        ["*", "metrics.acc", "0.8", "-", "-"],
        ["metrics.loss", "0.5", "0.5", "0.5"],
    ]
    # Unmarked rows keep the KEY column aligned with marked ones.
    assert rows[0].index("params") == rows[1].index("params") == header.index("KEY")


def test_runs_compare_requires_two_ids(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["runs", "compare", "1"])
    assert exc.value.code == 2
    assert "usage: exptrack runs compare" in capsys.readouterr().err


def test_runs_compare_unknown_runs(db, capsys):
    conn = store.connect(db)
    [run_id] = _make_runs(conn, "mnist", 1)
    conn.close()

    assert main(["runs", "compare", str(run_id), "41", "42"]) == 1
    captured = capsys.readouterr()
    assert "no run with id 41, 42" in captured.err
    assert captured.out == ""


def test_runs_show_unknown_run(capsys):
    assert main(["runs", "show", "42"]) == 1
    captured = capsys.readouterr()
    assert "no run with id 42" in captured.err
    assert captured.out == ""


def _count(conn, table, run_id):
    return conn.execute(f"SELECT COUNT(*) FROM {table} WHERE run_id = ?", (run_id,)).fetchone()[0]


def test_runs_delete_yes_cascades(db, capsys):
    conn = store.connect(db)
    doomed, kept = _make_runs(conn, "mnist", 2)
    for run_id in (doomed, kept):
        store.log_param(conn, run_id, "lr", 0.1)
        store.log_metric(conn, run_id, "loss", 0.5)
        store.set_tag(conn, run_id, "gpu", "a100")

    assert main(["runs", "delete", "--yes", str(doomed)]) == 0
    assert f"Deleted 1 run(s): {doomed}" in capsys.readouterr().out
    assert store.get_run(conn, doomed) is None
    assert store.get_run(conn, kept) is not None
    for table in ("params", "metrics", "tags"):
        assert _count(conn, table, doomed) == 0
        assert _count(conn, table, kept) == 1
    conn.close()


def test_runs_delete_prompts_and_aborts(db, capsys, monkeypatch):
    conn = store.connect(db)
    [run_id] = _make_runs(conn, "mnist", 1)
    monkeypatch.setattr("builtins.input", lambda prompt: "n")

    assert main(["runs", "delete", str(run_id)]) == 1
    assert "Aborted." in capsys.readouterr().out
    assert store.get_run(conn, run_id) is not None
    conn.close()


def test_runs_delete_prompt_confirmed(db, monkeypatch):
    conn = store.connect(db)
    first, second = _make_runs(conn, "mnist", 2)
    prompts = []
    monkeypatch.setattr("builtins.input", lambda prompt: prompts.append(prompt) or "y")

    assert main(["runs", "delete", str(first), str(second)]) == 0
    assert prompts == [f"Delete 2 run(s) ({first}, {second}) and all their data? [y/N] "]
    assert store.list_runs(conn) == []
    conn.close()


def test_runs_delete_closed_stdin_aborts(db, monkeypatch):
    conn = store.connect(db)
    [run_id] = _make_runs(conn, "mnist", 1)

    def eof(prompt):
        raise EOFError

    monkeypatch.setattr("builtins.input", eof)
    assert main(["runs", "delete", str(run_id)]) == 1
    assert store.get_run(conn, run_id) is not None
    conn.close()


def test_runs_delete_unknown_ids_reported_others_deleted(db, capsys):
    conn = store.connect(db)
    [run_id] = _make_runs(conn, "mnist", 1)

    assert main(["runs", "delete", "-y", "41", str(run_id), "42"]) == 1
    captured = capsys.readouterr()
    assert "no run with id 41, 42" in captured.err
    assert f"Deleted 1 run(s): {run_id}" in captured.out
    assert store.get_run(conn, run_id) is None
    conn.close()


@pytest.fixture
def uvicorn_calls(monkeypatch):
    calls = []
    monkeypatch.setattr("uvicorn.run", lambda app, **kwargs: calls.append((app, kwargs)))
    monkeypatch.delenv("UVICORN_HOST", raising=False)
    monkeypatch.delenv("UVICORN_PORT", raising=False)
    return calls


def test_serve_defaults(uvicorn_calls):
    from exptrack.app import app

    assert main(["serve"]) == 0
    assert uvicorn_calls == [(app, {"host": "127.0.0.1", "port": 8000})]


def test_serve_host_port_and_db(tmp_path, uvicorn_calls):
    other = str(tmp_path / "other.db")
    assert main(["--db", other, "serve", "--host", "0.0.0.0", "--port", "9000"]) == 0
    assert uvicorn_calls[0][1] == {"host": "0.0.0.0", "port": 9000}
    assert os.environ["EXPTRACK_DB_PATH"] == other


def test_serve_reads_uvicorn_env(uvicorn_calls, monkeypatch):
    monkeypatch.setenv("UVICORN_HOST", "10.0.0.1")
    monkeypatch.setenv("UVICORN_PORT", "8123")
    assert main(["serve"]) == 0
    assert uvicorn_calls[0][1] == {"host": "10.0.0.1", "port": 8123}


def test_runs_from_python_api(capsys):
    with exptrack.start_run(experiment="mnist", name="baseline") as ok:
        ok.log_params({"lr": 0.001})
        ok.log_metric("loss", 0.9)
        ok.log_metric("loss", 0.2)
    with pytest.raises(RuntimeError), exptrack.start_run(experiment="mnist", name="broken") as bad:
        bad.log_param("lr", 0.1)
        raise RuntimeError("diverged")

    assert main(["runs", "ls"]) == 0
    rows = [line.split()[:4] for line in capsys.readouterr().out.splitlines()[1:]]
    assert rows == [
        [str(bad.id), "mnist", "broken", "FAILED"],
        [str(ok.id), "mnist", "baseline", "FINISHED"],
    ]

    assert main(["runs", "show", str(bad.id)]) == 0
    lines = [line.split() for line in capsys.readouterr().out.splitlines()]
    assert ["status", "FAILED"] in lines
    assert ["lr", "0.1"] in lines

    assert main(["runs", "compare", str(ok.id), str(bad.id)]) == 0
    rows = [row.split() for row in capsys.readouterr().out.splitlines()[1:]]
    assert rows == [["*", "params.lr", "0.001", "0.1"], ["*", "metrics.loss", "0.2", "-"]]


@pytest.mark.parametrize(
    "argv",
    [
        ["nope"],
        ["runs", "nope"],
        ["runs", "show"],
        ["runs", "show", "abc"],
        ["runs", "compare", "1", "abc"],
        ["runs", "delete"],
        ["runs", "delete", "-y", "abc"],
        ["serve", "--port", "abc"],
    ],
)
def test_usage_errors_exit_2(argv, capsys):
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2
    assert "error:" in capsys.readouterr().err


def test_runs_delete_only_unknown_ids(capsys):
    assert main(["runs", "delete", "-y", "42"]) == 1
    captured = capsys.readouterr()
    assert "no run with id 42" in captured.err
    assert captured.out == ""
