import os
import subprocess

import pytest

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
