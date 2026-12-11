import os
import subprocess

import pytest

from exptrack import __version__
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
    path = str(tmp_path / "other.db")
    assert main(["--db", path, "runs"]) == 0
    assert os.environ["EXPTRACK_DB_PATH"] == path


def test_console_script_installed():
    out = subprocess.run(["exptrack", "--version"], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == f"exptrack {__version__}"
