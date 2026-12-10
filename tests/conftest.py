import pytest


@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    """Point EXPTRACK_DB_PATH at a temp file so no test can touch the real data/ directory."""
    path = tmp_path / "exptrack.db"
    monkeypatch.setenv("EXPTRACK_DB_PATH", str(path))
    return path
