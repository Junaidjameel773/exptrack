"""FastAPI application serving the exptrack API and dashboard."""

from contextlib import closing

from fastapi import FastAPI

from exptrack import __version__, store

app = FastAPI(title="exptrack", version=__version__)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


# ponytail: one connection per request; SQLite opens in well under a millisecond.
@app.get("/api/experiments")
def list_experiments() -> list[dict]:
    """All experiments, oldest first, with id, name, created_at and run_count."""
    with closing(store.connect()) as conn:
        return store.list_experiments(conn)
