"""FastAPI application serving the exptrack API and dashboard."""

from contextlib import closing
from typing import Annotated, Literal

from fastapi import FastAPI, Query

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


@app.get("/api/runs")
def list_runs(
    experiment: str | None = None,
    status: Literal["RUNNING", "FINISHED", "FAILED"] | None = None,
    limit: Annotated[int | None, Query(ge=1)] = None,
) -> list[dict]:
    """Runs newest first, each with its experiment name, params, tags and latest metrics.

    An unknown experiment name returns ``[]``.
    """
    with closing(store.connect()) as conn:
        names = {e["id"]: e["name"] for e in store.list_experiments(conn)}
        experiment_id = None
        if experiment is not None:
            experiment_id = next((i for i, n in names.items() if n == experiment), None)
            if experiment_id is None:
                return []
        runs = store.list_runs(conn, experiment_id)
        ids = [run["id"] for run in runs if status in (None, run["status"])][:limit]
        # ponytail: a few queries per run; fine locally, batch them if run lists get big.
        return [_run_detail(conn, run_id, names) for run_id in ids]


def _run_detail(conn, run_id: int, names: dict[int, str]) -> dict:
    run = store.get_run(conn, run_id)
    return run | {
        "experiment": names[run["experiment_id"]],
        "metrics": store.latest_metrics(conn, run_id),
    }
