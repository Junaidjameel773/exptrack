"""FastAPI application serving the exptrack API and dashboard."""

from contextlib import closing
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, Response
from fastapi.templating import Jinja2Templates

from exptrack import __version__, export, store

app = FastAPI(title="exptrack", version=__version__)
templates = Jinja2Templates(directory=Path(__file__).parent / "templates")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home(request: Request):
    """Dashboard home: every experiment with its run count."""
    with closing(store.connect()) as conn:
        experiments = store.list_experiments(conn)
    return templates.TemplateResponse(request, "index.html", {"experiments": experiments})


# `:path` so names containing "/" work.
@app.get("/experiments/{name:path}", response_class=HTMLResponse, include_in_schema=False)
def experiment_page(request: Request, name: str):
    """Runs of one experiment, newest first, with duration, params and latest metrics."""
    with closing(store.connect()) as conn:
        names = {e["id"]: e["name"] for e in store.list_experiments(conn)}
        experiment_id = next((i for i, n in names.items() if n == name), None)
        if experiment_id is None:
            return _error_page(request, f"No experiment named {name!r}.")
        runs = [_run_detail(conn, r["id"], names) for r in store.list_runs(conn, experiment_id)]
    for run in runs:
        run["duration"] = store.duration(run)
    context = {
        "experiment": name,
        "runs": runs,
        # ponytail: every param key as a column; pick "key" params if tables get too wide.
        "param_keys": sorted({key for run in runs for key in run["params"]}),
        "metric_keys": sorted({key for run in runs for key in run["metrics"]}),
    }
    return templates.TemplateResponse(request, "experiment.html", context)


@app.get("/runs/{run_id}", response_class=HTMLResponse, include_in_schema=False)
def run_page(request: Request, run_id: int):
    """One run: metadata, params and tags tables and a chart per metric (drawn client-side)."""
    with closing(store.connect()) as conn:
        if store.get_run(conn, run_id) is None:
            return _error_page(request, f"No run with id {run_id}.")
        names = {e["id"]: e["name"] for e in store.list_experiments(conn)}
        run = _run_detail(conn, run_id, names)
    run["duration"] = store.duration(run)
    return templates.TemplateResponse(request, "run.html", {"run": run})


@app.get("/compare", response_class=HTMLResponse, include_in_schema=False)
def compare_page(request: Request, ids: Annotated[list[str], Query()] = []):  # noqa: B006
    """Runs side by side: params diff table and one overlaid chart per metric key.

    Accepts ``?ids=1,2,3`` and also ``?ids=1&ids=2`` (the no-JavaScript form submit).
    """
    parts = [part.strip() for value in ids for part in value.split(",") if part.strip()]
    if not all(part.isdecimal() for part in parts):  # not isdigit: int("²") raises
        return _error_page(request, "Run ids must be integers, e.g. /compare?ids=1,2.", 400)
    run_ids = list(dict.fromkeys(map(int, parts)))
    if len(run_ids) < 2:
        return _error_page(request, "Select at least two runs to compare.", 400)
    with closing(store.connect()) as conn:
        missing = [str(i) for i in run_ids if store.get_run(conn, i) is None]
        if missing:
            return _error_page(request, f"No run with id {', '.join(missing)}.")
        names = {e["id"]: e["name"] for e in store.list_experiments(conn)}
        runs = [_run_detail(conn, run_id, names) for run_id in run_ids]
    params = [
        (key, values, len(set(values)) > 1)
        for key in sorted({key for run in runs for key in run["params"]})
        for values in [[run["params"].get(key, "-") for run in runs]]
    ]
    context = {
        "runs": runs,
        "params": params,
        "metric_keys": sorted({key for run in runs for key in run["metrics"]}),
        "chart_runs": [{"id": r["id"], "name": r["name"], "keys": [*r["metrics"]]} for r in runs],
    }
    return templates.TemplateResponse(request, "compare.html", context)


def _error_page(request: Request, message: str, status_code: int = 404) -> HTMLResponse:
    title = "Not found" if status_code == 404 else "Bad request"
    context = {"title": title, "message": message}
    return templates.TemplateResponse(request, "error.html", context, status_code=status_code)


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


# Declared before /api/runs/{run_id}, which would otherwise match "export" and reject it.
@app.get("/api/runs/export")
def export_runs(format: Literal["csv", "json"] = "csv", experiment: str | None = None) -> Response:
    """Every run as one row: run fields, ``params.<key>`` and latest ``metrics.<key>`` columns.

    Served as a ``runs.csv`` / ``runs.json`` download. An unknown experiment exports no runs.
    """
    with closing(store.connect()) as conn:
        ids = {e["name"]: e["id"] for e in store.list_experiments(conn)}
        unknown = experiment is not None and experiment not in ids
        rows = [] if unknown else export.export_rows(conn, ids.get(experiment))
    return Response(
        export.dumps(rows, format),
        media_type="text/csv" if format == "csv" else "application/json",
        headers={"Content-Disposition": f'attachment; filename="runs.{format}"'},
    )


@app.get("/api/runs/{run_id}")
def get_run(run_id: int) -> dict:
    """One run with its experiment name, params, tags, latest metrics and sorted metric keys.

    An unknown id returns 404.
    """
    with closing(store.connect()) as conn:
        if store.get_run(conn, run_id) is None:
            raise HTTPException(status_code=404, detail=f"run {run_id} not found")
        names = {e["id"]: e["name"] for e in store.list_experiments(conn)}
        run = _run_detail(conn, run_id, names)
    return run | {"metric_keys": list(run["metrics"])}


# `:path` so keys like "train/loss" work.
@app.get("/api/runs/{run_id}/metrics/{key:path}")
def get_metric_series(run_id: int, key: str) -> list[dict]:
    """Every point of metric ``key`` as ``{step, value, timestamp}``, ordered by step.

    An unknown run or a key the run never logged returns 404.
    """
    with closing(store.connect()) as conn:
        if store.get_run(conn, run_id) is None:
            raise HTTPException(status_code=404, detail=f"run {run_id} not found")
        points = store.get_metric_history(conn, run_id, key)
    if not points:
        raise HTTPException(status_code=404, detail=f"run {run_id} has no metric {key!r}")
    return points


def _run_detail(conn, run_id: int, names: dict[int, str]) -> dict:
    run = store.get_run(conn, run_id)
    return run | {
        "experiment": names[run["experiment_id"]],
        "metrics": store.latest_metrics(conn, run_id),
    }
