"""Export runs as flat rows: run fields, then one column per param and per latest metric."""

import csv
import io
import json
import sqlite3

from exptrack import store

RUN_COLUMNS = ("id", "experiment", "name", "status", "start_time", "end_time")
FORMATS = ("csv", "json")


def export_rows(conn: sqlite3.Connection, experiment_id: int | None = None) -> list[dict]:
    """One dict per run, newest first, optionally only runs in ``experiment_id``.

    Columns are ``RUN_COLUMNS``, then ``params.<key>`` and ``metrics.<key>`` (latest value),
    each sorted by key. Every row has every column; a run that lacks one gets ``None``.
    """
    names = {e["id"]: e["name"] for e in store.list_experiments(conn)}
    # ponytail: a few queries per run, like /api/runs; batch them if exports get big.
    runs = [store.get_run(conn, run["id"]) for run in store.list_runs(conn, experiment_id)]
    metrics = [store.latest_metrics(conn, run["id"]) for run in runs]
    param_keys = sorted({key for run in runs for key in run["params"]})
    metric_keys = sorted({key for values in metrics for key in values})
    rows = []
    for run, values in zip(runs, metrics, strict=True):
        row = {key: run.get(key) for key in RUN_COLUMNS}
        row["experiment"] = names[run["experiment_id"]]
        row |= {f"params.{key}": run["params"].get(key) for key in param_keys}
        row |= {f"metrics.{key}": values.get(key) for key in metric_keys}
        rows.append(row)
    return rows


def dumps(rows: list[dict], fmt: str) -> str:
    """Serialize ``export_rows`` output as CSV (header row, ``None`` as empty) or JSON."""
    if fmt == "json":
        return json.dumps(rows, indent=2) + "\n"
    if fmt != "csv":
        raise ValueError(f"unknown export format {fmt!r}, expected csv or json")
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]) if rows else RUN_COLUMNS)
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()
