<div align="center">

# exptrack

**Lightweight ML experiment tracker: log runs, params and metrics to SQLite and compare them in a web dashboard.**

[![CI](https://github.com/Junaidjameel773/exptrack/actions/workflows/ci.yml/badge.svg)](https://github.com/Junaidjameel773/exptrack/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/status-active%20development-orange.svg)](#roadmap)

</div>

---

exptrack is a small, self-hosted alternative to heavyweight experiment-tracking platforms. Add two lines to a training script to record hyperparameters and metrics, then open a local dashboard to compare runs side by side and plot training curves. Everything lives in a single SQLite file: no server to provision, no account to create.

## Features

| Feature | Description | Status |
| --- | --- | --- |
| Health endpoint | `GET /health` returns service status and version | Done |
| SQLite storage | Experiments, runs, params, metrics and tags in one file | Done |
| Python API | `exptrack.start_run()` context manager with `log_param()`, `log_metric()`, `set_tag()` | Done |
| CLI | `exptrack runs ls`, `show`, `compare`, `delete`, `serve` | Done |
| REST API | JSON endpoints for experiments, runs and metric series | Done |
| Web dashboard | Browse experiments and runs in the browser; run charts refresh live while a run is `RUNNING` | Done |
| Run comparison | Side-by-side param/metric diff of selected runs | Done |
| Metric plots | Interactive Plotly training curves, overlaid across runs | Done |
| Export | Runs to CSV / JSON from the CLI or REST API | Done |
| Example script | `examples/train_toy.py`: dependency-free toy training loop logging runs at several learning rates | Done |
| Usage guide | [`docs/usage.md`](docs/usage.md): configuration, Python API, CLI, dashboard (with screenshots) and REST API | Done |

## Architecture

```mermaid
flowchart LR
    script["Training script"] -->|"Python API"| core
    cli["exptrack CLI"] --> core
    subgraph exptrack
        core["Tracking core"] --> db[("SQLite file")]
        api["FastAPI REST API"] --> core
        dash["Dashboard (HTML + Plotly)"] -->|"fetch JSON"| api
    end
    browser["Browser"] --> dash
```

## Quick start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Junaidjameel773/exptrack.git
cd exptrack
uv sync
uv run exptrack serve       # --host/--port, default 127.0.0.1:8000
curl http://127.0.0.1:8000/health
# {"status":"ok","version":"0.0.1"}
```

To see some data, log a few toy runs (linear regression at four learning rates, no extra
dependencies), then open the `toy-linreg` experiment in the dashboard and compare them:

```bash
uv run python examples/train_toy.py
```

## Configuration

Copy `.env.example` to `.env` and run commands with `uv run --env-file .env ...`.

| Variable | Default | Description |
| --- | --- | --- |
| `EXPTRACK_DB_PATH` | `data/exptrack.db` | Path to the SQLite database file (parent directory is created if missing) |
| `UVICORN_HOST` | `127.0.0.1` | Server bind host |
| `UVICORN_PORT` | `8000` | Server bind port |

## API and usage

The [usage guide](docs/usage.md) walks through every Python function, CLI command and dashboard page with examples. The tables below are the quick reference.

### REST API

| Method | Path | Description | Status |
| --- | --- | --- | --- |
| `GET` | `/health` | Service status and version | Done |
| `GET` | `/api/experiments` | List experiments, oldest first: `id`, `name`, `created_at`, `run_count` (empty DB returns `[]`) | Done |
| `GET` | `/api/runs?experiment=&status=&limit=` | List runs newest first, each with `experiment`, `params`, `tags` and latest `metrics`; filter by experiment name and status (`RUNNING`, `FINISHED`, `FAILED`); unknown experiment returns `[]` | Done |
| `GET` | `/api/runs/export?format=&experiment=` | Download runs as `runs.csv` (default) or `runs.json`: one row per run, newest first, with `id`, `experiment`, `name`, `status`, `start_time`, `end_time`, then `params.<key>` and latest `metrics.<key>` columns (empty / `null` when a run lacks one; infinite metrics become `"Infinity"` in JSON); unknown experiment exports no runs | Done |
| `GET` | `/api/runs/{id}` | Run detail: metadata, `experiment`, `params`, `tags`, latest `metrics` and sorted `metric_keys` (shape below); unknown id returns 404 `{"detail": "run 7 not found"}` | Done |
| `GET` | `/api/runs/{id}/metrics/{key}` | Metric series for plotting: list of `{"step", "value", "timestamp"}` ordered by step; keys may contain `/` (`train/loss`); unknown run or metric key returns 404 | Done |

`GET /api/runs/1` response:

```json
{
  "id": 1,
  "experiment_id": 1,
  "experiment": "mnist",
  "name": "baseline",
  "status": "FINISHED",
  "start_time": "2026-12-11T09:01:40.123Z",
  "end_time": "2026-12-11T09:22:47.456Z",
  "params": {"batch_size": "64", "lr": "0.001"},
  "tags": {"gpu": "a100"},
  "metrics": {"acc": 0.97, "loss": 0.08},
  "metric_keys": ["acc", "loss"]
}
```

### Dashboard

Run `exptrack serve` and open http://127.0.0.1:8000/. Pages are server-rendered HTML (Jinja2, no frontend build step).

| Path | Page | Status |
| --- | --- | --- |
| `/` | Experiments with run counts, each linking to its runs page; works without JavaScript | Done |
| `/experiments/{name}` | Runs newest first: status badge, duration, every param and latest metric; click a header to sort, tick 2+ runs and press Compare; unknown name shows a 404 page | Done |
| `/runs/{id}` | Run metadata, params and tags, plus one Plotly step-vs-value chart per metric (Plotly.js from CDN, data from the metric series endpoint); while the run is `RUNNING` the charts refresh every 5 s without a page reload (new metric keys get a chart, zoom is kept) and polling stops once it is `FINISHED` or `FAILED`; unknown id shows a 404 page | Done |
| `/compare?ids=1,2,3` | Params table with differing rows highlighted, then one chart per metric key (union across runs) with a trace per run, legend by run name; also accepts `?ids=1&ids=2`; fewer than two or non-integer ids give a 400 page, unknown ids a 404 page | Done |

### Python API

```python
import exptrack

with exptrack.start_run(experiment="mnist", name="baseline") as run:
    run.log_params({"lr": 1e-3, "batch_size": 64})
    run.set_tag("gpu", "a100")
    for epoch in range(10):
        run.log_metric("loss", train_one_epoch(), step=epoch)
```

The run is marked `FINISHED` when the block exits, or `FAILED` if an exception escapes (the exception is re-raised). Runs are written to `EXPTRACK_DB_PATH`.

| Call | Description | Status |
| --- | --- | --- |
| `exptrack.start_run(experiment="default", name=None)` | Start a run (experiment created if missing); returns a `Run` | Done |
| `run.id`, `run.experiment` | Run id and experiment name | Done |
| `run.log_param(key, value)` / `run.log_params(dict)` | Log params, stored as text; changing a logged value raises `ValueError` | Done |
| `run.log_metric(key, value, step=None)` | Log a metric point; without `step` it auto-increments per key | Done |
| `run.set_tag(key, value)` | Set a tag, overwriting any previous value | Done |
| `exptrack.log_param()`, `exptrack.log_metric()`, `exptrack.set_tag()` | Same as the `Run` methods, applied to the innermost active `start_run` block; `RuntimeError` if none | Done |
| `exptrack.active_run()` | The innermost active `Run`; `RuntimeError` if none | Done |

### CLI

```bash
$ exptrack runs ls --experiment mnist
ID  EXPERIMENT  NAME      STATUS    STARTED (UTC)        DURATION
2   mnist       tuned-lr  RUNNING   2026-12-11 09:30:12  0:04:51
1   mnist       baseline  FINISHED  2026-12-11 09:01:40  0:21:07
```

| Command | Description | Status |
| --- | --- | --- |
| `exptrack --version` | Print the installed version | Done |
| `exptrack --db PATH ...` | Use `PATH` as the database, overriding `EXPTRACK_DB_PATH` | Done |
| `exptrack runs ls [--experiment NAME] [--limit N]` | List runs newest first (default 20) as a table: id, experiment, name, status, start time, duration | Done |
| `exptrack runs show ID` | Run metadata, params, tags and the latest value of every metric; unknown id exits 1 | Done |
| `exptrack runs compare ID ID [ID...]` | One column per run, one row per param and latest metric; missing values shown as `-`, differing rows marked `*` | Done |
| `exptrack runs delete ID [ID...] [--yes]` | Delete runs with their params, metrics and tags after a `[y/N]` prompt (`--yes` skips it); unknown ids are reported, the rest still deleted, and the command exits 1 | Done |
| `exptrack export [--format csv\|json] [--experiment NAME] [-o FILE]` | Export runs, one row each with params and latest metrics (same columns as `/api/runs/export`), to stdout or `FILE`; default format `csv`; unknown experiment exits 1 | Done |
| `exptrack serve [--host HOST] [--port PORT]` | Start the API and dashboard server with uvicorn (default `127.0.0.1:8000`, or `UVICORN_HOST` / `UVICORN_PORT`); `--db` is passed through to the app | Done |

## Development

```bash
uv sync                    # install dependencies
uv run pytest              # run tests
uv run ruff check .        # lint
uv run ruff format .       # format
uv run ruff format --check .
```

CI runs lint, format check and tests on Python 3.11, 3.12 and 3.13 for every push and pull request.
Tests run with coverage; CI prints a per-file report and fails below 85% line coverage:

```bash
uv run pytest --cov=exptrack --cov-report=term-missing --cov-fail-under=85
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the issue and pull request workflow.

Releases are published to PyPI by the Release workflow when a `v*` tag matching the
`pyproject.toml` version is pushed; see [Releasing](CONTRIBUTING.md#releasing).

## Roadmap

- **v0.1 Core tracking**: SQLite schema, storage layer, Python logging API, config.
- **v0.2 CLI and REST API**: `exptrack` command, JSON endpoints for experiments, runs and metrics.
- **v0.3 Dashboard**: run list, run detail, comparison view, Plotly metric curves.
- **v0.4 Ship-ready**: packaging, export, docs, examples, release workflow.

See [milestones](https://github.com/Junaidjameel773/exptrack/milestones) for the detailed issue breakdown.

## License

[MIT](LICENSE) (c) 2026 Junaid Jameel
