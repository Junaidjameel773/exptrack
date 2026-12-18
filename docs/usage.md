# Usage guide

exptrack records runs from a training script into a single SQLite file, then lets you
inspect them from the command line, a REST API or a web dashboard.

- [Install](#install)
- [Configuration](#configuration)
- [Python API](#python-api)
- [CLI](#cli)
- [Dashboard](#dashboard)
- [REST API](#rest-api)

## Install

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Junaidjameel773/exptrack.git
cd exptrack
uv sync
```

## Configuration

exptrack reads three environment variables. Copy `.env.example` to `.env` and pass it with
`uv run --env-file .env ...`, or export them in your shell.

| Variable | Default | Used by |
| --- | --- | --- |
| `EXPTRACK_DB_PATH` | `data/exptrack.db` | Python API, CLI and server: the SQLite file (its parent directory is created if missing) |
| `UVICORN_HOST` | `127.0.0.1` | `exptrack serve`: bind host |
| `UVICORN_PORT` | `8000` | `exptrack serve`: bind port |

```bash
export EXPTRACK_DB_PATH=~/experiments/exptrack.db
uv run python train.py          # logs to ~/experiments/exptrack.db
uv run exptrack runs ls         # reads the same file
```

The CLI flag `--db PATH` overrides `EXPTRACK_DB_PATH` for one command.

## Python API

Everything is importable from the `exptrack` package.

### `exptrack.start_run(experiment="default", name=None)`

Starts a run in `experiment` (created if missing) and returns a `Run`. Use it as a context
manager: the run is marked `FINISHED` when the block exits, or `FAILED` if an exception
escapes (the exception is re-raised). Without a `name` the run is called `run-<id>`.

```python
import exptrack

with exptrack.start_run(experiment="mnist", name="baseline") as run:
    print(run.id, run.experiment)  # 1 mnist
    ...
```

Always use the `with` block. A run started without one is never finished: it stays
`RUNNING` in the dashboard and CLI, and it is not the active run, so the module-level
`exptrack.log_*` helpers below raise `RuntimeError`. Blocks can be nested (for example
one run per fold inside a sweep); the helpers write to the innermost one.

### `Run.log_param(key, value)` and `Run.log_params(dict)`

Params are stored as text. Logging the same value again is a no-op; logging a different
value for a key raises `ValueError` (and `log_params` writes nothing from that call).

```python
run.log_param("optimizer", "adam")
run.log_params({"lr": 1e-3, "batch_size": 64})
run.log_param("lr", 0.01)  # ValueError: param 'lr' already logged as '0.001', ...
```

### `Run.log_metric(key, value, step=None)`

Logs one point of a metric. Without `step`, the point gets the next step for that key
(0 for the first). Values must be numbers; `NaN` raises `ValueError`. Keys may contain
`/` to group them, for example `train/loss` and `val/loss`.

```python
for epoch in range(10):
    run.log_metric("train/loss", train_one_epoch(), step=epoch)
    run.log_metric("val/acc", evaluate())  # steps 0, 1, 2, ...
```

### `Run.set_tag(key, value)`

Tags are free-form labels stored as text. Unlike params, setting a tag again overwrites it.

```python
run.set_tag("gpu", "a100")
run.set_tag("note", "promising")  # a later set_tag("note", ...) replaces it
```

### `exptrack.log_param()`, `exptrack.log_metric()`, `exptrack.set_tag()`

Module-level versions of the `Run` methods. They write to the innermost active
`start_run` block, so helper functions can log without being passed the run. Outside a
block they raise `RuntimeError`.

```python
def evaluate(model):
    acc = ...
    exptrack.log_metric("val/acc", acc)
    return acc


with exptrack.start_run(experiment="mnist"):
    exptrack.log_param("lr", 1e-3)
    exptrack.set_tag("gpu", "a100")
    evaluate(model)
```

### `exptrack.active_run()`

Returns the innermost active `Run`, or raises `RuntimeError` if there is none.

```python
with exptrack.start_run(experiment="mnist") as run:
    assert exptrack.active_run() is run
```

### `exptrack.Run`

The class returned by `start_run`, with the attributes `id` (run id in the database) and
`experiment` (experiment name). Create runs with `start_run` rather than `Run(...)`.

### `exptrack.__version__`

The installed version string.

## CLI

All commands accept `--db PATH` before the subcommand to use another database file.
Timestamps are shown in UTC.

### `exptrack --version`

```bash
$ exptrack --version
exptrack 0.0.1
```

### `exptrack runs ls [--experiment NAME] [--limit N]`

Lists runs newest first (20 by default). An unknown experiment exits with status 1.

```bash
$ exptrack runs ls --experiment mnist
ID  EXPERIMENT  NAME      STATUS    STARTED (UTC)        DURATION
2   mnist       tuned-lr  FINISHED  2026-12-11 09:30:12  0:20:51
1   mnist       baseline  FINISHED  2026-12-11 09:01:40  0:21:07
```

### `exptrack runs show ID`

Run metadata, params, tags and the latest value of every metric. An unknown id exits 1.

```bash
$ exptrack runs show 1
Run 1: baseline
  experiment  mnist
  status      FINISHED
  started     2026-12-11 09:01:40 UTC
  ended       2026-12-11 09:22:47 UTC
  duration    0:21:07

Params
  batch_size  64
  lr          0.001

Tags
  gpu  a100

Metrics (latest)
  acc   0.97
  loss  0.3
```

### `exptrack runs compare ID ID [ID...]`

One column per run and one row per param and latest metric. Missing values show as `-`
and rows whose values differ are marked `*`.

```bash
$ exptrack runs compare 1 2
   KEY                1      2
   params.batch_size  64     64
*  params.lr          0.001  0.003
*  metrics.acc        0.97   0.98
*  metrics.loss       0.3    0.24
```

### `exptrack runs delete ID [ID...] [--yes]`

Deletes runs with their params, metrics and tags after a `[y/N]` prompt; `--yes` (`-y`)
skips it. Unknown ids are reported and the rest are still deleted, but the command then
exits 1.

```bash
$ exptrack runs delete 3 4
Delete 2 run(s) (3, 4) and all their data? [y/N] y
Deleted 2 run(s): 3, 4
```

### `exptrack export [--format csv|json] [--experiment NAME] [-o FILE]`

Exports one row per run, newest first: `id`, `experiment`, `name`, `status`,
`start_time`, `end_time`, then a `params.<key>` column per param and a `metrics.<key>`
column with the latest value of each metric. A run without a value gets an empty CSV cell
or `null` in JSON; an infinite metric (a diverged loss) is written as `"Infinity"` in JSON,
which has no number for it. Output goes to stdout unless `-o FILE` is given. The default format is
`csv`; an unknown experiment exits 1.

```bash
$ exptrack export --experiment mnist
id,experiment,name,status,start_time,end_time,params.batch_size,params.lr,metrics.acc,metrics.loss
2,mnist,tuned-lr,FINISHED,2026-12-11T09:30:12.512Z,2026-12-11T09:51:03.774Z,64,0.003,0.98,0.24
1,mnist,baseline,FINISHED,2026-12-11T09:01:40.123Z,2026-12-11T09:22:47.456Z,64,0.001,0.97,0.3

$ exptrack export --format json -o runs.json
```

The file loads directly into pandas: `pd.read_csv("runs.csv")` or `pd.read_json("runs.json")`.

### `exptrack serve [--host HOST] [--port PORT]`

Starts the dashboard and REST API with uvicorn on `127.0.0.1:8000` by default (or
`UVICORN_HOST` / `UVICORN_PORT`). `--db` is passed through to the server.

```bash
$ exptrack --db ~/experiments/exptrack.db serve --port 8080
```

## Dashboard

Run `exptrack serve` and open http://127.0.0.1:8000/. Pages are rendered on the server;
charts use Plotly.js from a CDN, so the browser needs internet access to draw them.

| Page | What it shows |
| --- | --- |
| `/` | Every experiment with its run count. Works without JavaScript. |
| `/experiments/{name}` | The experiment's runs, newest first: status badge, duration, one column per param and latest metric. Click a header to sort; tick two or more runs and press **Compare selected**. |
| `/runs/{id}` | Run metadata, params and tags, and one step-vs-value chart per metric. While the run is `RUNNING` the charts refresh every 5 seconds without reloading the page, new metrics get a chart, and your zoom is kept; refreshing stops once the run is `FINISHED` or `FAILED`. |
| `/compare?ids=1,2,3` | A params table with differing rows highlighted, then one chart per metric with a line per run. |

The run page for one run of `examples/train_toy.py`:

![Run page with params and per-metric loss charts](images/run-page.png)

Comparing the four learning rates from the same script; the `lr` row differs, so it is highlighted:

![Compare page with params table and overlaid loss curves](images/compare.png)

Unknown experiments and runs show a "Not found" page; fewer than two or non-numeric ids on
`/compare` show a "Bad request" page.

A typical loop: start `exptrack serve` in one terminal, start training in another, open
the run page to watch the curves update live, then compare it with earlier runs from the
experiment page.

## REST API

The dashboard reads these JSON endpoints; you can use them from scripts too. Interactive
docs are served at `/docs`.

| Method | Path | Returns |
| --- | --- | --- |
| `GET` | `/health` | `{"status": "ok", "version": "..."}` |
| `GET` | `/api/experiments` | Experiments, oldest first, with `run_count` |
| `GET` | `/api/runs?experiment=&status=&limit=` | Runs newest first with params, tags and latest metrics |
| `GET` | `/api/runs/export?format=csv\|json&experiment=` | The `exptrack export` rows as a `runs.csv` / `runs.json` download |
| `GET` | `/api/runs/{id}` | One run, plus its sorted `metric_keys`; 404 if unknown |
| `GET` | `/api/runs/{id}/metrics/{key}` | `[{"step", "value", "timestamp"}, ...]` ordered by step; 404 if unknown |

```bash
curl -s "http://127.0.0.1:8000/api/runs?experiment=mnist&status=FINISHED&limit=5"
curl -s "http://127.0.0.1:8000/api/runs/1/metrics/train/loss"
curl -sOJ "http://127.0.0.1:8000/api/runs/export?format=csv"   # saves runs.csv
```
