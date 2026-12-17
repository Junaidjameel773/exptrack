# Contributing

Thanks for helping out. exptrack is small on purpose: standard library first, no new
dependency for something a few lines can do.

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Junaidjameel773/exptrack.git
cd exptrack
uv sync
uv run uvicorn exptrack.app:app --reload   # dashboard and API with auto-reload
uv run python examples/train_toy.py        # some runs to look at
```

## Checks

CI runs these on Python 3.11, 3.12 and 3.13. Run them before opening a pull request:

```bash
uv run ruff check .
uv run ruff format --check .   # `uv run ruff format .` fixes it
uv run pytest
```

Tests use a temporary database (see `tests/conftest.py`), so they never touch `data/`.

## Issues and pull requests

- Open an issue first, using the bug or feature template, with clear acceptance criteria.
- One issue per pull request. Put `Closes #N` in the description so the issue closes on merge.
- Add or update tests for the behaviour you change.
- If the change is user-visible, update the README: the Features table (status column) and
  the REST API, dashboard, Python API or CLI table it touches. Bigger changes may also need
  [docs/usage.md](docs/usage.md).
- Pull requests are squash-merged once CI is green.
