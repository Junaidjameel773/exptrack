# CLAUDE.md

Guidance for AI coding assistants working in this repository.

## Project

exptrack: lightweight ML experiment tracker. Python 3.11+, FastAPI, SQLite, Plotly. Managed with uv, `src/` layout, code in `src/exptrack/`, tests in `tests/`.

## Rules

- Only work on public repositories owned by `Junaidjameel773`. Never read, modify or push to any private repository.
- One issue per PR. The PR description must include `Closes #N` for that issue.
- Tests and lint must pass before opening a PR: `uv run ruff check .`, `uv run ruff format --check .`, `uv run pytest`.
- When a feature ships, update the README Features table (status column) and the API tables.
- No AI attribution anywhere: no `Co-Authored-By` trailers, no "generated with" lines, in commits, PRs, issues or code.
- Keep code simple: stdlib first, no new dependency for what a few lines can do, no speculative abstractions.

## Commands

```bash
uv sync
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run uvicorn exptrack.app:app --reload
```
