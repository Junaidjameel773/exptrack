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

## Releasing

Pushing a `v*` tag runs `.github/workflows/release.yml`: it checks that the tag matches
the version in `pyproject.toml`, runs the tests, builds with `uv build` and publishes to
PyPI with `uv publish` using
[trusted publishing](https://docs.pypi.org/trusted-publishers/), so no API token is stored
in the repository.

One-time setup (maintainers):

1. On PyPI, add a trusted publisher for the `exptrack` project: owner `Junaidjameel773`,
   repository `exptrack`, workflow `release.yml`, environment `pypi`.
2. In the GitHub repository settings, create an environment named `pypi` (optionally with
   required reviewers to approve each publish).

Each release:

1. Bump the version in a pull request: `uv version 0.4.0` (updates `pyproject.toml` and
   `uv.lock`), merge it.
2. Tag the merge commit on `main` and push the tag, or create a GitHub release, which
   creates the tag:

   ```bash
   git checkout main && git pull
   gh release create v0.4.0 --generate-notes
   ```

3. Watch the Release workflow in the Actions tab. If the tag and version do not match it
   fails before building; delete the tag, fix the version and tag again.
