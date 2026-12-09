"""Python logging API: ``start_run``, the ``Run`` it returns and helpers for the active run."""

from exptrack import store

# ponytail: one process-wide stack, not thread-local; use a ContextVar if runs ever span threads.
_active_runs: list["Run"] = []


class Run:
    """A tracked run. Use as a context manager to finish it as FINISHED, or FAILED on error.

    Attributes:
        id: the run id in the database.
        experiment: the name of the experiment the run belongs to.
    """

    def __init__(self, experiment: str = "default", name: str | None = None):
        self._conn = store.connect()
        self.experiment = experiment
        self.id = store.create_run(
            self._conn, store.get_or_create_experiment(self._conn, experiment), name
        )

    def log_param(self, key: str, value) -> None:
        """Log one param; see ``store.log_params`` for the re-logging rules."""
        store.log_param(self._conn, self.id, key, value)

    def log_params(self, params: dict) -> None:
        """Log several params in one transaction."""
        store.log_params(self._conn, self.id, params)

    def log_metric(self, key: str, value: float, step: int | None = None) -> None:
        """Log one metric point; without ``step`` it gets the next step for ``key``."""
        store.log_metric(self._conn, self.id, key, value, step)

    def set_tag(self, key: str, value) -> None:
        """Set a tag, overwriting any previous value for ``key``."""
        store.set_tag(self._conn, self.id, key, value)

    def __enter__(self) -> "Run":
        _active_runs.append(self)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        _active_runs.remove(self)
        store.finish_run(self._conn, self.id, "FAILED" if exc_type else "FINISHED")
        self._conn.close()


def start_run(experiment: str = "default", name: str | None = None) -> Run:
    """Start a run in ``experiment`` (created if missing) and return it.

    The database is ``EXPTRACK_DB_PATH`` (default ``data/exptrack.db``). Use the result
    in a ``with`` block so the run is marked FINISHED, or FAILED if an exception escapes.
    """
    return Run(experiment, name)


def active_run() -> Run:
    """Return the innermost run opened with ``with start_run()``; raise if there is none."""
    if not _active_runs:
        raise RuntimeError("no active run: call this inside a `with exptrack.start_run():` block")
    return _active_runs[-1]


def log_param(key: str, value) -> None:
    """Log one param to the active run."""
    active_run().log_param(key, value)


def log_metric(key: str, value: float, step: int | None = None) -> None:
    """Log one metric point to the active run."""
    active_run().log_metric(key, value, step)


def set_tag(key: str, value) -> None:
    """Set a tag on the active run."""
    active_run().set_tag(key, value)
