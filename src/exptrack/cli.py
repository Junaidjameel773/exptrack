"""Command-line interface: the ``exptrack`` command."""

import argparse
import os
import sys
from contextlib import closing
from datetime import UTC, datetime, timedelta

from exptrack import __version__, store


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def _print_table(headers: tuple[str, ...], rows: list[tuple[str, ...]]) -> None:
    widths = [max(map(len, column)) for column in zip(headers, *rows, strict=True)]
    for row in (headers, *rows):
        cells = (cell.ljust(width) for cell, width in zip(row, widths, strict=True))
        print("  ".join(cells).rstrip())


def _duration(run: dict) -> str:
    """Elapsed time as H:MM:SS, up to now for a run that is still RUNNING."""
    start = datetime.fromisoformat(run["start_time"])
    end = datetime.fromisoformat(run["end_time"]) if run["end_time"] else datetime.now(UTC)
    return str(timedelta(seconds=max(0, int((end - start).total_seconds()))))


def runs_ls(args: argparse.Namespace) -> int:
    with closing(store.connect()) as conn:
        names = {e["id"]: e["name"] for e in store.list_experiments(conn)}
        experiment_id = None
        if args.experiment:
            experiment_id = next((i for i, n in names.items() if n == args.experiment), None)
            if experiment_id is None:
                print(f"error: no experiment named {args.experiment!r}", file=sys.stderr)
                return 1
        runs = store.list_runs(conn, experiment_id)[: args.limit]
    if not runs:
        print("No runs yet. Log one with exptrack.start_run() in a training script.")
        return 0
    rows = [
        (
            str(run["id"]),
            names[run["experiment_id"]],
            run["name"],
            run["status"],
            run["start_time"][:19].replace("T", " "),
            _duration(run),
        )
        for run in runs
    ]
    _print_table(("ID", "EXPERIMENT", "NAME", "STATUS", "STARTED (UTC)", "DURATION"), rows)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="exptrack", description="Lightweight ML experiment tracker."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--db", metavar="PATH", help="SQLite database file (overrides EXPTRACK_DB_PATH)"
    )
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")

    runs = commands.add_parser("runs", help="list, show, compare and delete runs")
    runs.set_defaults(func=lambda args: runs.print_help())
    runs_commands = runs.add_subparsers(dest="runs_command", metavar="RUNS_COMMAND")

    ls = runs_commands.add_parser("ls", help="list runs, newest first")
    ls.add_argument("--experiment", metavar="NAME", help="only runs in this experiment")
    ls.add_argument(
        "--limit", metavar="N", type=_positive_int, default=20, help="max rows (default 20)"
    )
    ls.set_defaults(func=runs_ls)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.db:
        # Set the env var so every store.connect() in this process uses it.
        os.environ["EXPTRACK_DB_PATH"] = args.db
    if not hasattr(args, "func"):
        parser.print_help()
        return 0
    return args.func(args) or 0
