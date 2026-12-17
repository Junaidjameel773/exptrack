"""Command-line interface: the ``exptrack`` command."""

import argparse
import os
import sys
from contextlib import closing
from pathlib import Path

from exptrack import __version__, export, store


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        # Otherwise argparse reports "invalid _positive_int value".
        raise argparse.ArgumentTypeError(f"invalid int value: {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def _print_table(headers: tuple[str, ...], rows: list[tuple[str, ...]]) -> None:
    widths = [max(map(len, column)) for column in zip(headers, *rows, strict=True)]
    for row in (headers, *rows):
        cells = (cell.ljust(width) for cell, width in zip(row, widths, strict=True))
        print("  ".join(cells).rstrip())


def _timestamp(text: str) -> str:
    return text[:19].replace("T", " ")


def _print_section(title: str, items: dict) -> None:
    print(f"\n{title}")
    width = max(map(len, items), default=0)
    for key, value in items.items():
        print(f"  {key.ljust(width)}  {value}")
    if not items:
        print("  (none)")


def runs_show(args: argparse.Namespace) -> int:
    with closing(store.connect()) as conn:
        run = store.get_run(conn, args.run_id)
        if run is None:
            print(f"error: no run with id {args.run_id}", file=sys.stderr)
            return 1
        names = {e["id"]: e["name"] for e in store.list_experiments(conn)}
        metrics = store.latest_metrics(conn, args.run_id)
    print(f"Run {run['id']}: {run['name']}")
    for key, value in [
        ("experiment", names[run["experiment_id"]]),
        ("status", run["status"]),
        ("started", _timestamp(run["start_time"]) + " UTC"),
        ("ended", _timestamp(run["end_time"]) + " UTC" if run["end_time"] else "-"),
        ("duration", str(store.duration(run))),
    ]:
        print(f"  {key.ljust(10)}  {value}")
    _print_section("Params", run["params"])
    _print_section("Tags", run["tags"])
    _print_section("Metrics (latest)", metrics)
    return 0


def runs_compare(args: argparse.Namespace) -> int:
    run_ids = [args.first, *args.rest]
    with closing(store.connect()) as conn:
        runs = [store.get_run(conn, run_id) for run_id in run_ids]
        missing = [str(run_id) for run_id, run in zip(run_ids, runs, strict=True) if run is None]
        if missing:
            print(f"error: no run with id {', '.join(missing)}", file=sys.stderr)
            return 1
        metrics = [store.latest_metrics(conn, run_id) for run_id in run_ids]
    rows = []
    for section, values in [("params", [run["params"] for run in runs]), ("metrics", metrics)]:
        for key in sorted(set().union(*values)):
            cells = [str(v[key]) if key in v else "-" for v in values]
            marker = "*" if len(set(cells)) > 1 else " "
            rows.append((marker, f"{section}.{key}", *cells))
    _print_table((" ", "KEY", *map(str, run_ids)), rows)
    return 0


def runs_delete(args: argparse.Namespace) -> int:
    run_ids = list(dict.fromkeys(args.run_ids))
    with closing(store.connect()) as conn:
        found = [run_id for run_id in run_ids if store.get_run(conn, run_id) is not None]
        missing = [str(run_id) for run_id in run_ids if run_id not in found]
        if missing:
            print(f"error: no run with id {', '.join(missing)}", file=sys.stderr)
        if not found:
            return 1
        ids = ", ".join(map(str, found))
        if not args.yes:
            try:
                answer = input(f"Delete {len(found)} run(s) ({ids}) and all their data? [y/N] ")
            except EOFError:  # stdin closed, e.g. piped from /dev/null
                answer = ""
            if answer.strip().lower() not in ("y", "yes"):
                print("Aborted.")
                return 1
        for run_id in found:
            store.delete_run(conn, run_id)
    print(f"Deleted {len(found)} run(s): {ids}")
    return 1 if missing else 0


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
            _timestamp(run["start_time"]),
            str(store.duration(run)),
        )
        for run in runs
    ]
    _print_table(("ID", "EXPERIMENT", "NAME", "STATUS", "STARTED (UTC)", "DURATION"), rows)
    return 0


def export_runs(args: argparse.Namespace) -> int:
    with closing(store.connect()) as conn:
        experiment_id = None
        if args.experiment:
            ids = {e["name"]: e["id"] for e in store.list_experiments(conn)}
            if args.experiment not in ids:
                print(f"error: no experiment named {args.experiment!r}", file=sys.stderr)
                return 1
            experiment_id = ids[args.experiment]
        text = export.dumps(export.export_rows(conn, experiment_id), args.format)
    if args.output:
        try:
            # newline="": keep the CSV "\r\n" line endings as written by the csv module.
            Path(args.output).write_text(text, encoding="utf-8", newline="")
        except OSError as exc:
            print(f"error: cannot write {args.output}: {exc.strerror}", file=sys.stderr)
            return 1
    else:
        sys.stdout.write(text)
    return 0


def serve(args: argparse.Namespace) -> int:
    import uvicorn

    from exptrack.app import app

    # --db already reached the app through EXPTRACK_DB_PATH, set in main().
    uvicorn.run(app, host=args.host, port=args.port)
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

    show = runs_commands.add_parser("show", help="show params, tags and latest metrics of a run")
    show.add_argument("run_id", metavar="ID", type=int, help="run id")
    show.set_defaults(func=runs_show)

    compare = runs_commands.add_parser(
        "compare", help="compare params and latest metrics of two or more runs"
    )
    compare.add_argument("first", metavar="ID", type=int, help="run id")
    compare.add_argument("rest", metavar="ID", type=int, nargs="+", help="more run ids")
    compare.set_defaults(func=runs_compare)

    delete = runs_commands.add_parser("delete", help="delete runs with their params and metrics")
    delete.add_argument("run_ids", metavar="ID", type=int, nargs="+", help="run ids")
    delete.add_argument("-y", "--yes", action="store_true", help="do not ask for confirmation")
    delete.set_defaults(func=runs_delete)

    exporter = commands.add_parser(
        "export", help="export runs with params and latest metrics as CSV or JSON"
    )
    exporter.add_argument(
        "--format", choices=export.FORMATS, default="csv", help="output format (default csv)"
    )
    exporter.add_argument("--experiment", metavar="NAME", help="only runs in this experiment")
    exporter.add_argument("-o", "--output", metavar="FILE", help="write to FILE, not stdout")
    exporter.set_defaults(func=export_runs)

    server = commands.add_parser("serve", help="start the API and dashboard server")
    server.add_argument(
        "--host",
        default=os.environ.get("UVICORN_HOST", "127.0.0.1"),
        help="bind host (default %(default)s, or UVICORN_HOST)",
    )
    server.add_argument(
        "--port",
        type=int,
        default=os.environ.get("UVICORN_PORT", 8000),
        help="bind port (default %(default)s, or UVICORN_PORT)",
    )
    server.set_defaults(func=serve)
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
