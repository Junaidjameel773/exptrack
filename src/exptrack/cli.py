"""Command-line interface: the ``exptrack`` command."""

import argparse
import os

from exptrack import __version__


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
    runs.add_subparsers(dest="runs_command", metavar="RUNS_COMMAND")
    runs.set_defaults(func=lambda args: runs.print_help())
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
