"""Command-line entry point for Talent Market Scout."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from scout.analysis_cli import register_analysis_commands, run_analysis_command
from scout.runner import register_commands, run_command
from scout.settings import Settings, SettingsError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scout",
        description="Talent Market Scout hiring intake and provider feasibility probes.",
    )
    subparsers = parser.add_subparsers(dest="command")
    register_commands(subparsers)
    register_analysis_commands(subparsers)
    subparsers.add_parser("config-check", help="validate locally configured provider credentials")
    probe = subparsers.add_parser("probe", help="check Gemini and Adzuna feasibility")
    probe.add_argument("--live", action="store_true", required=True)
    probe.add_argument(
        "--market", choices=("bangalore", "austin", "bengaluru"), default="bangalore"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command in {"start", "run", "inspect", "resume", "plan", "search", "summary"}:
        return run_command(args)
    if args.command in {"analyse", "analysis-summary", "evidence", "metrics", "brief"}:
        return run_analysis_command(args)
    if args.command == "probe":
        from scout.adzuna import ProbeError
        from scout.probe import RequestBudget, run_probe

        budget = RequestBudget(Path("runs/p1-adzuna-budget"))
        previous = logging.root.manager.disable
        logging.disable(sys.maxsize)
        try:
            run_probe(Settings.from_env(), args.market, budget)
        except (ProbeError, SettingsError) as error:
            print(error, file=sys.stderr)
            return 2
        finally:
            logging.disable(previous)
            print(f"Adzuna request slots consumed by this probe: {budget.consumed}")
        return 0
    if args.command == "config-check":
        try:
            settings = Settings.from_env()
        except SettingsError as error:
            print(error, file=sys.stderr)
            return 2
        print(f"Configuration is valid for model {settings.scout_model}.")
        return 0
    print("Talent Market Scout is ready. Use --help to see available commands.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
