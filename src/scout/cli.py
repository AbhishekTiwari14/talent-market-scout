"""Command-line entry point for Talent Market Scout."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from scout.settings import Settings, SettingsError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scout",
        description="Talent Market Scout foundation. No provider calls are made by this command.",
    )
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("config-check", help="validate locally configured provider credentials")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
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
