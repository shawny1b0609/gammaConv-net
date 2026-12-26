"""Run a daily or hourly GammaConv-Net experiment."""

import argparse
import sys


def main():
    parser = argparse.ArgumentParser(
        prog="python -m gammaconv",
        description=__doc__,
        epilog="Use python -m gammaconv COMMAND --help for experiment options.",
    )
    commands = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)
    commands.add_parser("daily", help="Compare daily models and training fractions.")
    commands.add_parser(
        "hourly", help="Replay 1 h and 3 h forecasts with archived rain."
    )

    # Parse only the command. Each experiment owns its options and help text.
    command = parser.parse_args(sys.argv[1:2] or ["--help"]).command
    if command == "daily":
        from .experiment import main as run
    else:
        from .hourly.experiment import main as run

    original = sys.argv
    try:
        sys.argv = [f"{parser.prog} {command}", *original[2:]]
        return run()
    finally:
        sys.argv = original


if __name__ == "__main__":
    main()
