"""\
Command line entry point.

Qt is imported only for the graphical interface.
"""

import argparse
import sys

import yaml

from bouzyges.parameters import PARAMS, read_config
from bouzyges.parameters.template import config_template
from bouzyges.utils.env import load_dotenv
from bouzyges.utils.logger import LOGGER


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bouzyges",
        description="LLM-assisted post-coordination of medical concepts.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="run the job described by --config without a window, and exit",
    )
    parser.add_argument(
        "--config",
        metavar="PATH",
        help="YAML config file; without --headless it fills in the window",
    )
    parser.add_argument(
        "--env",
        metavar="PATH",
        help="file with secrets to load instead of ./.env",
    )
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="print a config file with every setting at its default, and exit",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.print_config:
        print(config_template(), end="")
        return

    if args.headless and args.config is None:
        parser.error("--headless requires --config")

    try:
        load_dotenv(args.env)
    except FileNotFoundError as e:
        parser.error(str(e))

    if args.config is not None:
        try:
            PARAMS.update(read_config(args.config))
        except (OSError, ValueError, yaml.YAMLError) as e:
            LOGGER.error(f"Invalid configuration {args.config}: {e}")
            sys.exit(2)

    if args.headless:
        from bouzyges.headless import run_headless

        sys.exit(run_headless())

    try:
        from bouzyges.gui.app import run_gui
    except ImportError as e:
        if (e.name or "").split(".")[0] not in ("PyQt6", "qasync"):
            raise
        parser.exit(
            1,
            f"Cannot start the graphical interface: {e}\n"
            'Install the "gui" dependency group (`uv sync` installs it by '
            'default) or the "gui" extra (`pip install ".[gui]"`), or run with '
            "--headless.\n",
        )

    run_gui()
