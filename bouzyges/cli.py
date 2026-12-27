"""\
Command line entry point.
"""

import argparse

from bouzyges.parameters.template import config_template
from bouzyges.utils.env import load_dotenv


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="bouzyges",
        description="LLM-assisted post-coordination of medical concepts.",
    )
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="print a config file with every setting at its default, and exit",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    if parse_args(argv).print_config:
        print(config_template(), end="")
        return

    load_dotenv()
    from bouzyges.gui.app import run_gui

    run_gui()
