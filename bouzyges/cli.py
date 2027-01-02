"""\
Command line entry point.

Qt is imported only for the graphical interface.
"""

import argparse
import sys

import yaml

from bouzyges.parameters import PARAMS, read_config
from bouzyges.parameters.template import config_template
from bouzyges.snomedctl import ReleaseError
from bouzyges.utils import env
from bouzyges.utils.logger import LOGGER, configure_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bouzyges",
        description="LLM-assisted post-coordination of medical concepts.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="run the job of --config or --resume without a window, and exit",
    )
    settings = parser.add_mutually_exclusive_group()
    settings.add_argument(
        "--config",
        metavar="PATH",
        help="YAML config file; without --headless it fills in the window",
    )
    settings.add_argument(
        "--resume",
        metavar="DIR",
        help="continue the run in a run directory, with the settings it had",
    )
    parser.add_argument(
        "--env",
        metavar="PATH",
        help="file with secrets, wins over env_files; may be repeated",
        action="append",
        default=[],
    )
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="print a config file with every setting at its default, and exit",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    # For the window and headless runs alike
    configure_logging()
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.print_config:
        print(config_template(), end="")
        return

    if args.headless and args.config is None and args.resume is None:
        parser.error("--headless requires --config or --resume")

    env.set_overrides(args.env)
    if missing := env.missing_files([]):
        parser.error(" ".join(missing))

    if args.config is not None:
        try:
            PARAMS.update(read_config(args.config))
        except (OSError, ValueError, yaml.YAMLError) as e:
            LOGGER.error(f"Invalid configuration {args.config}: {e}")
            sys.exit(2)

    resume = None
    if args.resume is not None:
        from bouzyges.resume import ResumeError, load_resume

        try:
            resume = load_resume(args.resume, allow_finished=True)
        except ResumeError as e:
            LOGGER.error(f"Can not resume: {e}")
            sys.exit(2)

    # Nothing to run, but the output file is asked for all the same
    if resume and not resume.remaining:
        try:
            resume.write_output()
        except Exception:
            LOGGER.exception("Could not write the output file")
            if args.headless:
                sys.exit(1)
        if args.headless:
            return

    if args.headless:
        from bouzyges.headless import run_headless

        if resume:
            resume.apply()
        if problems := PARAMS.load_environment():
            LOGGER.error(" ".join(problems))
            sys.exit(2)
        # Before a run directory is made: a run does not download
        if PARAMS.snomed.api_schema == "rf2":
            try:
                PARAMS.snomed.rf2.snapshot()
            except ReleaseError as e:
                LOGGER.error(str(e))
                sys.exit(2)
        sys.exit(run_headless(resume))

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

    run_gui(welcome=args.config is None, resume=resume, config=args.config)
