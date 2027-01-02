"""\
`snomedctl`: list, download and delete the SNOMED CT releases that Bouzyges
keeps. It needs no graphical interface.

stdout gets one JSON document and nothing else, for programs to read. Progress,
logs and errors go to stderr.
"""

import argparse
import asyncio
import json
import logging
import sys
import traceback

from bouzyges import snomedctl
from bouzyges.snomedctl import ReleaseError, format_size, iso_date
from bouzyges.snomedctl.providers import (
    PROVIDERS,
    download,
    provider_for,
    redact,
)
from bouzyges.utils import env
from bouzyges.utils.logger import LOGGER, configure_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="snomedctl",
        description=(
            "Manage the SNOMED CT International Edition releases that "
            "Bouzyges downloads."
        ),
        epilog=(
            "The result is printed as JSON. Downloading needs MLDS_USERNAME and MLDS_PASSWORD, or "
            "UMLS_API_KEY, from the environment or --env files."
        ),
    )
    parser.add_argument(
        "--env",
        metavar="PATH",
        help="file with secrets, as for bouzyges; may be repeated",
        action="append",
        default=[],
    )
    source = argparse.ArgumentParser(add_help=False)
    source.add_argument(
        "--source",
        choices=list(PROVIDERS),
        help="where to ask, by default the one whose credentials are set, "
        "MLDS first",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "list", parents=[source], help="downloaded and available releases"
    )
    get = commands.add_parser(
        "download", parents=[source], help="download a release"
    )
    get.add_argument(
        "release",
        nargs="?",
        metavar="YYYYMMDD",
        help="date of the release, by default the latest",
    )
    remove = commands.add_parser("delete", help="delete a downloaded release")
    remove.add_argument("release", metavar="YYYYMMDD")
    return parser


class Report:
    """Progress on stderr: one line that moves, or a line every ten percent."""

    def __init__(self, stream=None) -> None:
        self.stream = stream or sys.stderr
        self.moving = self.stream.isatty()
        self.last: tuple[str, int] | None = None

    def __call__(self, stage: str, done: int, total: int) -> None:
        if total:
            step = 1 if self.moving else 10
            at = min(done * 100 // total, 100) // step * step
            text = f"{stage}: {at}% of {format_size(total)}"
        else:
            at = done // (50 * 1024**2)
            text = f"{stage}: {format_size(done)}"
        if self.last == (stage, at):
            return
        if self.moving:
            if self.last and self.last[0] != stage:
                self.stream.write("\n")
            self.stream.write(f"\r{text}\033[K")
        else:
            self.stream.write(f"{text}\n")
        self.stream.flush()
        self.last = (stage, at)

    def finish(self) -> None:
        if self.moving and self.last:
            self.stream.write("\n")


class Failed(Exception):
    """A command that did not do all it was to do."""

    def __init__(self, message: str, status: int = 1, **result):
        super().__init__(message)
        self.status = status
        self.result = result
        """What there is to report all the same"""


def describe(release: str) -> dict:
    """A release as it is reported, whether downloaded or not."""
    entry = next((r for r in snomedctl.cached() if r.release == release), None)
    return {
        "release": release,
        "date": iso_date(release),
        "downloaded": entry is not None,
        "path": str(entry.path) if entry else None,
        "size": entry.size if entry else None,
    }


async def list_releases(args: argparse.Namespace) -> dict:
    provider = provider_for(args.source)
    available, problem = None, None
    try:
        available = {a.release for a in await provider.list_releases()}
    except ReleaseError as e:
        problem = str(e)
    known = {r.release for r in snomedctl.cached()} | (available or set())
    result = {
        "source": provider.name,
        "directory": str(snomedctl.releases_dir()),
        "releases": [
            describe(release)
            # None if the provider could not be asked
            | {"available": None if available is None else release in available}
            for release in sorted(known, reverse=True)
        ],
    }
    if problem:
        raise Failed(problem, **result)
    return result


async def download_release(args: argparse.Namespace) -> dict:
    before = {r.release for r in snomedctl.cached()}
    provider = provider_for(args.source)
    report = Report()
    try:
        entry = await download(provider, args.release, report)
    finally:
        report.finish()
    already = entry.release in before
    return describe(entry.release) | {
        # None if nobody had to be asked
        "source": None if already and args.release else provider.name,
        "already_downloaded": already,
    }


async def delete_release(args: argparse.Namespace) -> dict:
    snomedctl.delete(args.release)
    return describe(args.release)


COMMANDS = {
    "list": list_releases,
    "download": download_release,
    "delete": delete_release,
}


def emit(command: str, result: dict, error: str | None = None) -> None:
    document = {"command": command} | result | {"error": error}
    print(json.dumps(document, indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    # stdout is for the result, and what libraries log of requests is noise
    configure_logging(sys.stderr, libraries=False)
    LOGGER.setLevel(logging.INFO)
    env.set_overrides(args.env)
    try:
        _, problems = env.apply_files([])
        if problems:
            raise Failed(" ".join(problems), status=2)
        result = asyncio.run(COMMANDS[args.command](args))
    except Failed as e:
        status, message, result = e.status, str(e), e.result
    except ReleaseError as e:
        status, message, result = 1, str(e), {}
    except KeyboardInterrupt:
        status, message, result = 130, "interrupted, nothing was kept", {}
    except Exception as e:
        status, result = 1, {}
        message = f"{type(e).__name__}: {e}"
        LOGGER.error(redact(traceback.format_exc()))
    else:
        emit(args.command, result)
        return 0
    message = redact(message)
    print(f"snomedctl: {message}", file=sys.stderr)
    emit(args.command, result, message)
    return status


if __name__ == "__main__":
    sys.exit(main())
