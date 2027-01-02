"""\
`snomedctl`: list, download and delete the SNOMED CT releases that Bouzyges
keeps. It needs no graphical interface.
"""

import argparse
import logging
import sys

from bouzyges import releases
from bouzyges.releases import ReleaseError, format_size, iso_date
from bouzyges.releases.providers import PROVIDERS, download, provider_for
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
            "Downloading needs MLDS_USERNAME and MLDS_PASSWORD, or "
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


def list_releases(source: str | None) -> int:
    downloaded = {r.release: r for r in releases.cached()}
    provider = provider_for(source)
    status = 0
    try:
        available = {a.release for a in provider.list_releases()}
    except ReleaseError as e:
        print(f"snomedctl: {e}", file=sys.stderr)
        available, status = set(), 1

    print(f"{'RELEASE':<10}  {'DOWNLOADED':<10}  {provider.title}")
    for release in sorted(downloaded.keys() | available, reverse=True):
        entry = downloaded.get(release)
        size = format_size(entry.size) if entry else "-"
        listed = "available" if release in available else "-"
        print(f"{release:<10}  {size:<10}  {listed}")
    print(f"Downloaded releases are in {releases.releases_dir()}")
    return status


def run(args: argparse.Namespace) -> int:
    if args.command == "list":
        return list_releases(args.source)
    if args.command == "delete":
        releases.delete(args.release)
        print(f"Deleted release {args.release}")
        return 0

    before = {r.release for r in releases.cached()}
    report = Report()
    try:
        entry = download(provider_for(args.source), args.release, report)
    finally:
        report.finish()
    done = "was downloaded already" if entry.release in before else "downloaded"
    print(
        f"Release {entry.release} ({iso_date(entry.release)}) {done}: "
        f"{entry.path}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    # stdout is for the result, and what libraries log of requests is noise
    configure_logging(sys.stderr, libraries=False)
    LOGGER.setLevel(logging.INFO)
    env.set_overrides(args.env)
    _, problems = env.apply_files([])
    if problems:
        parser.error(" ".join(problems))
    try:
        return run(args)
    except ReleaseError as e:
        print(f"snomedctl: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("snomedctl: interrupted, nothing was kept", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
