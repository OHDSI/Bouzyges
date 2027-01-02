"""\
The International Edition releases that Bouzyges downloads and keeps: one
Snapshot directory per release, named by its version date, in the cache
directory of the user. It holds only the files that the RF2 loader reads.

This package does all the work on releases, for the `snomedctl` command
(`cli`) and for the window alike. Where releases come from is in `providers`,
and which one OHDSI Athena has in `athena`. Nothing here downloads on its own:
only the command and the release window do.
"""

import asyncio
import contextlib
import dataclasses
import datetime
import fnmatch
import hashlib
import os
import re
import shutil
import tempfile
import threading
import zipfile
from collections.abc import Awaitable, Callable
from pathlib import Path, PurePosixPath

import psutil

from bouzyges.utils import paths
from bouzyges.utils.constants import rf2_files
from bouzyges.utils.exceptions import BouzygesError

# A zip member name we are willing to make a file of
_SAFE_NAME = re.compile(r"[A-Za-z0-9._-]+")
# Far above what the files of a release take, to stop a decompression bomb
MAX_EXTRACTED_BYTES = 8 * 1024**3
CHUNK = 1024 * 1024

# Called on the event loop with the stage, the bytes done and the bytes expected
# (0 if unknown). To abandon a download, cancel its task
Progress = Callable[[str, int, int], None]


class ReleaseError(BouzygesError):
    """A release can not be downloaded, read or deleted."""


class ReleaseNotAvailable(ReleaseError):
    """The release that is needed has not been downloaded."""

    def __init__(self, release: str | None = None):
        self.release = release
        if release:
            message = (
                f"SNOMED CT release {iso_date(release)} is not downloaded. "
                "Download it "
                f"with `snomedctl download {release}`"
            )
        else:
            message = (
                "No SNOMED CT release is downloaded. Download one with "
                "`snomedctl download`"
            )
        super().__init__(
            f"{message}, or set `snomed.rf2.filepath` to a Snapshot directory "
            "of your own."
        )


def parse_release(text: str) -> str:
    """`text` if it is a date written as YYYYMMDD."""
    try:
        if not re.fullmatch(r"\d{8}", text):
            raise ValueError
        datetime.date.fromisoformat(text)
    except ValueError:
        raise ReleaseError(
            f"'{text}' is not a release: expected its date as YYYYMMDD"
        ) from None
    return text


def iso_date(release: str) -> str:
    return datetime.date.fromisoformat(release).isoformat()


def format_size(size: int) -> str:
    if size >= 1024**3:
        return f"{size / 1024**3:.1f} GB"
    return f"{size / 1024**2:.0f} MB"


def releases_dir() -> Path:
    return paths.cache_dir() / "rf2_releases"


@dataclasses.dataclass(frozen=True)
class CachedRelease:
    release: str
    """YYYYMMDD"""
    path: Path
    """The Snapshot directory"""

    @property
    def size(self) -> int:
        return sum(
            f.stat().st_size for f in self.path.rglob("*") if f.is_file()
        )


def cached() -> list[CachedRelease]:
    """The downloaded releases, newest first."""
    directory = releases_dir()
    if not directory.is_dir():
        return []
    found = []
    for path in directory.iterdir():
        try:
            parse_release(path.name)
        except ReleaseError:
            continue
        if path.is_dir():
            found.append(CachedRelease(path.name, path))
    return sorted(found, key=lambda r: r.release, reverse=True)


def release_of(path: str | Path) -> str | None:
    """The release whose Snapshot directory `path` is, if a downloaded one."""
    return next(
        (r.release for r in cached() if r.path == Path(path)),
        None,
    )


def find(release: str | None = None) -> CachedRelease:
    """The downloaded release of that date, or the newest one."""
    for entry in cached():
        if release is None or entry.release == release:
            return entry
    raise ReleaseNotAvailable(release)


def delete(release: str) -> None:
    parse_release(release)
    path = releases_dir() / release
    if not path.is_dir():
        raise ReleaseError(f"Release {iso_date(release)} is not downloaded")
    # Out of the way first, so that no half of a release is left under its name
    trash = Path(_temporary_directory())
    try:
        os.replace(path, trash / release)
    except OSError as e:
        raise ReleaseError(f"Could not delete {path}: {e}") from e
    finally:
        shutil.rmtree(trash, ignore_errors=True)


## Downloading
_PARTIAL = re.compile(r"\.partial-(\d+)-")


def _temporary_directory() -> str:
    """\
A hidden directory beside the releases, which never counts as one. Its name
says which process it belongs to.
"""
    releases_dir().mkdir(parents=True, exist_ok=True)
    return tempfile.mkdtemp(
        prefix=f".partial-{os.getpid()}-", dir=releases_dir()
    )


def _remove_abandoned() -> None:
    """Remove what downloads of processes that were killed have left."""
    for path in releases_dir().glob(".partial-*"):
        match = _PARTIAL.match(path.name)
        if match and not psutil.pid_exists(int(match[1])):
            shutil.rmtree(path, ignore_errors=True)


def _wanted(name: str) -> str | None:
    """The pattern of the file the loader reads that `name` is one of."""
    parts = PurePosixPath(name).parts
    if "Snapshot" not in parts:
        return None
    # What is below the last directory of that name
    below = parts[len(parts) - parts[::-1].index("Snapshot") :]
    for pattern in rf2_files.ALL:
        *folders, file = pattern.split("/")
        if list(below[:-1]) == folders and fnmatch.fnmatchcase(below[-1], file):
            return pattern
    return None


def extract(archive: Path, target: Path, progress: Progress) -> None:
    """\
Write the files that the loader reads from a release archive into `target`, as
a Snapshot directory. The archive is not trusted: nothing else is written.
"""
    try:
        with zipfile.ZipFile(archive) as zipped:
            members: dict[str, zipfile.ZipInfo] = {}
            for info in zipped.infolist():
                if info.is_dir() or (pattern := _wanted(info.filename)) is None:
                    continue
                path = PurePosixPath(info.filename)
                if (
                    path.is_absolute()
                    or ".." in path.parts
                    or "\\" in info.filename
                    or not _SAFE_NAME.fullmatch(path.name)
                ):
                    raise ReleaseError(
                        f"The archive has an unsafe file name: {info.filename!r}"
                    )
                if pattern in members:
                    raise ReleaseError(
                        f"The archive has more than one file '{pattern}'"
                    )
                members[pattern] = info

            if missing := [p for p in rf2_files.ALL if p not in members]:
                raise ReleaseError(
                    "The archive is not a release that Bouzyges can read, it "
                    f"lacks: {', '.join(missing)}"
                )
            total = sum(info.file_size for info in members.values())
            if total > MAX_EXTRACTED_BYTES:
                raise ReleaseError(
                    f"The files of the archive take {format_size(total)}, "
                    "too much for a release"
                )

            done = 0
            for pattern, info in members.items():
                folder = target.joinpath(*pattern.split("/")[:-1])
                folder.mkdir(parents=True, exist_ok=True)
                file = folder / PurePosixPath(info.filename).name
                with zipped.open(info) as source, open(file, "xb") as sink:
                    while chunk := source.read(CHUNK):
                        sink.write(chunk)
                        done += len(chunk)
                        progress("Extracting", done, total)
    except zipfile.BadZipFile as e:
        raise ReleaseError(f"The archive is damaged: {e}") from e


def _md5(file: Path) -> str:
    with open(file, "rb") as f:
        return hashlib.file_digest(f, "md5").hexdigest()


class _Stopped(Exception):
    """Ends the work of a thread that nobody waits for any more."""


async def _in_thread(
    work: Callable[[Progress], None], progress: Progress
) -> None:
    """\
Run `work` off the event loop, with what it reports brought back to the loop.
A cancellation stops it at its next report, and is not passed on before the
thread has ended, so that what it writes can be removed.
"""
    loop = asyncio.get_running_loop()
    stop = threading.Event()

    def report(stage: str, done: int, total: int) -> None:
        if stop.is_set():
            raise _Stopped
        loop.call_soon_threadsafe(progress, stage, done, total)

    job = asyncio.ensure_future(asyncio.to_thread(work, report))
    try:
        await asyncio.shield(job)
    except asyncio.CancelledError:
        stop.set()
        while not job.done():
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait([job])
        job.exception()  # Expected, and of no interest
        raise


def _unpack(
    archive: Path, checksum: str | None, target: Path, progress: Progress
) -> None:
    if checksum and _md5(archive) != checksum.lower():
        raise ReleaseError(
            "The checksum of the download does not match the published "
            "one. Try again"
        )
    if not zipfile.is_zipfile(archive):
        raise ReleaseError(
            "What was downloaded is not a zip file. Check your "
            "credentials and that your account may have this release"
        )
    extract(archive, target, progress)


async def install(
    release: str,
    fetch: Callable[[Path, Progress], Awaitable[str | None]],
    progress: Progress = lambda stage, done, total: None,
) -> CachedRelease:
    """\
Add a release to the cache. `fetch` writes its archive to the path given and
returns the MD5 checksum to expect, if one is published. A release that is
there already is left as it is. Failure and cancellation leave nothing behind.
"""
    parse_release(release)
    target = releases_dir() / release
    if target.is_dir():
        return CachedRelease(release, target)

    try:
        partial = Path(_temporary_directory())
    except OSError as e:
        raise ReleaseError(f"Can not write to {releases_dir()}: {e}") from e
    try:
        _remove_abandoned()
        archive = partial / "release.zip"
        checksum = await fetch(archive, progress)
        snapshot = partial / "Snapshot"
        await _in_thread(
            lambda report: _unpack(archive, checksum, snapshot, report),
            progress,
        )
        try:
            os.rename(snapshot, target)
        except OSError:
            # Another process may have been first
            if not target.is_dir():
                raise
    except OSError as e:
        raise ReleaseError(
            f"Could not store release {iso_date(release)}: {e}"
        ) from e
    finally:
        shutil.rmtree(partial, ignore_errors=True)
    return CachedRelease(release, target)
