"""\
Environment variables from `.env` files. Each later source wins: the
environment Bouzyges was started with, the configured files in their order, the
files given with `--env`, then the values typed for this session.
"""

import os
import tempfile
from collections.abc import Iterable, Mapping

import dotenv

from .logger import LOGGER

# What the files have replaced, to be put back before they are read again
_former: dict[str, str | None] = {}
# Files of `--env`, read after the configured ones
_overrides: list[str] = []
# Typed in the window, kept in memory only
_session: dict[str, str] = {}


def set_overrides(files: Iterable[str]) -> None:
    _overrides[:] = files


def set_session(values: Mapping[str, str]) -> None:
    """Replace the typed values; `apply_files` puts them in place."""
    _session.clear()
    _session.update(values)


def session() -> dict[str, str]:
    return dict(_session)


def missing_files(files: Iterable[str]) -> list[str]:
    """A message for every file that is to be read and is not there."""
    return [
        f"No such environment file: {os.path.abspath(path)}"
        for path in [*files, *_overrides]
        if not os.path.isfile(path)
    ]


def restore() -> set[str]:
    """Undo what the files have set, and return the names of the variables."""
    names = set(_former)
    for name, value in _former.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
    _former.clear()
    return names


def apply_files(files: Iterable[str]) -> tuple[set[str], list[str]]:
    """\
Set the variables of `files`, in place of what an earlier call has set. Returns
the names of the variables that may have changed and why files were not read.
"""
    files = list(files)
    changed = restore()
    problems = missing_files(files)
    for path in [*files, *_overrides]:
        if not os.path.isfile(path):
            continue
        LOGGER.info(f"Loading environment variables from {path}")
        try:
            # Literally: a password may well contain "${...}"
            values = dotenv.dotenv_values(path, interpolate=False)
        except (OSError, UnicodeError) as e:
            problems.append(f"Could not read {os.path.abspath(path)}: {e}")
            continue
        for name, value in values.items():
            if value is not None:
                _former.setdefault(name, os.environ.get(name))
                os.environ[name] = value
                changed.add(name)
    for name, value in _session.items():
        _former.setdefault(name, os.environ.get(name))
        # An empty value unsets: to some clients "" is not the same as none
        if value:
            os.environ[name] = value
        else:
            os.environ.pop(name, None)
        changed.add(name)
    return changed, problems


def _lines(values: Mapping[str, str]) -> str:
    quoted = {
        k: v.replace("\\", "\\\\").replace("'", "\\'")
        for k, v in values.items()
    }
    return "".join(f"{name}='{value}'\n" for name, value in quoted.items())


def write_file(path: str, values: Mapping[str, str]) -> None:
    """Write `values` to a file that only its owner can read."""
    # A temporary file is made with mode 0600, and replacing keeps it
    handle, temporary = tempfile.mkstemp(
        dir=os.path.dirname(os.path.abspath(path)), suffix=".tmp"
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(_lines(values))
        os.replace(temporary, path)
    except BaseException:
        os.unlink(temporary)
        raise
