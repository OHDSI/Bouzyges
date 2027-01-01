"""Putting rendered output on disk."""

from __future__ import annotations

import contextlib
import os

from bouzyges.utils.logger import LOGGER

from .render import Rendered


def failures_path(path: str) -> str:
    """\
Where the table of failed terms goes: next to the output, as neither CSV format
has room for them.
"""
    stem, extension = os.path.splitext(path)
    return f"{stem}.failed{extension}"


def save(rendered: Rendered, path: str) -> None:
    """Write the files that there is text for, each one whole."""
    for file, text in (
        (path, rendered.main),
        (failures_path(path), rendered.failures),
    ):
        if text is None:
            continue
        # Written aside and swapped in: a crash must not lose what is there
        with open(f"{file}.tmp", "w", encoding="utf-8", newline="") as f:
            f.write(text)
        os.replace(f"{file}.tmp", file)
        LOGGER.info(f"Written to {file}")


def remove_stale(rendered: Rendered, path: str, table: bool) -> None:
    """\
Delete the files of an earlier writing that there is no text for now. `table`
says whether failed terms have a file of their own.
"""
    files = [(path, rendered.main)]
    if table:
        files.append((failures_path(path), rendered.failures))
    for file, text in files:
        if text is None:
            with contextlib.suppress(FileNotFoundError):
                os.remove(file)
