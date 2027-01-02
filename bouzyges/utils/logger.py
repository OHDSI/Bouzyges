import contextlib
import datetime
import logging
import os
import sys
from collections.abc import Iterator
from typing import TextIO


## Logging
# Importing the package configures nothing: the entry points do
LOGGER = logging.getLogger("Bouzyges")
FORMATTER = logging.Formatter(
    "[%(asctime)s] %(levelname)s [%(name)s.%(funcName)s:%(lineno)d] %(message)s"
)
_handler = logging.StreamHandler()


def configure_logging(
    stream: TextIO | None = None, *, libraries: bool = True
) -> None:
    """\
Send the log of Bouzyges to `stream`, by default stdout. With `libraries`, also
show what any library logs, on stderr. To be called once by a program, but
harmless if called again.
"""
    if libraries:
        logging.basicConfig(level=logging.INFO)
    LOGGER.removeHandler(_handler)
    # Before the handler is there: stdout can be for a program's own output
    LOGGER.info("Logging started")
    _handler.setStream(stream or sys.stdout)
    _handler.setFormatter(FORMATTER)
    LOGGER.addHandler(_handler)
    LOGGER.debug("Logging configured")


@contextlib.contextmanager
def run_log_file(enabled: bool, directory: str) -> Iterator[None]:
    """Copy the log of one run to a new file in `directory`, if `enabled`."""
    if not enabled:
        yield
        return

    date_str = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_file = os.path.join(directory, f"bouzyges-{date_str}.log")
    handler = logging.FileHandler(log_file)
    handler.setFormatter(FORMATTER)
    LOGGER.addHandler(handler)
    try:
        LOGGER.info(f"Now logging to file: {log_file}")
        yield
    finally:
        LOGGER.removeHandler(handler)
        handler.close()
