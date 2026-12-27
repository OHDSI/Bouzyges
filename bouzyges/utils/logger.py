import contextlib
import datetime
import logging
import os
import sys
from collections.abc import Iterator


## Logging
LOGGER = logging.getLogger("Bouzyges")
logging.basicConfig(level=logging.INFO)
LOGGER.info("Logging started")
# Default handler and formatter
LOGGER.handlers.clear()
_stdout_handler = logging.StreamHandler(sys.stdout)
FORMATTER = logging.Formatter(
    "[%(asctime)s] %(levelname)s [%(name)s.%(funcName)s:%(lineno)d] %(message)s"
)
_stdout_handler.setFormatter(FORMATTER)
LOGGER.addHandler(_stdout_handler)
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
