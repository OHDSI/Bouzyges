"""\
A run without a graphical interface, as described by PARAMS.
"""

import asyncio
from collections.abc import Callable

from bouzyges.core import Bouzyges
from bouzyges.parameters import PARAMS
from bouzyges.utils.logger import LOGGER, run_log_file


def _progress(stage: str) -> Callable[[int, int], None]:
    def report(value: int, maximum: int) -> None:
        LOGGER.info(f"{stage}: {value}/{maximum}")

    return report


async def _run_job() -> bool:
    bouzyges = await Bouzyges.prepare(
        progress_callback=_progress("Preparation")
    )
    return await bouzyges.run(progress_callback=_progress("Run"))


def run_headless() -> int:
    """Run the job and return the exit code of the program."""
    try:
        with run_log_file(PARAMS.log.log_to_file, PARAMS.out_dir):
            try:
                success = asyncio.run(_run_job())
            except Exception:
                LOGGER.exception("Could not complete the run")
                return 1
            if not success:
                LOGGER.error("The run failed")
                return 1
            return 0
    except OSError:
        LOGGER.exception("Could not write the log file")
        return 1
