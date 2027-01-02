"""\
Start of the Qt application.
"""

import asyncio
import json
import sys

import qasync

from bouzyges.parameters import PARAMS
from bouzyges.resume import Resume
from bouzyges.utils.logger import LOGGER

from .window import BouzygesWindow


def run_gui(
    welcome: bool = True,
    resume: Resume | None = None,
    config: str | None = None,
) -> None:
    """Show the main window and block until it is closed."""
    app = qasync.QApplication(sys.argv)
    loop = qasync.QEventLoop(app)
    asyncio.set_event_loop(loop)
    window = BouzygesWindow(
        loop=loop, welcome=welcome, resume=resume, imported=config
    )
    window.show()
    LOGGER.info(
        f"Parameters loaded: {json.dumps(PARAMS.model_dump(), indent=2)}"
    )
    with loop:
        loop.run_forever()
        # A download that was under way still has its files to remove
        loop.run_until_complete(window.finish())
