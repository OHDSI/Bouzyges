"""\
Start of the Qt application.
"""

import asyncio
import json
import sys

import qasync

from bouzyges.parameters import PARAMS
from bouzyges.utils.logger import LOGGER

from .window import BouzygesWindow


def run_gui() -> None:
    """Show the main window and block until it is closed."""
    app = qasync.QApplication(sys.argv)
    loop = qasync.QEventLoop(app)
    asyncio.set_event_loop(loop)
    window = BouzygesWindow(loop=loop)
    window.show()
    LOGGER.info(
        f"Parameters loaded: {json.dumps(PARAMS.model_dump(), indent=2)}"
    )
    window.warn_about_prompter()
    with loop:
        loop.run_forever()
