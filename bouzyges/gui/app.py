"""\
Start of the Qt application.
"""

import asyncio
import sys

import qasync

from .window import BouzygesWindow


def run_gui() -> None:
    """Show the main window and block until it is closed."""
    app = qasync.QApplication(sys.argv)
    loop = qasync.QEventLoop(app)
    asyncio.set_event_loop(loop)
    window = BouzygesWindow(loop=loop)
    window.show()
    with loop:
        loop.run_forever()
