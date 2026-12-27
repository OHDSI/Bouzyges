from __future__ import annotations

import asyncio
import sys

from bouzyges.gui import BouzygesWindow
from bouzyges.utils.env import load_dotenv


import qasync


def main():
    loop = qasync.QEventLoop(APP)
    asyncio.set_event_loop(loop)
    window = BouzygesWindow(loop=loop)
    window.show()
    with loop:
        loop.run_forever()


if __name__ == "__main__":
    load_dotenv()
    APP = qasync.QApplication(sys.argv)
    main()
