"""The window around a run, with the job itself replaced."""

import asyncio
import os
import unittest
from unittest import mock

from bouzyges.parameters import PARAMS
from bouzyges.utils.logger import LOGGER

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PyQt6 import QtWidgets

    from bouzyges.core import Bouzyges
    from bouzyges.gui import BouzygesWindow
except ImportError:  # pragma: no cover
    QtWidgets = None


@unittest.skipIf(QtWidgets is None, "PyQt6 is not installed")
class RunTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(
            []
        )

    def setUp(self):
        self.addCleanup(PARAMS.update, PARAMS.model_dump())
        PARAMS.log.log_to_file = False
        self.window = BouzygesWindow(loop=None)
        self.addCleanup(self.window.deleteLater)
        self.addCleanup(LOGGER.removeHandler, self.window.log_display)

    def run_job(self, **prepare) -> None:
        async def click():
            with mock.patch.object(Bouzyges, "prepare", **prepare):
                await self.window.spin_bouzyges.__wrapped__(self.window)

        asyncio.run(click())

    def test_failed_preparation_leaves_the_window_usable(self):
        self.run_job(side_effect=ValueError("no server"))
        self.assertTrue(self.window.run_button.isEnabled())
        self.assertEqual(self.window.run_status.text(), "Status: Error occured")

    def test_finished_run_leaves_the_window_usable(self):
        job = mock.Mock(run=mock.AsyncMock(return_value=True))
        self.run_job(new=mock.AsyncMock(return_value=job))
        self.assertTrue(self.window.run_button.isEnabled())
        self.assertEqual(self.window.run_status.text(), "Status: Finished")


if __name__ == "__main__":
    unittest.main()
