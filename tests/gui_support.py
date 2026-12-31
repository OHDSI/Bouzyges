"""A window for tests, isolated from the settings and keys of the developer."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from bouzyges.parameters import PARAMS, RunParameters
from bouzyges.utils.logger import LOGGER

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PyQt6 import QtWidgets

    from bouzyges.gui import BouzygesWindow
except ImportError:  # pragma: no cover
    QtWidgets = None

SECRETS = (
    "OPENAI_API_KEY",
    "AZURE_API_KEY",
    "AZURE_API_ENDPOINT",
    "AZURE_OPENAI_API_KEY",
    "AZURE_OPENAI_ENDPOINT",
    "OPENAI_BASE_URL",
    "S1_API_KEY",
    "S1_ENDPOINT",
)


@unittest.skipIf(QtWidgets is None, "PyQt6 is not installed")
class WindowTest(unittest.TestCase):
    """\
Starts with default settings, an input file and an output directory that exist,
and no keys in the environment.
"""

    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(
            []
        )

    def setUp(self):
        environment = mock.patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        for name in SECRETS:
            os.environ.pop(name, None)

        self.addCleanup(self._restore, PARAMS.model_dump(), PARAMS.env)

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.input = self.directory / "terms.tsv"
        self.input.write_text("vocab\tcode\tterm\n", encoding="utf-8")

        PARAMS.env = type(PARAMS.env)()
        PARAMS.update(RunParameters().model_dump())
        PARAMS.read.file = str(self.input)
        PARAMS.out_dir = directory.name
        PARAMS.log.log_to_file = False
        PARAMS.run.cache_db = None

    @staticmethod
    def _restore(settings, env):
        PARAMS.update(settings)
        PARAMS.env = env

    def open_window(self):
        window = BouzygesWindow(loop=None)
        self.addCleanup(window.deleteLater)
        self.addCleanup(LOGGER.removeHandler, window.log_display)
        return window
