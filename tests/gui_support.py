"""A window for tests, isolated from the settings and keys of the developer."""

import os
import tempfile
import unittest
from pathlib import Path

from env_support import isolate_environment

from bouzyges.parameters import PARAMS, RunParameters, SnomedParameters
from bouzyges.utils.logger import LOGGER

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PyQt6 import QtWidgets

    from bouzyges.gui import BouzygesWindow
except ImportError:  # pragma: no cover
    QtWidgets = None


def start_run(history, config: dict, input_file: str = "") -> None:
    """Head a history as a run does, with what the tests read of it."""
    history.run_started(
        run="run",
        app_version="",
        snomed_release=None,
        model="model",
        repeat_prompts=1,
        s1=None,
        editorial_guide_tag=None,
        prompts=None,
        input_file=input_file,
        config=config,
    )


@unittest.skipIf(QtWidgets is None, "PyQt6 is not installed")
class WindowTest(unittest.TestCase):
    """\
Starts with default settings, but for a Snowstorm server, an input file and an
output directory that exist, and no keys in the environment.
"""

    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(
            []
        )

    def setUp(self):
        self.addCleanup(PARAMS.update, PARAMS.model_dump())
        isolate_environment(self)

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.input = self.directory / "terms.tsv"
        self.input.write_text("vocab\tcode\tterm\n", encoding="utf-8")

        PARAMS.update(RunParameters().model_dump())
        # A server, which the tests fake; "rf2" needs a release to run with
        PARAMS.snomed = SnomedParameters(api_schema="snowstorm")
        PARAMS.read.file = str(self.input)
        PARAMS.out_dir = directory.name
        PARAMS.log.log_to_file = False
        PARAMS.run.cache_db = None
        # On by default, and needs a key of its own: see the System One tests
        PARAMS.s1.enabled = False

    def open_window(self):
        window = BouzygesWindow(loop=None)
        self.addCleanup(window.deleteLater)
        self.addCleanup(LOGGER.removeHandler, window.log_display)
        return window
