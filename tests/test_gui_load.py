"""Loading a configuration file into an open window."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

from bouzyges.parameters import PARAMS
from bouzyges.utils.constants import CSV_SEPARATORS
from bouzyges.utils.logger import LOGGER

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PyQt6 import QtWidgets

    from bouzyges.gui import BouzygesWindow
except ImportError:  # pragma: no cover
    QtWidgets = None


@unittest.skipIf(QtWidgets is None, "PyQt6 is not installed")
class LoadConfigTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(
            []
        )

    def setUp(self):
        self.addCleanup(PARAMS.update, PARAMS.model_dump())
        self.window = BouzygesWindow(loop=None)
        self.addCleanup(self.window.deleteLater)
        self.addCleanup(LOGGER.removeHandler, self.window.log_display)

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.config = {
            "api": {
                "prompter": "azure",
                "llm_model_id": "loaded-model",
                "max_concurrent_workers": 3,
                "cache_db": "loaded.db",
            },
            "log": {"log_to_file": False, "logging_level": 30},
            "read": {"file": "loaded.tsv", "sep": ","},
            "write": {"file": "loaded.json", "quoting": 1},
            "format": "SCG",
            "out_dir": "loaded-dir",
        }
        path = Path(directory.name) / "run.yaml"
        path.write_text(yaml.safe_dump(self.config), encoding="utf-8")
        self.load(str(path))

    def load(self, path: str) -> None:
        with mock.patch.object(
            QtWidgets.QFileDialog,
            "getOpenFileName",
            return_value=(path, ""),
        ):
            self.window.load_config()

    def shown(self) -> set[str]:
        """Texts of everything the window currently offers to edit."""
        central = self.window.centralWidget()
        edits = central.findChildren(QtWidgets.QLineEdit)
        boxes = central.findChildren(QtWidgets.QComboBox)
        # Replaced widgets stay hidden until Qt gets to delete them
        return {w.text() for w in edits if w.isVisibleTo(central)} | {
            w.currentText() for w in boxes if w.isVisibleTo(central)
        }

    def test_fields_show_the_loaded_values(self):
        shown = self.shown()
        for text in (
            "Azure OpenAI",
            "loaded-model",
            "3",
            "loaded.db",
            "WARNING",
            "loaded.tsv",
            "loaded.json",
            "SCG",
            "loaded-dir",
        ):
            with self.subTest(text=text):
                self.assertIn(text, shown)

    def test_later_edits_reach_the_parameters(self):
        for widget, parameters in (
            (self.window.input_options_widget, lambda: PARAMS.read),
            (self.window.out_options_widget, lambda: PARAMS.write),
        ):
            widget.sep_cb.setCurrentIndex(list(CSV_SEPARATORS).index(";"))
            self.assertEqual(parameters().sep, ";")

    def test_cancelled_file_selection_keeps_the_value(self):
        for select in (self.window.select_input, self.window.select_cache_db):
            with mock.patch.object(
                QtWidgets.QFileDialog,
                "getOpenFileName",
                return_value=("", ""),
            ):
                select()
        self.assertEqual(PARAMS.read.file, "loaded.tsv")
        self.assertEqual(PARAMS.api.cache_db, "loaded.db")
        self.assertEqual(self.window.input_file.text(), "loaded.tsv")

    def test_selected_cache_database_is_shown(self):
        with mock.patch.object(
            QtWidgets.QFileDialog,
            "getOpenFileName",
            return_value=("chosen.db", ""),
        ):
            self.window.select_cache_db()
        self.assertEqual(PARAMS.api.cache_db, "chosen.db")
        self.assertIn("chosen.db", self.shown())
