"""Secrets from the environment reach PARAMS, in the GUI too."""

import os
import unittest
from unittest import mock

from bouzyges.parameters import PARAMS, EnvironmentParameters
from bouzyges.utils.logger import LOGGER

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PyQt6 import QtWidgets

    from bouzyges.gui import BouzygesWindow
    from bouzyges.gui.widgets import EnvironmentVariableEditor
except ImportError:  # pragma: no cover
    QtWidgets = None

SECRETS = {
    "AZURE_API_KEY": "key-from-env",
    "AZURE_API_ENDPOINT": "https://azure.example",
}


class EnvironmentTest(unittest.TestCase):
    def setUp(self):
        environ = mock.patch.dict(os.environ, SECRETS)
        environ.start()
        self.addCleanup(environ.stop)
        saved = PARAMS.model_dump(), PARAMS.env.model_copy()
        PARAMS.env = EnvironmentParameters()

        def restore():
            PARAMS.update(saved[0])
            PARAMS.env = saved[1]

        self.addCleanup(restore)

    def assert_secrets(self):
        self.assertEqual(PARAMS.env.AZURE_API_KEY, "key-from-env")
        self.assertEqual(PARAMS.env.AZURE_API_ENDPOINT, "https://azure.example")

    def test_update_reads_the_environment(self):
        PARAMS.update(PARAMS.model_dump())
        self.assert_secrets()

    def test_update_keeps_values_absent_from_the_environment(self):
        PARAMS.env.AZURE_API_KEY = "typed"
        os.environ["AZURE_API_KEY"] = ""
        PARAMS.update(PARAMS.model_dump())
        self.assertEqual(PARAMS.env.AZURE_API_KEY, "typed")


@unittest.skipIf(QtWidgets is None, "PyQt6 is not installed")
class GuiEnvironmentTest(EnvironmentTest):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(
            []
        )

    def setUp(self):
        super().setUp()
        self.window = BouzygesWindow(loop=None)
        self.addCleanup(self.window.deleteLater)
        self.addCleanup(LOGGER.removeHandler, self.window.log_display)

    def test_window_start_reads_the_environment(self):
        self.assert_secrets()

    def test_environment_dialog_keeps_typed_value(self):
        dialog = EnvironmentVariableEditor(self.window, PARAMS.env)
        edit = next(
            e
            for e in dialog.findChildren(QtWidgets.QLineEdit)
            if e.text() == "key-from-env"
        )
        edit.setText("typed")
        dialog.save()
        PARAMS.update(PARAMS.model_dump())
        self.assertEqual(PARAMS.env.AZURE_API_KEY, "typed")

    def test_cancelled_config_dialogs_do_nothing(self):
        before = PARAMS.model_dump()
        for dialog, handler in (
            ("getOpenFileName", self.window.load_config),
            ("getSaveFileName", self.window.save_config),
        ):
            with (
                self.subTest(dialog=dialog),
                mock.patch.object(
                    QtWidgets.QFileDialog, dialog, return_value=("", "")
                ),
                mock.patch.object(QtWidgets.QMessageBox, "information") as box,
            ):
                handler()
                box.assert_not_called()
        self.assertEqual(PARAMS.model_dump(), before)
