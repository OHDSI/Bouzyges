"""Secrets from the environment reach PARAMS, in the GUI too."""

import os
import tempfile
import unittest
from unittest import mock

from bouzyges.parameters import PARAMS, EnvironmentParameters
from bouzyges.utils.logger import LOGGER

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PyQt6 import QtWidgets

    from bouzyges.gui import BouzygesWindow
    from bouzyges.gui.environment import EnvironmentDialog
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

    def load(self, dialog, text: str) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, ".env")
            with open(path, "w", encoding="utf-8") as stream:
                stream.write(text)
            with mock.patch.object(dialog, "_choose_file", return_value=path):
                dialog.load_file()

    def test_environment_dialog_keeps_typed_value(self):
        dialog = EnvironmentDialog(self.window)
        edit = dialog.fields["AZURE_API_KEY"]
        self.assertEqual(edit.text(), "key-from-env")
        edit.setText("typed")
        dialog.save()
        PARAMS.update(PARAMS.model_dump())
        self.assertEqual(PARAMS.env.AZURE_API_KEY, "typed")
        self.assertEqual(os.environ["AZURE_API_KEY"], "typed")

    def test_env_file_applies_on_save(self):
        dialog = EnvironmentDialog(self.window)
        self.load(
            dialog,
            "export AZURE_API_KEY=from-file\nOPENAI_BASE_URL=http://b/\n",
        )
        self.assertEqual(dialog.fields["AZURE_API_KEY"].text(), "from-file")
        self.assertEqual(os.environ["AZURE_API_KEY"], "key-from-env")
        # Names are shown, values are not
        self.assertIn("OPENAI_BASE_URL", dialog.loaded.text())
        self.assertNotIn("from-file", dialog.loaded.text())
        dialog.save()
        self.assertEqual(PARAMS.env.AZURE_API_KEY, "from-file")
        self.assertEqual(os.environ["OPENAI_BASE_URL"], "http://b/")

    def test_cancelled_env_file_changes_nothing(self):
        dialog = EnvironmentDialog(self.window)
        with mock.patch.object(dialog, "_choose_file", return_value=""):
            dialog.load_file()
        self.assertEqual(dialog.fields["AZURE_API_KEY"].text(), "key-from-env")
        self.assertEqual(dialog.extra, {})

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
