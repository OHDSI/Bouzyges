"""Secrets from the environment reach PARAMS, in the GUI too."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from env_support import isolate_environment

from bouzyges.parameters import PARAMS, EnvironmentParameters
from bouzyges.utils import env
from bouzyges.utils.logger import LOGGER

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PyQt6 import QtWidgets

    from bouzyges.gui import BouzygesWindow
    from bouzyges.gui.environment import EnvironmentDialog
    from bouzyges.gui.releases import ReleaseManager
    from bouzyges.gui.settings import remembered_env_files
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
        # After, so that it is undone first
        isolate_environment(self)
        os.environ.update(SECRETS)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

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
class EnvironmentFileTest(unittest.TestCase):
    def test_values_are_read_back_as_written(self):
        values = {
            "BRACES": "pa${HOME}ss",
            "UNDEFINED": "${UNDEFINED}",
            "DOLLAR": "$HOME $$ \\$x",
            "QUOTES": "it's \"quoted\" '",
            "BACKSLASHES": "a\\b \\n \\\\ \\' end\\",
        }
        with (
            mock.patch.dict(os.environ),
            tempfile.TemporaryDirectory() as directory,
        ):
            path = os.path.join(directory, "secrets.env")
            env.write_file(path, values)
            self.addCleanup(env.restore)
            _, problems = env.apply_files([path])
            self.assertEqual(problems, [])
            self.assertEqual({n: os.environ[n] for n in values}, values)
            env.restore()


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

    def write(self, name: str, text: str) -> str:
        path = self.directory / name
        path.write_text(text, encoding="utf-8")
        return str(path)

    def test_later_sources_win(self):
        first = self.write(
            "a.env", "AZURE_API_KEY=a\nOPENAI_API_KEY=a\nS1_API_KEY=a\n"
        )
        second = self.write("b.env", "OPENAI_API_KEY=b\nS1_API_KEY=b\n")
        env.set_overrides([self.write("c.env", "S1_API_KEY=c\n")])
        PARAMS.env_files = [first, second]
        self.assertEqual(PARAMS.load_environment(), [])
        self.assertEqual(os.environ["AZURE_API_KEY"], "a")
        self.assertEqual(os.environ["OPENAI_API_KEY"], "b")
        self.assertEqual(PARAMS.env.S1_API_KEY, "c")

        # A file that is no longer listed has no effect
        env.set_overrides([])
        PARAMS.env_files = []
        PARAMS.load_environment()
        self.assertEqual(PARAMS.env.AZURE_API_KEY, "key-from-env")
        self.assertIsNone(PARAMS.env.S1_API_KEY)
        self.assertNotIn("OPENAI_API_KEY", os.environ)

    def test_missing_file_is_reported(self):
        PARAMS.env_files = [str(self.directory / "absent.env")]
        [problem] = PARAMS.load_environment()
        self.assertIn("absent.env", problem)

    def test_typed_values_win_and_are_not_saved(self):
        env.set_overrides([self.write("a.env", "AZURE_API_KEY=from-file\n")])
        dialog = EnvironmentDialog(self.window)
        self.assertFalse(dialog.apply_button.isEnabled())
        dialog.fields["AZURE_API_KEY"].setText("typed")
        dialog.apply()
        self.assertEqual(os.environ["AZURE_API_KEY"], "typed")
        self.assertEqual(PARAMS.env.AZURE_API_KEY, "typed")
        self.assertEqual(PARAMS.env_files, [])

        env.set_overrides([])
        EnvironmentDialog(self.window).forget()
        self.assertEqual(PARAMS.env.AZURE_API_KEY, "key-from-env")

    def test_fields_hold_the_values_and_hide_them(self):
        dialog = EnvironmentDialog(self.window)
        edit = dialog.fields["AZURE_API_KEY"]
        self.assertEqual(edit.text(), "key-from-env")
        self.assertEqual(edit.echoMode(), QtWidgets.QLineEdit.EchoMode.Password)
        self.assertEqual(dialog.fields["OPENAI_API_KEY"].text(), "")

        # Only what is changed is kept, and a cleared field unsets
        edit.setText("")
        dialog.apply()
        self.assertEqual(env.session(), {"AZURE_API_KEY": ""})
        self.assertNotIn("AZURE_API_KEY", os.environ)
        self.assertIsNone(PARAMS.env.AZURE_API_KEY)

    def test_save_and_add_lists_a_private_file(self):
        dialog = EnvironmentDialog(self.window)
        value = "ty'ped \\ #x"
        dialog.file_fields["OPENAI_API_KEY"].setText(value)
        with mock.patch.object(dialog, "_choose_target", return_value=""):
            dialog.save_and_add()
        self.assertEqual(PARAMS.env_files, [])

        target = str(self.directory / "kept.env")
        with mock.patch.object(dialog, "_choose_target", return_value=target):
            dialog.save_and_add()
        self.assertEqual(PARAMS.env_files, [target])
        self.assertEqual(remembered_env_files(), [target])
        self.assertEqual(os.stat(target).st_mode & 0o777, 0o600)
        self.assertEqual(os.environ["OPENAI_API_KEY"], value)
        # Only what was typed
        with open(target, encoding="utf-8") as f:
            self.assertNotIn("AZURE", f.read())

    def test_filtered_dialog_shows_and_changes_only_its_variables(self):
        names = ("S1_API_KEY", "S1_ENDPOINT")
        env.set_session({"OPENAI_API_KEY": "hidden", "S1_API_KEY": "shown"})
        PARAMS.load_environment()
        dialog = EnvironmentDialog(self.window, names)
        self.assertEqual(tuple(dialog.fields), names)
        self.assertEqual(tuple(dialog.file_fields), names)
        dialog.fields["S1_ENDPOINT"].setText("https://s1.example")
        dialog.apply()
        self.assertEqual(
            env.session(),
            {
                "OPENAI_API_KEY": "hidden",
                "S1_API_KEY": "shown",
                "S1_ENDPOINT": "https://s1.example",
            },
        )

        EnvironmentDialog(self.window, names).forget()
        self.assertEqual(env.session(), {"OPENAI_API_KEY": "hidden"})
        self.assertEqual(os.environ["OPENAI_API_KEY"], "hidden")
        self.assertNotIn("S1_API_KEY", os.environ)
        # Nothing of what is shown is left to forget
        dialog = EnvironmentDialog(self.window, names)
        self.assertFalse(dialog.forget_button.isEnabled())

    def test_filter_takes_only_known_variables(self):
        with self.assertRaises(ValueError):
            EnvironmentDialog(self.window, ["NOT_OURS"])

    def test_places_that_need_few_variables_ask_for_them(self):
        shown = []

        def record(dialog):
            shown.append(dialog.names)
            return 0

        # The window of releases asks a provider, which is not what is tested
        with mock.patch.object(ReleaseManager, "refresh"):
            self.window.open_releases()
        with mock.patch.object(EnvironmentDialog, "exec", record):
            self.window.model.environment_button.click()
            self.window.model.prompter_options.setCurrentIndex(1)
            self.window.model.environment_button.click()
            self.window.systemone.environment_button.click()
            self.window.release_manager.environment_button.click()
            self.window.environment.variables_button.click()
            self.window.environment_action.trigger()
        self.window.release_manager.close()
        everything = tuple(EnvironmentParameters.model_fields)
        self.assertEqual(
            shown,
            [
                ("OPENAI_API_KEY", "OPENAI_BASE_URL"),
                (
                    "AZURE_API_KEY",
                    "AZURE_OPENAI_ENDPOINT",
                    "AZURE_API_ENDPOINT",
                ),
                ("S1_API_KEY", "S1_ENDPOINT"),
                ("MLDS_USERNAME", "MLDS_PASSWORD", "UMLS_API_KEY"),
                everything,
                everything,
            ],
        )

    def add(self, dialog, name: str, value: str):
        dialog.add_variable()
        row = dialog.new_variables[-1]
        row.name.setText(name)
        row.value.setText(value)
        return row

    def test_added_variables_are_saved(self):
        dialog = EnvironmentDialog(self.window, ["S1_API_KEY"])
        row = self.add(dialog, " MY_PROXY_2 ", "a value")
        self.assertEqual(
            row.value.echoMode(), QtWidgets.QLineEdit.EchoMode.Password
        )
        self.add(dialog, "", "")  # an empty row is left out
        dialog.remove_variable(self.add(dialog, "REMOVED", "x"))
        self.assertTrue(dialog.save_button.isEnabled())

        target = str(self.directory / "own.env")
        with mock.patch.object(dialog, "_choose_target", return_value=target):
            dialog.save_and_add()
        with open(target, encoding="utf-8") as f:
            self.assertEqual(f.read(), "MY_PROXY_2='a value'\n")
        self.assertEqual(os.environ.pop("MY_PROXY_2"), "a value")

    def test_bad_added_variables_are_not_saved(self):
        for name, value, reason in (
            ("", "v", "no variable name"),
            ("1ST", "v", "is not a variable name"),
            ("A=B", "v", "is not a variable name"),
            ("A B", "v", "is not a variable name"),
            ("\u00c9T\u00c9", "v", "is not a variable name"),
            ("S1_API_KEY", "v", "already has a field"),
            ("s1_api_key", "v", "already has a field"),
            ("OPENAI_API_KEY", "v", "not shown here"),
            ("TWICE", "v", "added twice"),
            ("NO_VALUE", "", "has no value"),
        ):
            with self.subTest(name=name):
                dialog = EnvironmentDialog(self.window, ["S1_API_KEY"])
                dialog.file_fields["S1_API_KEY"].setText("key")
                self.add(dialog, "TWICE", "v")
                row = self.add(dialog, name, value)
                self.assertFalse(dialog.save_button.isEnabled())
                self.assertIn(reason, dialog.problem.text())
                with mock.patch.object(dialog, "_choose_target") as choose:
                    dialog.save_and_add()
                choose.assert_not_called()

                dialog.remove_variable(row)
                self.assertTrue(dialog.save_button.isEnabled())
                self.assertEqual(dialog.problem.text(), "")

    def test_files_are_ordered_on_their_step(self):
        page = self.window.environment
        for name in ("a.env", "b.env"):
            path = self.write(name, f"OPENAI_API_KEY={name}\n")
            with mock.patch(
                "bouzyges.gui.pages.environment.choose_env_file",
                return_value=path,
            ):
                page.add_file()
        self.assertEqual(os.environ["OPENAI_API_KEY"], "b.env")
        page.move_file(-1)
        self.assertEqual(os.environ["OPENAI_API_KEY"], "a.env")
        page.remove_file()
        self.assertEqual(
            [os.path.basename(f) for f in PARAMS.env_files], ["a.env"]
        )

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
