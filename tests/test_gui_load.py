"""Loading and saving configuration files from the window."""

import unittest
from unittest import mock

import yaml
from gui_support import QtWidgets, WindowTest

from bouzyges.parameters import PARAMS
from bouzyges.utils.constants import CSV_SEPARATORS


class LoadConfigTest(WindowTest):
    def setUp(self):
        super().setUp()
        self.window = self.open_window()
        self.load(
            {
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
        )

    def load(self, config: dict) -> mock.Mock:
        path = self.directory / "run.yaml"
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        with (
            mock.patch.object(
                QtWidgets.QFileDialog,
                "getOpenFileName",
                return_value=(str(path), ""),
            ),
            mock.patch.object(QtWidgets.QMessageBox, "warning") as warning,
        ):
            self.window.load_config()
        return warning

    def shown(self) -> set[str]:
        """Texts of everything the steps currently offer to edit."""
        texts = set()
        for page in self.window.steps:
            edits = page.findChildren(QtWidgets.QLineEdit)
            boxes = page.findChildren(QtWidgets.QComboBox)
            texts |= {w.text() for w in edits if w.isVisibleTo(page)}
            texts |= {w.currentText() for w in boxes if w.isVisibleTo(page)}
        return texts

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
            "SNOMED CT Compositional Grammar (SCG)",
            "loaded-dir",
        ):
            with self.subTest(text=text):
                self.assertIn(text, shown)

    def test_showing_settings_does_not_rewrite_them(self):
        # More digits than the field shows
        self.load({"api": {"request_timeout": 0.125}})
        self.window.load_pages()
        self.assertEqual(PARAMS.api.request_timeout, 0.125)
        self.assertIsNone(PARAMS.api.repeat_prompts)

    def test_later_edits_reach_the_parameters(self):
        for page, parameters in (
            (self.window.inputs, lambda: PARAMS.read),
            (self.window.output, lambda: PARAMS.write),
        ):
            page.csv_options.sep_cb.setCurrentIndex(
                list(CSV_SEPARATORS).index(";")
            )
            self.assertEqual(parameters().sep, ";")
        self.window.advanced.repeats.setValue(5)
        self.assertEqual(PARAMS.api.repeat_prompts, 5)

    def test_cancelled_dialogs_change_nothing(self):
        before = PARAMS.model_dump()
        dialogs = QtWidgets.QFileDialog
        with (
            mock.patch.object(
                dialogs, "getOpenFileName", return_value=("", "")
            ),
            mock.patch.object(
                dialogs, "getSaveFileName", return_value=("", "")
            ),
            mock.patch.object(dialogs, "getExistingDirectory", return_value=""),
        ):
            for row in (
                self.window.inputs.file_row,
                self.window.output.dir_row,
                self.window.guide.dir_row,
                self.window.snomed.url_row,
                self.window.advanced.cache_row,
            ):
                row.select()
            self.window.load_config()
            self.window.save_config()
        self.assertEqual(PARAMS.model_dump(), before)
        self.assertEqual(self.window.inputs.file_input.text(), "loaded.tsv")

    def test_selected_cache_database_is_shown(self):
        with mock.patch.object(
            QtWidgets.QFileDialog,
            "getOpenFileName",
            return_value=("chosen.db", ""),
        ):
            self.window.advanced.cache_row.select()
        self.assertEqual(PARAMS.api.cache_db, "chosen.db")
        self.assertEqual(self.window.advanced.cache_input.text(), "chosen.db")

    def test_saved_file_has_the_settings_and_no_secrets(self):
        PARAMS.env.AZURE_API_KEY = "sEcReT"
        path = self.directory / "saved.yaml"
        with mock.patch.object(
            QtWidgets.QFileDialog,
            "getSaveFileName",
            return_value=(str(path), ""),
        ):
            self.window.save_config()
        text = path.read_text(encoding="utf-8")
        self.assertIn("loaded-model", text)
        self.assertNotIn("sEcReT", text)

    def test_human_prompter_is_reported_and_kept(self):
        warning = self.load({"api": {"prompter": "human"}})
        warning.assert_called_once()
        model = self.window.model
        self.assertEqual(PARAMS.api.prompter, "human")
        self.assertEqual(model.prompter_options.currentIndex(), -1)
        self.assertTrue(model.warning.isVisibleTo(model))
        self.assertFalse(self.window.is_marked_valid(model))
        self.assertFalse(self.window.review.run_button.isEnabled())

        model.prompter_options.setCurrentIndex(0)
        self.assertEqual(PARAMS.api.prompter, "openai")
        self.assertFalse(model.warning.isVisibleTo(model))

    def test_human_prompter_is_not_offered(self):
        options = self.window.model.prompter_options
        offered = [options.itemText(i) for i in range(options.count())]
        self.assertEqual(offered, ["OpenAI", "Azure OpenAI"])


if __name__ == "__main__":
    unittest.main()
