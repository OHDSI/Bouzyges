"""The screen of the results of a run, read from a history."""

import os
import unittest
from unittest import mock

from gui_support import QtWidgets, WindowTest

from bouzyges.file_io import FileReader
from bouzyges.history import (
    HISTORY_FILE,
    SCHEMA_VERSION,
    History,
    concept_ref,
    read_history,
)
from bouzyges.parameters import PARAMS

YES = QtWidgets and QtWidgets.QMessageBox.StandardButton.Yes


class ResultScreenTest(WindowTest):
    def setUp(self):
        super().setUp()
        self.window = self.open_window()
        self.window.loop = mock.Mock()
        os.environ["OPENAI_API_KEY"] = "key"
        PARAMS.run.cache_db = str(self.directory / "cache.db")
        self.input.write_text("vocab\tcode\tterm\nv\t1\tSore wing\n", "utf-8")
        reader = FileReader(PARAMS.read)
        reader.read()
        [portrait] = reader.parse()
        self.run_dir = self.directory / "run"
        self.run_dir.mkdir()
        self.history = self.run_dir / HISTORY_FILE
        history = History(str(self.history))
        history.write(
            "run",
            format=SCHEMA_VERSION,
            config=PARAMS.model_dump(),
            input_file=str(self.input),
        )
        job = history.for_job(portrait.job_id)
        job.write("job", vocab="v", code="1", term="Sore wing")
        job.decision(
            "llm",
            "supertype",
            True,
            concept=concept_ref(1, "Wing"),
            s1={"noul": 0.4},
        )
        job.write(
            "done",
            anchors=[concept_ref(1, "Wing")],
            attributes=[],
            scg="<<< 1",
        )
        self.screen = self.window.result_screen
        self.window.open_view(str(self.run_dir))

    def answer(self, button):
        return mock.patch.object(
            QtWidgets.QMessageBox, "question", return_value=button
        )

    def test_finished_run_opens_on_its_results(self):
        self.assertIs(self.window.screens.currentWidget(), self.screen)
        self.assertTrue(self.screen.retry_button.isHidden())
        self.assertIn('"Sore wing"', self.screen.preview.toPlainText())
        self.assertIn("1 of 1", self.screen.disagreement.text())

        legend = self.window.run_screen.hierarchy.legend

        def listed():
            return {
                label.text()
                for label in legend.findChildren(QtWidgets.QLabel)
                if label.text() and not label.isHidden()
            }

        self.assertFalse({"asking", "candidate"} & listed())

    def test_export_saves_what_is_previewed(self):
        options = self.screen.format_options
        options.setCurrentIndex(options.findData("CRS"))
        path = str(self.run_dir / "chosen.csv")
        with mock.patch.object(
            QtWidgets.QFileDialog,
            "getSaveFileName",
            return_value=(path, ""),
        ):
            self.screen.export_button.click()
        with open(path, encoding="utf-8") as f:
            self.assertEqual(
                f.read().splitlines(),
                self.screen.preview.toPlainText().splitlines(),
            )

    def test_rejected_result_can_be_retried(self):
        self.assertTrue(self.screen.reject_button.isEnabled())
        with self.answer(YES):
            self.screen.reject_button.click()
        self.assertEqual(
            self.window.run_screen.table.item(0, 1).text(), "failed (rejected)"
        )
        self.assertFalse(self.screen.reject_button.isEnabled())
        self.assertNotIn(
            "decision",
            [e["event"] for e in read_history(str(self.history))],
        )

        # The cache would answer as before
        with self.answer(QtWidgets.QMessageBox.StandardButton.No) as question:
            self.screen.retry_button.click()
        self.assertIn(
            os.path.abspath(PARAMS.run.cache_db), question.call_args.args[2]
        )
        self.assertIs(self.window.screens.currentWidget(), self.screen)

        with self.answer(YES):
            self.screen.retry_button.click()
        run = self.window.run_screen
        self.assertIs(self.window.screens.currentWidget(), run)
        # Back with the graphs, and with what only a run under way has
        labels = run.hierarchy.legend.findChildren(QtWidgets.QLabel)
        self.assertFalse(any(label.isHidden() for label in labels))
        self.window.loop.call_soon.assert_called_once_with(run.resume_now)


if __name__ == "__main__":
    unittest.main()
