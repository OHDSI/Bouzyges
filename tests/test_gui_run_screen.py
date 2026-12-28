"""The screen of a run, read from a history."""

import asyncio
import os
import unittest
from unittest import mock

from gui_support import QtWidgets, WindowTest

from bouzyges.history import (
    HISTORY_FILE,
    SCHEMA_VERSION,
    History,
    concept_ref,
)
from bouzyges.parameters import PARAMS

try:
    from bouzyges.core import Bouzyges
    from bouzyges.gui.run_screen import ConfigDialog
except ImportError:  # pragma: no cover
    Bouzyges = None


class RunScreenTest(WindowTest):
    def setUp(self):
        super().setUp()
        self.window = self.open_window()
        self.screen = self.window.run_screen

    def record(self, rejected: int) -> str:
        """A history of one term with `rejected` children of its anchor."""
        run_dir = self.directory / "run"
        run_dir.mkdir()
        history = History(str(run_dir / HISTORY_FILE))
        history.write("run", config={"format": "SCG"})
        job = history.for_job("job")
        job.write("job", term="Some term")
        job.decision("llm", "supertype", True, concept=concept_ref(1, "A"))
        for number in range(rejected):
            job.decision(
                "llm",
                "supertype",
                False,
                concept=concept_ref(100 + number, f"Child {number}"),
                parents=[1],
            )
        return str(run_dir)

    def boxes(self) -> int:
        return len(self.screen.hierarchy.boxes)

    def test_view_shows_the_terms_and_nothing_to_run(self):
        self.window.open_view(self.record(2))
        self.assertIs(self.window.screens.currentWidget(), self.screen)
        self.assertEqual(self.screen.table.item(0, 0).text(), "Some term")
        self.assertEqual(self.screen.table.item(0, 1).text(), "unfinished")
        self.assertTrue(self.screen.stop_button.isHidden())
        self.assertTrue(self.screen.resume_button.isHidden())
        self.assertEqual(self.screen.config, {"format": "SCG"})

        with mock.patch.object(QtWidgets.QMessageBox, "question") as question:
            self.screen.start_button.click()
        question.assert_not_called()
        self.assertIs(self.window.screens.currentWidget(), self.window.welcome)

    def test_directory_without_history_is_refused(self):
        with mock.patch.object(QtWidgets.QMessageBox, "warning") as box:
            self.window.open_view(str(self.directory))
        box.assert_called_once()
        self.assertIsNot(self.window.screens.currentWidget(), self.screen)

    def test_few_rejections_are_shown_one_by_one(self):
        self.window.open_view(self.record(6))
        self.assertEqual(self.boxes(), 7)

    def test_many_rejections_are_one_box_until_clicked(self):
        self.window.open_view(self.record(7))
        self.assertEqual(self.boxes(), 2)
        group = next(k for k in self.screen.hierarchy.boxes if k != 1)
        self.screen.hierarchy.clicked.emit(group)
        self.assertEqual(self.boxes(), 8)
        self.screen.hierarchy.clicked.emit(100)
        self.assertEqual(self.boxes(), 2)

    def test_run_is_followed_from_its_history(self):
        def prepare(progress_callback, run_dir, resume=None):
            job = History(f"{run_dir}/{HISTORY_FILE}").for_job("job")
            job.write("job", term="Live term")
            job.write("done", scg="=== 1")

            return mock.Mock(run=mock.AsyncMock(return_value=True))

        with mock.patch.object(
            Bouzyges, "prepare", mock.AsyncMock(side_effect=prepare)
        ):
            asyncio.run(self.screen.run())
        self.assertEqual(self.screen.table.item(0, 1).text(), "done")
        self.assertEqual(self.screen.term_note.toPlainText(), "=== 1")

    def test_ended_run_with_terms_left_can_be_resumed(self):
        os.environ["OPENAI_API_KEY"] = "key"
        self.input.write_text("vocab\tcode\tterm\nv\t1\tleft\n", "utf-8")

        def prepare(progress_callback, run_dir, resume=None):
            History(f"{run_dir}/{HISTORY_FILE}").write(
                "run",
                format=SCHEMA_VERSION,
                config=PARAMS.model_dump(),
                input_file=str(self.input),
            )
            return mock.Mock(run=mock.AsyncMock(return_value=False))

        with mock.patch.object(
            Bouzyges, "prepare", mock.AsyncMock(side_effect=prepare)
        ):
            asyncio.run(self.screen.run())
        self.assertFalse(self.screen.resume_button.isHidden())
        self.assertTrue(self.screen.resume_button.isEnabled())
        self.assertFalse(self.screen.resumed)

    def test_progress_counts_the_terms_that_are_over(self):
        def prepare(progress_callback, run_dir, resume=None):
            progress_callback(3, 3)

            async def run(progress_callback):
                progress_callback(2, 5)
                return True

            return mock.Mock(run=run)

        with mock.patch.object(
            Bouzyges, "prepare", mock.AsyncMock(side_effect=prepare)
        ):
            asyncio.run(self.screen.run())
        bar = self.screen.progress_bar
        self.assertEqual((bar.value(), bar.maximum()), (2, 5))

    def test_config_loaded_from_the_start_screen_fills_the_steps(self):
        file = self.directory / "run.yaml"
        file.write_text("api:\n  llm_model_id: from-file\n", "utf-8")
        self.window._show_welcome()
        dialog = mock.patch.object(
            QtWidgets.QFileDialog,
            "getOpenFileName",
            return_value=("", ""),
        )
        with dialog:
            self.window.welcome.load_button.click()
        self.assertIs(self.window.screens.currentWidget(), self.window.welcome)

        dialog = mock.patch.object(
            QtWidgets.QFileDialog,
            "getOpenFileName",
            return_value=(str(file), ""),
        )
        with dialog:
            self.window.welcome.load_button.click()
        self.assertIs(self.window.screens.currentWidget(), self.window.wizard)
        self.assertEqual(PARAMS.api.llm_model_id, "from-file")

    def test_skip_goes_on_as_next_does(self):
        self.window.importer.skip_button.click()
        self.assertEqual(self.window.stack.currentIndex(), 1)

    def test_imported_configuration_marks_every_step(self):
        self.window.show_imported("run.yaml")
        self.assertIn("run.yaml", self.window.importer.loaded.text())
        outline = self.window.outline
        for row in range(len(self.window.steps) - 1):
            self.assertFalse(outline.item(row).icon().isNull(), row)

    def test_history_off_leaves_only_the_progress(self):
        PARAMS.history.enabled = False
        job = mock.Mock(run=mock.AsyncMock(return_value=True))
        with mock.patch.object(
            Bouzyges, "prepare", mock.AsyncMock(return_value=job)
        ):
            asyncio.run(self.screen.run())
        self.assertTrue(self.screen.terms.isHidden())
        self.assertFalse(self.screen.no_history.isHidden())

    def test_configuration_can_be_read_and_copied(self):
        dialog = ConfigDialog({"format": "SCG"}, self.window)
        self.addCleanup(dialog.deleteLater)
        self.assertTrue(dialog.text.isReadOnly())
        dialog.copy_button.click()
        clipboard = QtWidgets.QApplication.clipboard()
        self.assertEqual(clipboard.text(), "format: SCG\n")


if __name__ == "__main__":
    unittest.main()
