"""The screen of a run, read from a history."""

import asyncio
import os
import unittest
from unittest import mock

from gui_support import QtWidgets, WindowTest, start_run

from bouzyges.history import (
    HISTORY_FILE,
    History,
    Ref,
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
        with mock.patch("bouzyges.history.writer.SCHEMA_VERSION", 0):
            start_run(history, {"format": "SCG"})
        job = history.for_job("job")
        job.term_started(vocab=None, code=None, term="Some term")
        job.decision("llm", "supertype", True, concept=Ref(1, "A"))
        for number in range(rejected):
            job.decision(
                "llm",
                "supertype",
                False,
                concept=Ref(100 + number, f"Child {number}"),
                parents=[1],
            )
        return str(run_dir)

    def boxes(self) -> int:
        return len(self.screen.hierarchy.boxes)

    def test_view_shows_the_terms_and_nothing_to_run(self):
        self.window.open_view(self.record(2))
        self.assertIs(self.window.screens.currentWidget(), self.screen)
        self.assertEqual(self.screen.table.item(0, 0).text(), "Some term")
        self.assertEqual(self.screen.table.item(0, 1).text(), "pending")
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
            job.term_started(vocab=None, code=None, term="Live term")
            job.done([], [])

            return mock.Mock(run=mock.AsyncMock(return_value=True))

        with mock.patch.object(
            Bouzyges, "prepare", mock.AsyncMock(side_effect=prepare)
        ):
            asyncio.run(self.screen.run())
        self.assertEqual(self.screen.table.item(0, 1).text(), "done")
        self.assertEqual(self.screen.term_note.toPlainText(), "<<<138875005")

    def test_ended_run_with_terms_left_can_be_resumed(self):
        os.environ["OPENAI_API_KEY"] = "key"
        self.input.write_text("vocab\tcode\tterm\nv\t1\tleft\n", "utf-8")

        def prepare(progress_callback, run_dir, resume=None):
            history = History(f"{run_dir}/{HISTORY_FILE}")
            start_run(history, PARAMS.model_dump(), str(self.input))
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
        file.write_text("llm:\n  model_id: from-file\n", "utf-8")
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
        self.assertEqual(PARAMS.llm.model_id, "from-file")

    def test_skip_goes_on_as_next_does(self):
        self.window.importer.skip_button.click()
        self.assertEqual(self.window.stack.currentIndex(), 1)

    def test_imported_configuration_marks_every_step(self):
        self.window.show_imported("run.yaml")
        self.assertIn("run.yaml", self.window.importer.loaded.text())
        outline = self.window.outline
        for row in range(len(self.window.steps) - 1):
            self.assertFalse(outline.item(row).icon().isNull(), row)

    def test_configuration_can_be_read_and_copied(self):
        dialog = ConfigDialog({"format": "SCG"}, self.window)
        self.addCleanup(dialog.deleteLater)
        self.assertTrue(dialog.text.isReadOnly())
        dialog.copy_button.click()
        clipboard = QtWidgets.QApplication.clipboard()
        self.assertEqual(clipboard.text(), "format: SCG\n")


class GraphsTest(WindowTest):
    """What the table and graphs of a term show."""

    def setUp(self):
        super().setUp()
        self.window = self.open_window()
        self.screen = self.window.run_screen
        self.path = str(self.directory / HISTORY_FILE)
        self.history = History(self.path)
        start_run(self.history, {"format": "SCG"})
        self.job = self.start()

    def start(self):
        job = self.history.for_job("job")
        job.term_started(vocab=None, code=None, term="Some term")
        return job

    def chain(self, length: int) -> None:
        """Concepts 1 to `length`, each accepted under the one before."""
        for number in range(1, length + 1):
            self.job.decision(
                "llm",
                "supertype",
                True,
                concept=Ref(number, f"Concept {number}"),
                parents=[number - 1] if number > 1 else [],
            )

    def show(self) -> None:
        self.window.open_view(str(self.directory))
        self.window.resize(980, 800)
        self.window.show()
        QtWidgets.QApplication.processEvents()

    def follow(self) -> None:
        """Read on, as during a run."""
        self.screen.running = True
        self.screen.poll()
        QtWidgets.QApplication.processEvents()

    def seen(self, view, key) -> bool:
        """Whether a box is in view, and not under the legend."""
        place = view.mapFromScene(view._places[key]).boundingRect()
        if view.legend and view.legend.geometry().intersects(
            place.translated(view.viewport().pos())
        ):
            return False
        return view.viewport().rect().contains(place)

    def row(self) -> list[str]:
        return [self.screen.table.item(0, c).text() for c in (1, 3, 4)]

    def test_stopped_retry_shows_the_attempt_that_failed(self):
        self.chain(2)
        self.job.decision("llm", "supertype", False, concept=Ref(9, "No"))
        self.job.failed("boom")
        self.start().decision("llm", "supertype", True, concept=Ref(5, "New"))
        self.job.stopped(cancelled=True)
        self.show()
        self.assertEqual(self.row(), ["failed", "2", "1"])
        self.assertEqual(set(self.screen.hierarchy.boxes), {1, 2, 9})
        self.assertEqual(self.screen.failure_note.toPlainText(), "Failed: boom")
        self.assertFalse(self.screen.failure_note.isHidden())

    def test_retry_under_way_is_shown_live(self):
        self.chain(2)
        self.job.failed("boom")
        self.show()
        self.start().decision("llm", "supertype", True, concept=Ref(5, "New"))
        self.follow()
        self.assertEqual(self.row(), ["running", "1", "0"])
        self.assertEqual(set(self.screen.hierarchy.boxes), {5})
        self.assertTrue(self.screen.failure_note.isHidden())

    def test_finished_hierarchy_opens_on_what_was_accepted(self):
        self.chain(8)
        self.job.done([Ref(8)], [])
        self.show()
        self.assertTrue(self.seen(self.screen.hierarchy, 8))
        self.assertFalse(self.seen(self.screen.hierarchy, 1))

    def test_concept_asked_about_is_followed(self):
        self.chain(6)
        self.show()
        self.job.asking("supertype", concept=Ref(7, "Seven"), parents=[6])
        self.follow()
        view = self.screen.hierarchy
        self.assertTrue(self.seen(view, 7))
        # Answered, and nothing else asked yet: the view stays
        self.job.decision(
            "llm", "supertype", True, concept=Ref(7, "Seven"), parents=[6]
        )
        self.follow()
        self.assertTrue(self.seen(view, 7))
        self.job.asking("supertype", concept=Ref(20, "Other"), parents=[1])
        self.follow()
        self.assertTrue(self.seen(view, 20))
        self.assertFalse(self.seen(view, 7))

    def test_concept_asked_about_is_clear_of_the_legend_in_a_low_view(self):
        self.chain(6)
        self.show()
        self.screen.terms.setSizes([1000, 1])
        self.job.asking("supertype", concept=Ref(7, "Seven"), parents=[6])
        self.follow()
        self.assertTrue(self.seen(self.screen.hierarchy, 7))

    def test_view_that_was_moved_is_left_alone(self):
        self.chain(6)
        self.show()
        view = self.screen.hierarchy
        view.horizontalScrollBar().triggerAction(
            QtWidgets.QAbstractSlider.SliderAction.SliderToMinimum
        )
        self.job.asking("supertype", concept=Ref(7, "Seven"), parents=[6])
        self.follow()
        self.assertFalse(self.seen(view, 7))
        # Reset goes back to following
        view.reset_view()
        self.assertTrue(self.seen(view, 7))

    def test_attribute_asked_about_is_in_focus(self):
        for number in range(10, 14):
            self.job.decision(
                "llm", "attribute", True, attribute=Ref(number, f"A{number}")
            )
        self.show()
        self.job.asking("value", attribute=Ref(13))
        self.follow()
        boxes = self.screen.attributes.boxes
        self.assertEqual(
            {key for key, box in boxes.items() if box.focus},
            {("attribute", 13), ("value", 13)},
        )


if __name__ == "__main__":
    unittest.main()
