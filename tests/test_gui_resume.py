"""Resuming a run from the window, with the job itself replaced."""

import asyncio
import os
import unittest
from pathlib import Path
from unittest import mock

from gui_support import QtWidgets, WindowTest, start_run

from bouzyges.cli import main
from bouzyges.file_io import FileReader
from bouzyges.history import HISTORY_FILE, History
from bouzyges.parameters import PARAMS
from bouzyges.resume import load_resume
from bouzyges.utils.logger import LOGGER

try:
    from bouzyges.core import Bouzyges
    from bouzyges.gui import BouzygesWindow
    from bouzyges.gui.environment import EnvironmentDialog
except ImportError:  # pragma: no cover
    Bouzyges = None


class ResumeScreenTest(WindowTest):
    def setUp(self):
        super().setUp()
        self.run_dir = self.directory / "run"
        self.run_dir.mkdir()
        self.input.write_text(
            "vocab\tcode\tterm\nv\t1\tgood\nv\t2\tbad\nv\t3\tlate\n",
            encoding="utf-8",
        )
        config = PARAMS.model_dump()
        config["llm"]["model_id"] = "recorded-model"
        history = History(str(self.run_dir / HISTORY_FILE))
        start_run(history, config, str(self.input))
        reader = FileReader(PARAMS.read)
        reader.read()
        good, bad, _ = (p.job_id for p in reader.parse())
        history.for_job(good).done([], [])
        history.for_job(bad).failed("no")
        self.window = BouzygesWindow(loop=mock.Mock(), welcome=True)
        self.addCleanup(self.window.deleteLater)
        self.addCleanup(LOGGER.removeHandler, self.window.log_display)

    def pick(self, directory: Path) -> mock.Mock:
        dialog = mock.patch.object(
            QtWidgets.QFileDialog,
            "getOpenFileName",
            return_value=(str(directory / "history.jsonl"), ""),
        )
        with dialog, mock.patch.object(QtWidgets.QMessageBox, "warning") as box:
            self.window.welcome.open_button.click()
        return box

    def test_welcome_leads_to_the_wizard(self):
        self.assertIs(self.window.screens.currentWidget(), self.window.welcome)
        self.assertFalse(self.window.save_action.isEnabled())
        self.window.welcome.new_button.click()
        self.assertTrue(self.window.save_action.isEnabled())
        self.assertIs(self.window.screens.currentWidget(), self.window.wizard)
        self.assertEqual(self.window.stack.currentIndex(), 0)

    def leave(self, answer: str) -> mock.Mock:
        """Press "Home" and answer the question it may ask."""
        button = getattr(QtWidgets.QMessageBox.StandardButton, answer)
        with mock.patch.object(
            QtWidgets.QMessageBox, "question", return_value=button
        ) as question:
            self.window.start_button.click()
        return question

    def enter_settings(self) -> None:
        def save(dialog):
            dialog.fields["OPENAI_API_KEY"].setText("entered")
            dialog.apply()
            return True

        self.window.welcome.new_button.click()
        with mock.patch.object(EnvironmentDialog, "exec", save):
            self.window.edit_environment()
        self.window.go_to(4)
        PARAMS.llm.model_id = "entered-model"
        self.window.model.load()

    def test_start_screen_discards_after_asking(self):
        fresh = PARAMS.model_dump()
        self.enter_settings()

        question = self.leave("Yes")
        self.assertIn("discarded", question.call_args.args[2])
        self.assertEqual(
            question.call_args.args[4],
            QtWidgets.QMessageBox.StandardButton.No,
        )
        self.assertIs(self.window.screens.currentWidget(), self.window.welcome)
        self.assertEqual(PARAMS.model_dump(), fresh)
        self.assertIsNone(PARAMS.env.OPENAI_API_KEY)
        self.assertNotIn("OPENAI_API_KEY", os.environ)

        self.window.welcome.new_button.click()
        self.assertEqual(self.window.stack.currentIndex(), 0)
        self.assertEqual(self.window.visited, set())
        self.assertEqual(
            self.window.model.model_input.text(), fresh["llm"]["model_id"]
        )

    def test_refusing_to_discard_stays_put(self):
        self.enter_settings()
        self.leave("No")
        self.assertIs(self.window.screens.currentWidget(), self.window.wizard)
        self.assertEqual(self.window.stack.currentIndex(), 4)
        self.assertEqual(PARAMS.llm.model_id, "entered-model")
        self.assertEqual(os.environ["OPENAI_API_KEY"], "entered")

    def test_start_screen_is_out_of_reach_during_a_run(self):
        self.window.welcome.new_button.click()
        screen = self.window.run_screen
        screen.running = True
        self.window.to_start()
        self.assertIs(self.window.screens.currentWidget(), self.window.wizard)

    def open_and_resume(self) -> None:
        self.pick(self.run_dir).assert_not_called()
        self.window.run_screen.resume_button.click()

    def test_resume_starts_at_once(self):
        os.environ["OPENAI_API_KEY"] = "key"
        self.pick(self.run_dir).assert_not_called()
        screen = self.window.run_screen
        self.assertIs(self.window.screens.currentWidget(), screen)
        self.assertTrue(screen.resume_button.isEnabled())
        self.window.loop.call_soon.assert_not_called()

        screen.resume_button.click()
        self.assertIn("1 done, 1 failed, 1 pending", screen.overview.text())
        self.window.loop.call_soon.assert_called_once_with(screen.resume_now)
        self.assertFalse(self.window.load_action.isEnabled())
        self.assertEqual(screen.config["llm"]["model_id"], "recorded-model")

        self.leave_run().assert_not_called()
        self.assertIs(self.window.screens.currentWidget(), self.window.welcome)
        self.assertNotEqual(PARAMS.llm.model_id, "recorded-model")

    def leave_run(self) -> mock.Mock:
        with mock.patch.object(QtWidgets.QMessageBox, "question") as question:
            self.window.run_screen.start_button.click()
        return question

    def test_refused_directory_stays_on_the_welcome_screen(self):
        box = self.pick(self.directory)
        box.assert_called_once()
        self.assertIn("no run history", box.call_args.args[2])
        self.assertIs(self.window.screens.currentWidget(), self.window.welcome)

    def test_run_of_another_schema_version_can_only_be_reviewed(self):
        history = self.run_dir / HISTORY_FILE
        history.unlink()
        old = History(str(history))
        with mock.patch("bouzyges.history.writer.SCHEMA_VERSION", 0):
            start_run(old, {})
        old.for_job("job").term_started(vocab="v", code="1", term="good")
        self.pick(self.run_dir).assert_not_called()
        screen = self.window.run_screen
        self.assertIs(self.window.screens.currentWidget(), screen)
        self.assertTrue(screen.resume_button.isHidden())

    def test_resume_runs_in_the_same_directory(self):
        os.environ["OPENAI_API_KEY"] = "key"
        self.open_and_resume()
        job = mock.Mock(run=mock.AsyncMock(return_value=True))
        prepare = mock.AsyncMock(return_value=job)
        with mock.patch.object(Bouzyges, "prepare", prepare):
            asyncio.run(self.window.run_screen.run())
        kwargs = prepare.call_args.kwargs
        self.assertEqual(kwargs["run_dir"], str(self.run_dir))
        self.assertEqual(kwargs["resume"].run_dir, str(self.run_dir))
        self.assertEqual(
            self.window.run_screen.run_status.text(), "Status: Finished"
        )

    def test_stopped_retries_leave_the_run_complete(self):
        history = History(str(self.run_dir / HISTORY_FILE))
        reader = FileReader(PARAMS.read)
        reader.read()
        _, bad, late = (p.job_id for p in reader.parse())
        history.for_job(late).failed("late")
        for job in (bad, late):
            log = history.for_job(job)
            log.term_started(vocab="v", code=job, term=job)
            log.stopped(cancelled=True)

        self.pick(self.run_dir).assert_not_called()
        results = self.window.result_screen
        self.assertIs(self.window.screens.currentWidget(), results)
        self.assertIn("1 done, 2 failed.", results.overview.text())
        table = self.window.run_screen.table
        rows = range(table.rowCount())
        self.assertEqual(
            sorted(table.item(row, 1).text() for row in rows),
            ["done", "failed", "failed"],
        )
        self.assertEqual(
            {table.item(row, 1).toolTip() for row in rows} - {"done"},
            {"no", "late"},
        )

    def test_counts_follow_the_run(self):
        os.environ["OPENAI_API_KEY"] = "key"
        self.open_and_resume()
        screen = self.window.run_screen
        seen = []

        async def finish_the_rest(**_):
            history = History(str(self.run_dir / HISTORY_FILE))
            for job in screen.resume.jobs - screen.resume.done:
                log = history.for_job(job)
                log.term_started(vocab="v", code=job, term=job)
                log.done([], [])
            screen.poll()
            seen.append(screen.overview.text())
            # Nothing to resume while it is under way
            self.assertTrue(screen.resume_button.isHidden())
            return True

        job = mock.Mock(run=finish_the_rest)
        prepare = mock.AsyncMock(return_value=job)
        with mock.patch.object(Bouzyges, "prepare", prepare):
            asyncio.run(screen.run())
        self.assertIn("3 done, 0 failed, 0 pending", seen[0])
        self.assertEqual(screen.run_status.text(), "Status: Finished")

    def test_command_line_opens_the_run(self):
        with mock.patch("bouzyges.gui.app.run_gui") as run_gui:
            main(["--resume", str(self.run_dir)])
        kwargs = run_gui.call_args.kwargs
        self.assertEqual(kwargs["resume"].run_dir, str(self.run_dir))

        window = BouzygesWindow(
            loop=mock.Mock(), resume=load_resume(self.run_dir)
        )
        self.addCleanup(window.deleteLater)
        self.addCleanup(LOGGER.removeHandler, window.log_display)
        self.assertIs(window.screens.currentWidget(), window.run_screen)


if __name__ == "__main__":
    unittest.main()
