"""The window around a run, with the job itself replaced."""

import asyncio
import os
import unittest
from unittest import mock

from gui_support import WindowTest

from bouzyges.models import SemanticPortrait
from bouzyges.parameters import PARAMS

try:
    from bouzyges.core import Bouzyges
    from bouzyges.core.worker import BouzygesWorker
except ImportError:  # pragma: no cover
    Bouzyges = None


class RunTest(WindowTest):
    def setUp(self):
        super().setUp()
        os.environ["OPENAI_API_KEY"] = "key"
        self.window = self.open_window()
        self.review = self.window.review
        self.screen = self.window.run_screen

    def run_job(self, **prepare) -> mock.Mock:
        with mock.patch.object(Bouzyges, "prepare", **prepare) as patched:
            asyncio.run(self.window.run_new())
        return patched

    def assert_status(self, status: str):
        """The run has ended and is reported on its own screen."""
        self.assertIs(self.window.screens.currentWidget(), self.screen)
        self.assertTrue(self.screen.start_button.isEnabled())
        self.assertFalse(self.screen.stop_button.isEnabled())
        self.assertEqual(self.screen.run_status.text(), f"Status: {status}")

    def assert_back_to_review(self):
        """A run that did not begin leaves its settings to be changed."""
        self.assertIs(self.window.screens.currentWidget(), self.window.wizard)
        self.assertIs(self.window.stack.currentWidget().widget(), self.review)
        self.assertTrue(self.review.run_button.isEnabled())
        self.assertEqual(
            self.review.run_status.text(), "Status: Error occurred"
        )

    def test_failed_preparation_leaves_the_window_usable(self):
        self.run_job(side_effect=ValueError("no server"))
        self.assert_back_to_review()

    def test_bad_input_is_explained_when_the_run_starts(self):
        for rows, expected in (
            ("v\t1\tasthma\nv\t1\tgout\n", "vocab 'v' code '1'"),
            ("v\t\tasthma\n", "code is empty in data row(s) 1"),
        ):
            with self.subTest(expected=expected):
                self.input.write_text(
                    f"vocab\tcode\tterm\n{rows}", encoding="utf-8"
                )
                self.window.refresh()
                # The file is read by the run, not while it is set up
                self.assertEqual(self.window.inputs.problems(), [])
                self.assertTrue(self.review.run_button.isEnabled())

                untouched = mock.AsyncMock(side_effect=AssertionError)
                with mock.patch.multiple(
                    Bouzyges, get_snomed=untouched, get_prompter=untouched
                ):
                    asyncio.run(self.window.run_new())

                untouched.assert_not_called()
                self.assertIs(
                    self.window.screens.currentWidget(), self.window.wizard
                )
                self.assertIs(
                    self.window.stack.currentWidget().widget(), self.review
                )
                status = self.review.run_status.text()
                self.assertIn(expected, status)
                self.assertIn(str(self.input), status)
                # The step is marked, but can be run again
                inputs = self.window.inputs
                self.assertFalse(self.window.is_marked_valid(inputs))
                self.assertTrue(self.review.run_button.isEnabled())

        self.input.write_text("vocab\tcode\tterm\nv\t1\tgout\n", "utf-8")
        self.window.refresh()
        self.assertTrue(self.window.is_marked_valid(self.window.inputs))

    def test_finished_run_leaves_the_window_usable(self):
        job = mock.Mock(run=mock.AsyncMock(return_value=True))
        self.run_job(new=mock.AsyncMock(return_value=job))
        self.assert_status("Finished")

    def test_run_with_failures_is_not_called_lost(self):
        job = mock.Mock(run=mock.AsyncMock(return_value=False))
        self.run_job(new=mock.AsyncMock(return_value=job))
        self.assert_status("Finished with errors, see the log")

    def test_changing_a_setting_forgets_the_last_outcome(self):
        self.run_job(side_effect=ValueError("no server"))
        self.window.model.model_input.setText("other-model")
        self.assertEqual(self.review.run_status.text(), "Status: Ready")

    def test_settings_are_out_of_reach_during_a_run(self):
        seen = []

        async def prepare(progress_callback, run_dir, resume=None):
            seen.append(self.window.screens.currentWidget() is self.screen)
            seen.append(self.window.load_action.isEnabled())
            seen.append(self.window.environment_action.isEnabled())
            seen.append(self.screen.start_button.isEnabled())
            seen.append(self.screen.config_button.isEnabled())
            raise ValueError("stop here")

        self.run_job(new=prepare)
        self.assertEqual(seen, [True, False, False, False, True])

    def test_environment_is_in_the_menu_only_with_the_settings(self):
        action = self.window.environment_action
        self.window._show_welcome()
        self.assertFalse(action.isEnabled())
        self.window._show_wizard()
        self.assertTrue(action.isEnabled())

    def test_stop_abandons_the_run(self):
        cancelled = []

        async def hang(progress_callback, run_dir, resume=None):
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.append(True)
                raise

        async def scenario():
            with mock.patch.object(Bouzyges, "prepare", hang):
                running = asyncio.create_task(self.window.run_new())
                await asyncio.sleep(0.05)
                self.assertTrue(self.screen.stop_button.isEnabled())
                self.screen.stop_button.click()
                await asyncio.wait_for(running, 5)

        asyncio.run(scenario())
        self.assertEqual(cancelled, [True])
        self.assert_status("Stopped. Results already obtained are kept")
        # Not a step of the settings, so there is nothing to set them for
        self.assertFalse(self.window.environment_action.isEnabled())

    def test_stop_cancels_the_terms_under_way(self):
        started, cancelled = [], []

        async def hang(worker, progress_callback):
            started.append(worker)
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.append(worker)
                raise

        snomed = mock.Mock()
        snomed.async_client.aclose = mock.AsyncMock()
        snomed.get_release_date = mock.AsyncMock(return_value=None)
        job = Bouzyges(
            snomed=snomed,
            prompter=mock.Mock(),
            portraits=[SemanticPortrait("first"), SemanticPortrait("second")],
            run_dir=PARAMS.out_dir,
        )

        async def scenario():
            prepare = mock.AsyncMock(return_value=job)
            with mock.patch.object(Bouzyges, "prepare", prepare):
                with mock.patch.object(BouzygesWorker, "run", hang):
                    running = asyncio.create_task(self.window.run_new())
                    await asyncio.sleep(0.05)
                    self.screen.stop_button.click()
                    await asyncio.wait_for(running, 5)

        asyncio.run(scenario())
        self.assertEqual(len(started), 2)
        self.assertCountEqual(cancelled, started)
        snomed.async_client.aclose.assert_awaited_once()
        self.assert_status("Stopped. Results already obtained are kept")

    def test_invalid_settings_block_the_run(self):
        PARAMS.read.file = "no such file"
        prepare = self.run_job(new=mock.AsyncMock())
        prepare.assert_not_called()
        self.assertFalse(self.review.run_button.isEnabled())

    def test_unwritable_log_file_is_reported(self):
        PARAMS.log.log_to_file = True
        with mock.patch("logging.FileHandler", side_effect=OSError("denied")):
            self.run_job(new=mock.AsyncMock())
        self.assert_back_to_review()


if __name__ == "__main__":
    unittest.main()
