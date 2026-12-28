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

    def run_job(self, **prepare) -> mock.Mock:
        with mock.patch.object(Bouzyges, "prepare", **prepare) as patched:
            asyncio.run(self.review.run())
        return patched

    def assert_status(self, status: str):
        self.assertTrue(self.review.run_button.isEnabled())
        self.assertEqual(self.review.run_status.text(), f"Status: {status}")

    def test_failed_preparation_leaves_the_window_usable(self):
        self.run_job(side_effect=ValueError("no server"))
        self.assert_status("Error occurred")

    def test_finished_run_leaves_the_window_usable(self):
        job = mock.Mock(run=mock.AsyncMock(return_value=True))
        self.run_job(new=mock.AsyncMock(return_value=job))
        self.assert_status("Finished")
        self.assertTrue(self.window.inputs.isEnabled())

    def test_run_with_failures_is_not_called_lost(self):
        job = mock.Mock(run=mock.AsyncMock(return_value=False))
        self.run_job(new=mock.AsyncMock(return_value=job))
        self.assert_status("Finished with errors, see the log")

    def test_changing_a_setting_forgets_the_last_outcome(self):
        self.run_job(side_effect=ValueError("no server"))
        self.window.model.model_input.setText("other-model")
        self.assert_status("Ready")

    def test_settings_are_locked_during_a_run(self):
        seen = []

        async def prepare(progress_callback, run_dir, resume=None):
            seen.append(self.window.inputs.isEnabled())
            seen.append(self.window.load_action.isEnabled())
            seen.append(self.review.run_button.isEnabled())
            self.window.go_to(0)
            seen.append(self.window.stack.currentIndex())
            raise ValueError("stop here")

        self.run_job(new=prepare)
        self.assertEqual(seen, [False, False, False, 0])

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
                running = asyncio.create_task(self.review.run())
                await asyncio.sleep(0.05)
                self.assertTrue(self.review.stop_button.isEnabled())
                self.review.stop_button.click()
                await asyncio.wait_for(running, 5)

        asyncio.run(scenario())
        self.assertEqual(cancelled, [True])
        self.assert_status("Stopped. Results already written are kept")
        self.assertFalse(self.review.stop_button.isEnabled())
        self.assertTrue(self.window.inputs.isEnabled())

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
                    running = asyncio.create_task(self.review.run())
                    await asyncio.sleep(0.05)
                    self.review.stop_button.click()
                    await asyncio.wait_for(running, 5)

        asyncio.run(scenario())
        self.assertEqual(len(started), 2)
        self.assertCountEqual(cancelled, started)
        snomed.async_client.aclose.assert_awaited_once()
        self.assert_status("Stopped. Results already written are kept")

    def test_invalid_settings_block_the_run(self):
        PARAMS.read.file = "no such file"
        prepare = self.run_job(new=mock.AsyncMock())
        prepare.assert_not_called()
        self.assertFalse(self.review.run_button.isEnabled())

    def test_unwritable_log_file_is_reported(self):
        PARAMS.log.log_to_file = True
        with mock.patch("logging.FileHandler", side_effect=OSError("denied")):
            self.run_job(new=mock.AsyncMock())
        self.assert_status("Error occurred")


if __name__ == "__main__":
    unittest.main()
