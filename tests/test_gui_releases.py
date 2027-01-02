"""The releases in the window, run headless (offscreen Qt)."""

import asyncio
import functools
import os
import threading
import time
import unittest
from unittest import mock

from gui_support import QtWidgets, WindowTest

from bouzyges import snomedctl
from bouzyges.history import HISTORY_FILE, History
from bouzyges.parameters import PARAMS, SnomedParameters
from bouzyges.snomedctl import providers
from bouzyges.snomedctl.providers import provider_for

from tests import release_fixture as rf

if QtWidgets is not None:
    import qasync

    from bouzyges.gui.releases import missing_release


def on_loop(test):
    """Run a test on an event loop, which the slots of the window need."""

    @functools.wraps(test)
    def run(self):
        asyncio.run(test(self))

    return run


async def until(event: threading.Event) -> None:
    while not event.is_set():
        await asyncio.sleep(0.005)


async def click(button) -> None:
    """Click, and let the slot start, as the event loop of the window does."""
    button.click()
    await asyncio.sleep(0)


class ReleaseWindowTest(WindowTest):
    def setUp(self) -> None:
        super().setUp()
        PARAMS.snomed = SnomedParameters()
        self.servers = rf.FakeServers(
            {
                "20200101": rf.archive(self.directory, "20200101"),
                "20190731": rf.archive(self.directory, "20190731"),
            }
        )
        patch = mock.patch.object(providers, "_client", self.servers.client)
        patch.start()
        self.addCleanup(patch.stop)
        self.window = self.open_window()

    async def wait(self, condition) -> None:
        deadline = time.monotonic() + 30
        while not condition():
            self.assertLess(time.monotonic(), deadline, "Timed out")
            self.app.processEvents()
            await asyncio.sleep(0.005)

    def answer(self, yes: bool):
        buttons = QtWidgets.QMessageBox.StandardButton
        return mock.patch.object(
            QtWidgets.QMessageBox,
            "question",
            return_value=buttons.Yes if yes else buttons.No,
        )

    async def open_manager(self):
        await click(self.window.welcome.releases_button)
        manager = self.window.release_manager
        self.addCleanup(manager.stop)
        await self.wait(lambda: manager.table.rowCount() == 2)
        return manager

    @on_loop
    async def test_manager_lists_downloads_and_deletes(self):
        manager = await self.open_manager()
        self.assertEqual(manager.table.item(0, 0).text(), "2020-01-01")
        self.assertEqual(manager.table.item(0, 1).text(), "")
        self.assertEqual(manager.table.columnCount(), 2)
        self.assertFalse(manager.delete_button.isEnabled())

        # Without credentials it says which are missing
        await click(manager.download_button)
        self.assertIn("UMLS_API_KEY", manager.status.text())
        self.assertEqual(self.servers.requests[1:], [])

        os.environ["UMLS_API_KEY"] = "secret"
        await click(manager.refresh_button)
        await self.wait(lambda: manager.table.rowCount() == 2)
        manager.table.selectRow(1)
        await click(manager.download_button)
        await self.wait(lambda: not manager.downloading)
        self.assertEqual([r.release for r in snomedctl.cached()], ["20190731"])
        self.assertEqual(manager.selected(), "20190731")
        self.assertIn("is downloaded", manager.status.text())
        self.assertTrue(manager.progress_bar.isHidden())
        self.assertNotEqual(manager.table.item(1, 1).text(), "")
        options = self.window.snomed.release_options
        self.assertEqual(options.findText("2019-07-31"), 1)

        with self.answer(False):
            await click(manager.delete_button)
        self.assertEqual(len(snomedctl.cached()), 1)
        with self.answer(True):
            await click(manager.delete_button)
        self.assertEqual(snomedctl.cached(), [])
        self.assertEqual(options.findText("2019-07-31"), -1)

    @on_loop
    async def test_athena_is_asked_on_click_only(self):
        manager = await self.open_manager()
        hosts = ("athena.ohdsi.org", "api.github.com")
        asked = [r for r in self.servers.requests if r.url.host in hosts]
        self.assertEqual(asked, [])

        async def ask() -> str:
            await click(manager.athena.button)
            await self.wait(lambda: manager.athena.button.isEnabled())
            return manager.athena.text.text()

        def marked() -> list[str]:
            return [
                manager.table.item(row, 0).text()
                for row in range(manager.table.rowCount())
                if manager.table.item(row, 0).background().color().name()
                == "#ffe08a"
            ]

        self.servers.notes = [rf.notes("v20200301", "2019-07-31")]
        text = await ask()
        self.assertIn("Athena has vocabulary release v20200301", text)
        self.assertIn(
            "International 2019-07-31. The date is from the OHDSI release "
            "notes on GitHub.",
            text,
        )
        self.assertNotIn("Asking", text)
        self.assertEqual(marked(), ["2019-07-31"])
        self.assertEqual(manager.selected(), "20190731")

        self.servers.notes = [rf.notes("v20200301", "2018-01-31")]
        self.assertIn("not in the list", await ask())
        self.assertEqual(marked(), [])

        self.servers.athena_status = 403
        self.assertIn("HTTP 403", await ask())
        self.assertEqual(marked(), [])

    async def match(self, date: str):
        """Press the button of the source page, with Athena at `date`."""
        self.servers.notes = [rf.notes("v20200301", date)]
        page = self.window.snomed
        await click(page.athena.button)
        await self.wait(lambda: page.athena.button.isEnabled())
        return page, page.athena.text.text()

    @on_loop
    async def test_source_page_chooses_the_release_of_athena(self):
        rf.downloaded("20190731")
        rf.downloaded("20200101")
        self.window.load_pages()
        self.assertEqual(self.servers.requests, [])
        page, text = await self.match("2019-07-31")
        self.assertIn("release notes on GitHub. It is downloaded, and", text)
        self.assertEqual(PARAMS.snomed.rf2.release, 20190731)
        self.assertEqual(page.release_options.currentText(), "2019-07-31")
        self.assertTrue(page.download_match_button.isHidden())
        # What is said follows what is chosen
        page.release_options.setCurrentIndex(0)
        self.assertTrue(page.athena.text.text().endswith("It is downloaded."))

        # A failure changes nothing
        self.servers.athena_status = 403
        page, text = await self.match("2020-01-01")
        self.assertIn("version unknown. OHDSI Athena answered", text)
        self.assertIsNone(PARAMS.snomed.rf2.release)
        self.assertTrue(page.download_match_button.isHidden())

    @on_loop
    async def test_source_page_offers_to_download_the_release_of_athena(self):
        os.environ["UMLS_API_KEY"] = "secret"
        page, text = await self.match("2019-07-31")
        self.assertTrue(text.endswith("It is not downloaded."))
        self.assertIsNone(PARAMS.snomed.rf2.release)
        self.assertFalse(page.download_match_button.isHidden())

        # Closed without downloading: nothing is chosen, now or later
        await click(page.download_match_button)
        manager = self.window.release_manager
        self.addCleanup(manager.stop)
        await self.wait(lambda: manager.table.rowCount() == 2)
        self.assertEqual(manager.selected(), "20190731")
        await click(manager.close_button)
        self.assertIsNone(PARAMS.snomed.rf2.release)

        await click(page.download_match_button)
        await self.wait(lambda: manager.table.rowCount() == 2)
        await click(manager.download_button)
        await self.wait(lambda: not manager.downloading)
        self.assertIsNone(PARAMS.snomed.rf2.release)
        await click(manager.close_button)
        self.assertEqual(PARAMS.snomed.rf2.release, 20190731)
        self.assertIn("chosen for the run", page.athena.text.text())
        self.assertTrue(page.download_match_button.isHidden())

    @on_loop
    async def test_own_folder_is_not_replaced_by_the_release_of_athena(self):
        rf.downloaded("20190731")
        self.window.load_pages()
        page = self.window.snomed
        await click(page.folder_radio)
        self.assertFalse(page.athena.isEnabled())
        self.assertIsNone(PARAMS.snomed.rf2.release)

    @on_loop
    async def test_athena_status_names_github_while_it_is_asked(self):
        manager = await self.open_manager()
        go_on = threading.Event()
        self.addCleanup(go_on.set)
        answer = self.servers.answer

        async def slow(request):
            if request.url.host == "api.github.com":
                await until(go_on)
            return answer(request)

        self.servers.answer = slow
        await click(manager.athena.button)
        await self.wait(lambda: "GitHub" in manager.athena.text.text())
        self.assertIn("v20200301. Asking GitHub", manager.athena.text.text())
        go_on.set()
        await self.wait(lambda: manager.athena.button.isEnabled())
        self.assertNotIn("Asking", manager.athena.text.text())

    @on_loop
    async def test_cancelled_download_keeps_nothing(self):
        os.environ["UMLS_API_KEY"] = "secret"
        manager = await self.open_manager()
        started, go_on = threading.Event(), threading.Event()
        self.addCleanup(go_on.set)
        answer = self.servers.answer

        async def slow(request):
            if str(request.url).startswith(providers.NLM_DOWNLOAD):
                started.set()
                await until(go_on)
            return answer(request)

        self.servers.answer = slow
        manager.provider = provider_for("nlm")
        await click(manager.download_button)
        await self.wait(started.is_set)
        self.assertFalse(manager.delete_button.isEnabled())
        await click(manager.cancel_button)
        go_on.set()
        await self.wait(lambda: not manager.downloading)
        self.assertIn("stopped", manager.status.text())
        self.assertEqual(list(snomedctl.releases_dir().iterdir()), [])

    def test_quitting_during_a_download_keeps_nothing(self):
        """As `run_gui` does it: the window closes, then the loop runs on."""
        os.environ["UMLS_API_KEY"] = "secret"
        started = threading.Event()
        answer = self.servers.answer

        async def endless(request):
            if str(request.url).startswith(providers.NLM_DOWNLOAD):
                started.set()
                await asyncio.Event().wait()
            return answer(request)

        self.servers.answer = endless
        loop = qasync.QEventLoop(self.app, already_running=False)
        self.addCleanup(asyncio.set_event_loop, None)

        async def start():
            # Not `wait`: this loop runs the events of Qt itself
            await click(self.window.welcome.releases_button)
            manager = self.window.release_manager
            while manager.table.rowCount() != 2:
                await asyncio.sleep(0.005)
            await click(manager.download_button)
            await until(started)
            self.window.close()
            return manager

        with loop:
            manager = loop.run_until_complete(asyncio.wait_for(start(), 30))
            loop.run_until_complete(self.window.finish())
        self.assertFalse(manager.downloading)
        # A window left on screen would keep the program running
        self.assertFalse(manager.isVisible())
        self.assertEqual(list(snomedctl.releases_dir().iterdir()), [])

    @on_loop
    async def test_source_page_chooses_a_release(self):
        page = self.window.snomed
        options = page.release_options
        self.assertEqual(options.currentText(), "Newest downloaded (none yet)")
        # A missing release is asked about when a run is, not a problem
        self.assertEqual(page.problems(), [])
        rf.downloaded("20190731")
        rf.downloaded("20200101")
        self.window.load_pages()
        self.assertEqual(
            options.currentText(), "Newest downloaded (2020-01-01)"
        )
        options.setCurrentIndex(options.findText("2019-07-31"))
        self.assertEqual(PARAMS.snomed.rf2.release, 20190731)
        self.assertTrue(page.downloaded_radio.isChecked())
        self.assertFalse(page.folder_field.isEnabled())
        self.assertIn("release 2019-07-31", page.summary())

        await click(page.folder_radio)
        self.assertIsNone(PARAMS.snomed.rf2.release)
        self.assertFalse(page.downloaded_radio.isChecked())
        self.assertFalse(options.isEnabled())
        self.assertTrue(page.folder_field.isEnabled())
        self.assertEqual(len(page.problems()), 1)

        page.folder_input.setText(str(self.directory))
        self.assertEqual(PARAMS.snomed.rf2.filepath, str(self.directory))
        self.assertIn("not a complete Snapshot", page.problems()[0])
        snapshot = snomedctl.find("20200101").path
        page.folder_input.setText(str(snapshot))
        self.assertEqual(page.problems(), [])

        # Back to the release that was chosen before
        await click(page.downloaded_radio)
        self.assertEqual(PARAMS.snomed.rf2.release, 20190731)
        self.assertIsNone(PARAMS.snomed.rf2.filepath)

        PARAMS.snomed.rf2.release = 20180101
        self.window.load_pages()
        self.assertEqual(options.currentText(), "2018-01-01 (not downloaded)")

    @on_loop
    async def test_only_a_server_has_a_connection_test(self):
        page = self.window.snomed
        self.assertTrue(page.connection.isHidden())
        page.schema_options.setCurrentIndex(1)
        self.assertFalse(page.connection.isHidden())
        self.assertTrue(page.release_box.isHidden())

    @on_loop
    async def test_manager_asks_nlm_unless_told_otherwise(self):
        os.environ["MLDS_USERNAME"] = "user"
        os.environ["MLDS_PASSWORD"] = "password"
        manager = await self.open_manager()
        texts = [
            manager.source.itemText(i) for i in range(manager.source.count())
        ]
        self.assertEqual(texts, ["NLM", "MLDS"])
        self.assertEqual(manager.provider.name, "nlm")
        manager.source.setCurrentIndex(1)
        await asyncio.sleep(0)
        self.assertEqual(manager.provider.name, "mlds")
        await self.wait(lambda: manager.table.rowCount() == 2)

    @on_loop
    async def test_run_without_a_release_offers_to_download(self):
        self.window.review.show_state()
        self.window.review.run_button.setEnabled(True)
        with (
            mock.patch.object(self.window.review, "show_state"),
            mock.patch.object(self.window, "offer_download") as offer,
        ):
            await self.window.run_new()
            await self.wait(lambda: offer.called)
        self.assertEqual(offer.call_args.args[0].release, None)
        # No run was begun
        self.assertEqual(list(self.directory.glob("*/history.jsonl")), [])
        self.assertEqual(self.servers.requests, [])

    @on_loop
    async def test_offer_opens_the_manager(self):
        PARAMS.snomed.rf2.release = 20190731
        with self.answer(False):
            self.window.offer_download(missing_release())
        self.assertIsNone(self.window.release_manager)
        with self.answer(True):
            self.window.offer_download(missing_release())
        manager = self.window.release_manager
        self.addCleanup(manager.stop)
        await self.wait(lambda: manager.selected() == "20190731")
        self.assertFalse(manager.downloading)

    @on_loop
    async def test_run_screen_shows_the_release(self):
        run_dir = self.directory / "run"
        run_dir.mkdir()
        screen = self.window.run_screen
        self.assertTrue(screen.release_label.isHidden())

        history = History(str(run_dir / HISTORY_FILE))
        history.run_started(
            run="run",
            app_version="",
            snomed_release="2020-01-01",
            model="model",
            repeat_prompts=1,
            s1=None,
            editorial_guide_tag=None,
            prompts=None,
            input_file="",
            config=PARAMS.model_dump(),
        )
        screen.open_view(str(run_dir))
        self.assertFalse(screen.release_label.isHidden())
        self.assertEqual(
            screen.release_label.text(), "SNOMED CT release: 2020-01-01"
        )


if __name__ == "__main__":
    unittest.main()
