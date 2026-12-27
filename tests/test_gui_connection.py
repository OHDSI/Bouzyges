""" "Test connection" on a running event loop, against local stand-ins."""

import asyncio
import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from gui_support import WindowTest

from bouzyges.parameters import PARAMS
from bouzyges.snomed import SnowstormAPI

try:
    import qasync

    from bouzyges.gui import connection
except ImportError:  # pragma: no cover
    qasync = None


class ModelList(BaseHTTPRequestHandler):
    """The model list of an OpenAI-compatible server."""

    def do_GET(self):
        body = json.dumps(
            {
                "object": "list",
                "data": [
                    {
                        "id": "local-model",
                        "object": "model",
                        "created": 0,
                        "owned_by": "test",
                    }
                ],
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class ModelTest(WindowTest):
    def setUp(self):
        super().setUp()
        server = ThreadingHTTPServer(("127.0.0.1", 0), ModelList)
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        os.environ["OPENAI_API_KEY"] = "key"
        os.environ["NO_PROXY"] = "127.0.0.1"
        self.window = self.open_window()
        model = self.window.model
        model.endpoints["openai"].setText(
            f"http://127.0.0.1:{server.server_address[1]}/v1"
        )
        model.model_input.setText("local-model")
        self.test = model.connection

    def test_answer_on_a_running_loop(self):
        asyncio.run(self.test.run())
        self.assertIn("lists the model local-model", self.test.status.text())
        self.assertTrue(self.test.button.isEnabled())

    def test_answer_on_the_loop_of_the_window(self):
        loop = qasync.QEventLoop(self.app, already_running=False)
        self.addCleanup(asyncio.set_event_loop, None)
        with loop:
            loop.run_until_complete(self.test.run())
        self.assertIn("lists the model local-model", self.test.status.text())

    def test_unlisted_model(self):
        self.window.model.model_input.setText("other-model")
        asyncio.run(self.test.run())
        self.assertIn("Connection failed", self.test.status.text())
        self.assertIn("other-model", self.test.status.text())

    def test_testing_does_not_create_the_prompt_cache(self):
        PARAMS.api.cache_db = str(self.directory / "cache.db")
        asyncio.run(self.test.run())
        self.assertFalse((self.directory / "cache.db").exists())

    def test_missing_key(self):
        del os.environ["OPENAI_API_KEY"]
        asyncio.run(self.test.run())
        self.assertIn("OPENAI_API_KEY", self.test.status.text())


class AzureTest(WindowTest):
    def setUp(self):
        super().setUp()
        self.window = self.open_window()
        model = self.window.model
        model.prompter_options.setCurrentIndex(1)
        model.model_input.setText("my-deployment")
        self.test = model.connection

    def run_test(self, **ping) -> str:
        with mock.patch.object(connection, "OpenAIAzurePrompter") as prompter:
            prompter.return_value._ping = mock.AsyncMock(**ping)
            # The list holds base models only, which `ping` would refuse
            prompter.return_value.ping.return_value = False
            asyncio.run(self.test.run())
        return self.test.status.text()

    def test_unlisted_deployment_is_not_a_failure(self):
        status = self.run_test(return_value=mock.Mock(data=[]))
        self.assertIn("The connection works", status)
        self.assertIn("deployment name my-deployment was not verified", status)

    def test_refused_connection(self):
        status = self.run_test(side_effect=ValueError("key refused"))
        self.assertEqual(status, "Connection failed: key refused")

    def test_reply_of_another_shape(self):
        status = self.run_test(return_value="<html></html>")
        self.assertIn("did not list its models", status)

    def test_wording_follows_the_prompter(self):
        model = self.window.model
        self.assertEqual(model.model_box.label.text(), "Deployment name")
        self.assertTrue(model.model_note.isVisibleTo(model))
        self.assertIn("deployment my-deployment", model.summary())
        model.prompter_options.setCurrentIndex(0)
        self.assertEqual(model.model_box.label.text(), "Model ID")
        self.assertFalse(model.model_note.isVisibleTo(model))
        self.assertIn("model my-deployment", model.summary())


class GuideTest(WindowTest):
    def setUp(self):
        super().setUp()
        self.window = self.open_window()
        self.test = self.window.guide.connection

    def run_test(self, **listing) -> str:
        with mock.patch.object(connection, "list_editions", **listing):
            asyncio.run(self.test.run())
        return self.test.status.text()

    def test_editions_are_counted(self):
        tags = {"2026-11-01", "2026-12-01", "draft"}
        status = self.run_test(new=mock.AsyncMock(return_value=tags))
        self.assertIn("2 editions, the newest is 2026-12-01", status)

    def test_missing_tag(self):
        self.window.guide.tag_input.setText("2020-01-01")
        status = self.run_test(new=mock.AsyncMock(return_value={"2026-12-01"}))
        self.assertIn("has no tag 2020-01-01", status)

    def test_off_with_the_definitions(self):
        self.window.guide.enabled.setChecked(False)
        self.assertFalse(self.test.isEnabled())


class SnomedTest(WindowTest):
    def setUp(self):
        super().setUp()
        self.window = self.open_window()
        self.test = self.window.snomed.connection

    def run_test(self, ping, during=None) -> None:
        async def scenario():
            with mock.patch.object(SnowstormAPI, "ping", ping):
                running = asyncio.create_task(self.test.run())
                if during:
                    await asyncio.sleep(0.05)
                    during()
                await asyncio.wait_for(running, 5)

        asyncio.run(scenario())

    @staticmethod
    async def hang(api):
        await asyncio.Event().wait()

    def test_answer(self):
        self.run_test(mock.AsyncMock(return_value=True))
        self.assertIn("Snowstorm answered", self.test.status.text())

    def test_failure(self):
        self.run_test(mock.AsyncMock(side_effect=ValueError("bad reply")))
        self.assertEqual(
            self.test.status.text(), "Connection failed: bad reply"
        )

    def test_silent_server_times_out(self):
        self.test.timeout = lambda: 0.05
        self.run_test(self.hang)
        self.assertIn("No answer within 0.05 s", self.test.status.text())

    def test_cancel(self):
        def cancel():
            self.assertFalse(self.test.button.isEnabled())
            self.test.cancel()

        self.run_test(self.hang, cancel)
        self.assertEqual(self.test.status.text(), "Cancelled.")
        self.assertTrue(self.test.button.isEnabled())

    def test_changing_a_setting_abandons_the_test(self):
        url = self.window.snomed.url_input
        self.run_test(self.hang, lambda: url.setText("http://other:1/"))
        self.assertEqual(self.test.status.text(), "")
        self.assertTrue(self.test.button.isEnabled())


if __name__ == "__main__":
    unittest.main()
