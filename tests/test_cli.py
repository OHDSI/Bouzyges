"""The command line, and headless runs against a fake LLM server."""

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.util import find_spec
from pathlib import Path
from unittest import mock

import yaml

from bouzyges.cli import main
from bouzyges.parameters import PARAMS
from bouzyges.utils.logger import LOGGER
from tests import rf2_fixture as fx

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PyQt6 import QtWidgets

    from bouzyges.gui import BouzygesWindow
except ImportError:  # pragma: no cover
    QtWidgets = None

# Runs the CLI, then reports the Qt modules it has imported
PROBE = """
import atexit, sys
atexit.register(lambda: print(
    "QT:", sorted(m for m in sys.modules if m.startswith(("PyQt", "qasync"))),
    file=sys.stderr,
))
from bouzyges.cli import main
main(sys.argv[1:])
"""
ROOT_DIR = Path(__file__).resolve().parent.parent


class FakeLLM(BaseHTTPRequestHandler):
    """Turns down all it can, as an OpenAI-compatible server."""

    keys: list[str] = []
    status = 200
    models_status = 200
    models_body: str | None = None  # Instead of the list of models
    report_usage = True

    def do_GET(self):
        model = {"id": "gpt-4o-mini", "object": "model"}
        body = self.models_body or json.dumps(
            {"object": "list", "data": [model]}
        )
        body = body.encode()
        self.send_response(self.models_status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers["Content-Length"])
        request = self.rfile.read(length).decode()
        self.keys.append(self.headers["Authorization"])
        # The supertype question has no way out, so name the finding one
        answer = next(
            (w for w in ("[NAY]", "[NONE]") if w in request), "[Sign]"
        )
        usage = {
            "prompt_tokens": 1,
            "completion_tokens": 1,
            "total_tokens": 2,
        }
        body = json.dumps(
            {
                "id": "1",
                "object": "chat.completion",
                "created": 0,
                "model": "fake",
                **({"usage": usage} if self.report_usage else {}),
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": answer},
                    }
                ],
            }
        ).encode()
        self.send_response(self.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass


class CliTestCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def run_cli(self, *args: str, **env: str) -> subprocess.CompletedProcess:
        environment = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("OPENAI_", "AZURE_"))
        }
        environment |= {"PYTHONPATH": str(ROOT_DIR)} | env
        return subprocess.run(
            [sys.executable, "-c", PROBE, *args],
            cwd=self.directory,
            env=environment,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def write(self, name: str, text: str) -> str:
        (self.directory / name).write_text(text, encoding="utf-8")
        return name


class UsageTest(CliTestCase):
    def assert_fails(self, code: int, message: str, *args: str) -> None:
        result = self.run_cli(*args)
        self.assertEqual(result.returncode, code, result.stderr)
        self.assertIn(message, result.stderr)

    def test_gui_without_qt(self):
        # A module set to None fails to import, as an absent one does
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; sys.modules['qasync'] = None\n"
                "from bouzyges.cli import main; main([])",
            ],
            cwd=self.directory,
            env=os.environ | {"PYTHONPATH": str(ROOT_DIR)},
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn('Install the "gui" dependency group', result.stderr)

    def test_headless_needs_a_config(self):
        self.assert_fails(2, "--headless requires --config", "--headless")

    def test_missing_env_file(self):
        self.write("run.yaml", "")
        self.assert_fails(
            2,
            "No such environment file",
            "--headless",
            "--config",
            "run.yaml",
            "--env",
            "absent.env",
        )

    def test_invalid_config(self):
        self.write("typo.yaml", "apy: {}\n")
        self.write("broken.yaml", "api: [\n")
        for name in ("typo.yaml", "broken.yaml", "absent.yaml"):
            for mode in ((), ("--headless",)):
                with self.subTest(name=name, mode=mode):
                    self.assert_fails(
                        2,
                        f"Invalid configuration {name}",
                        *mode,
                        "--config",
                        name,
                    )


@unittest.skipUnless(find_spec("rustworkx"), "rustworkx is not installed")
class HeadlessRunTest(CliTestCase):
    def setUp(self):
        super().setUp()
        server = ThreadingHTTPServer(("127.0.0.1", 0), FakeLLM)
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        FakeLLM.keys = []
        FakeLLM.status = 200
        FakeLLM.models_status = 200
        FakeLLM.report_usage = True
        FakeLLM.models_body = None

        self.write(
            "terms.tsv", '"code"\t"term"\t"vocab"\n"1"\t"Sore bellows"\t"x"\n'
        )
        self.config = {
            "api": {
                "snomed_api_schema": "rf2",
                "snomed_url": str(fx.write_release(self.directory)),
                "openai_endpoint": (
                    f"http://127.0.0.1:{server.server_address[1]}/v1"
                ),
                "cache_db": None,
                "editorial_guide": False,
                "repeat_prompts": 1,
            },
            "read": {"file": "terms.tsv"},
            "write": {"file": "out.json"},
        }

    def headless(self, *args: str, **env: str) -> subprocess.CompletedProcess:
        self.write("run.yaml", yaml.safe_dump(self.config))
        return self.run_cli("--headless", "--config", "run.yaml", *args, **env)

    def logs(self) -> list[Path]:
        return list(self.directory.glob("bouzyges-*.log"))

    def test_run(self):
        self.write(".env", "OPENAI_API_KEY=from-default-file\n")
        result = self.headless()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("QT: []", result.stderr)
        self.assertIn("Run: 1/1", result.stderr)
        self.assertIn("Sore bellows", (self.directory / "out.json").read_text())
        self.assertEqual(set(FakeLLM.keys), {"Bearer from-default-file"})
        [log] = self.logs()
        self.assertIn("Run: 1/1", log.read_text())

    def test_env_file_replaces_the_default_one(self):
        self.write(".env", "OPENAI_API_KEY=from-default-file\n")
        self.write("other.env", "OPENAI_API_KEY=from-other-file\n")
        self.config["log"] = {"log_to_file": False}
        result = self.headless("--env", "other.env")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(set(FakeLLM.keys), {"Bearer from-other-file"})
        self.assertEqual(self.logs(), [])

        FakeLLM.keys.clear()
        result = self.headless("--env", "other.env", OPENAI_API_KEY="shell")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(set(FakeLLM.keys), {"Bearer shell"})

    def test_server_that_reports_no_usage(self):
        # Not every OpenAI-compatible server does
        FakeLLM.report_usage = False
        result = self.headless(OPENAI_API_KEY="key")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_failed_preparation(self):
        self.config["read"]["file"] = "absent.tsv"
        result = self.headless(OPENAI_API_KEY="key")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("Could not complete the run", self.logs()[0].read_text())

    def assert_fails_fast(self, message: str) -> None:
        start = time.monotonic()
        result = self.headless(OPENAI_API_KEY="key")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn(message, result.stderr)
        self.assertLess(time.monotonic() - start, 30)
        self.assertNotIn("Run: ", result.stderr)

    def test_unreachable_llm(self):
        self.config["api"]["openai_endpoint"] = "http://127.0.0.1:1/v1"
        self.assert_fails_fast("API is not available")

    def test_bad_credentials(self):
        FakeLLM.models_status = 401
        self.assert_fails_fast("API is not available")
        self.assertEqual(FakeLLM.keys, [])

    def test_unreachable_snomed_server(self):
        for schema in ("snowstorm", "hermes"):
            with self.subTest(schema=schema):
                self.config["api"]["snomed_api_schema"] = schema
                self.config["api"]["snomed_url"] = "http://127.0.0.1:1/"
                self.assert_fails_fast("Could not connect to SNOMED server")

    def test_failed_run(self):
        FakeLLM.status = 400  # not retried
        result = self.headless(OPENAI_API_KEY="key")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("The run failed", result.stderr)

    def test_wrong_model_name(self):
        self.config["api"]["llm_model_id"] = "no-such-model"
        self.assert_fails_fast("does not offer the model 'no-such-model'")
        self.assertEqual(FakeLLM.keys, [])


@unittest.skipIf(QtWidgets is None, "PyQt6 is not installed")
class GuiConfigTest(CliTestCase):
    def test_config_fills_in_the_window(self):
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        self.addCleanup(app.processEvents)
        saved = PARAMS.model_dump()
        self.addCleanup(PARAMS.update, saved)
        self.write("run.yaml", "out_dir: results\nread:\n  file: terms.tsv\n")

        with mock.patch("bouzyges.gui.app.run_gui") as run_gui:
            main(["--config", str(self.directory / "run.yaml")])
        run_gui.assert_called_once_with()

        window = BouzygesWindow(loop=None)
        self.addCleanup(window.deleteLater)
        self.addCleanup(LOGGER.removeHandler, window.log_display)
        self.assertEqual(window.output_dir.text(), "results")
        self.assertEqual(window.input_file.text(), "terms.tsv")
