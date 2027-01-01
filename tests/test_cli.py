"""The command line, and headless runs against a fake LLM server."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import yaml

from bouzyges.cli import main
from bouzyges.export import export, statistics
from bouzyges.history import RunHistory, reject_terms
from bouzyges.history.lines import read_lines
from bouzyges.parameters import PARAMS, OutputParameters
from bouzyges.utils.logger import LOGGER
from tests import rf2_fixture as fx
from tests.env_support import VARIABLES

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
PARAMS_WRITE: dict = {}


class FakeLLM(BaseHTTPRequestHandler):
    """Turns down all it can, as an OpenAI-compatible server."""

    keys: list[str] = []
    status = 200
    models_status = 200
    models_body: str | None = None  # Instead of the list of models
    report_usage = True
    error_code: str | None = None  # Of a refused completion
    revoke = False  # The key stops working after the first completion
    unload = False  # The model is replaced after the first completion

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
        if response_format := json.loads(request).get("response_format"):
            schema = response_format["json_schema"]["schema"]
            offered = schema["properties"]["answer"]["enum"]
            value = next(
                (w for w in ("False", "None") if w in offered), "Sign (thing)"
            )
            answer = json.dumps({"reasoning": "No.", "answer": value})
        else:
            answer = next(
                (w for w in ("[NAY]", "[NONE]") if w in request),
                "[Sign (thing)]",
            )
        status = 400 if "Broken" in request else self.status
        if self.revoke:
            type(self).models_status = 401
        if self.unload:
            other = {"object": "list", "data": [{"id": "other-model"}]}
            type(self).models_body = json.dumps(other)
            status = 404
        usage = {
            "prompt_tokens": 1,
            "completion_tokens": 1,
            "total_tokens": 2,
        }
        if self.error_code:
            self.reply(429, {"error": {"code": self.error_code}})
            return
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
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def reply(self, status: int, answer: dict) -> None:
        body = json.dumps(answer).encode()
        self.send_response(status)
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
            if not k.startswith(("OPENAI_", "AZURE_")) and k not in VARIABLES
        }
        # The directories of the user are temporary ones
        home = str(self.directory / "home")
        environment = {
            k: v for k, v in environment.items() if not k.startswith("XDG_")
        }
        environment |= {"PYTHONPATH": str(ROOT_DIR), "HOME": home} | env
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

    def test_resume_takes_no_config(self):
        self.assert_fails(
            2, "not allowed with", "--resume", "x", "--config", "run.yaml"
        )

    def test_nothing_to_resume(self):
        self.assert_fails(
            2, "Can not resume", "--headless", "--resume", "absent"
        )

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
        self.write("broken.yaml", "llm: [\n")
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
        FakeLLM.error_code = None
        FakeLLM.revoke = False
        FakeLLM.unload = False
        FakeLLM.models_body = None

        self.write(
            "terms.tsv", '"code"\t"term"\t"vocab"\n"1"\t"Sore bellows"\t"x"\n'
        )
        self.config = {
            "snomed": {
                "api_schema": "rf2",
                "rf2": {"filepath": str(fx.write_release(self.directory))},
            },
            "llm": {
                "openai_endpoint": (
                    f"http://127.0.0.1:{server.server_address[1]}/v1"
                ),
                "repeat_prompts": 1,
            },
            "eg": {"enabled": False},
            # On by default, and needs a server and a key of its own
            "s1": {"enabled": False},
            "run": {"cache_db": None},
            "out_dir": ".",
            # To see the progress, which is below the default level
            "log": {"logging_level": 20},
            "read": {"file": "terms.tsv"},
        }

    def headless(self, *args: str, **env: str) -> subprocess.CompletedProcess:
        self.write("run.yaml", yaml.safe_dump(self.config))
        return self.run_cli("--headless", "--config", "run.yaml", *args, **env)

    def logs(self) -> list[Path]:
        return list(self.directory.glob("*/bouzyges-*.log"))

    def in_run_directory(self, name: str) -> Path:
        [path] = self.directory.glob(f"*/{name}")
        return path

    def test_run(self):
        self.config["env_files"] = [
            self.write("keys.env", "OPENAI_API_KEY=from-listed-file\n")
        ]
        # Not read unless listed
        self.write(".env", "OPENAI_API_KEY=from-default-file\n")
        result = self.headless()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("QT: []", result.stderr)
        self.assertIn("Run: 1/1", result.stderr)
        self.assertIn(
            "Sore bellows", self.in_run_directory("output.json").read_text()
        )
        self.assertEqual(set(FakeLLM.keys), {"Bearer from-listed-file"})
        [log] = self.logs()
        self.assertIn("Run: 1/1", log.read_text())
        self.assertEqual(
            log.parent, self.in_run_directory("output.json").parent
        )

        lines = self.in_run_directory("history.jsonl").read_text().splitlines()
        events = [json.loads(line) for line in lines]
        header = events[0]
        self.assertEqual(header["model"], header["config"]["llm"]["model_id"])
        self.assertIn("supertype", header["prompts"]["templates"])
        self.assertIn("snomed_release", header)
        self.assertEqual(events[-1]["event"], "done")
        self.assertIn("decision", [e["event"] for e in events])
        self.assertNotIn("from-listed-file", "".join(lines))
        self.assertNotIn("llm_response", [e["event"] for e in events])

        # The next run writes to a directory of its own
        self.assertEqual(self.headless().returncode, 0)
        self.assertEqual(len(self.logs()), 2)
        self.assertEqual(len({log.parent for log in self.logs()}), 2)

    def test_llm_detail_of_cached_and_new_answers(self):
        self.config["run"]["cache_db"] = "cache.db"
        self.config["history"] = {"llm_detail": True}
        runs = []
        for _ in range(2):
            result = self.headless(OPENAI_API_KEY="key")
            self.assertEqual(result.returncode, 0, result.stderr)
            [path] = [
                p
                for p in self.directory.glob("*/history.jsonl")
                if p not in [seen for seen, _ in runs]
            ]
            events = map(json.loads, path.read_text().splitlines())
            runs.append((path, list(events)))

        for (_, events), cached in zip(runs, (False, True)):
            answers = [e for e in events if e["event"] == "llm_response"]
            self.assertEqual({e["cached"] for e in answers}, {cached})
            self.assertTrue(all(e["job"] and e["messages"] for e in answers))
            self.assertIn("llm_vote", [e["event"] for e in events])

    def test_env_files_and_their_overrides(self):
        self.write("listed.env", "OPENAI_API_KEY=from-listed-file\n")
        self.write("other.env", "OPENAI_API_KEY=from-other-file\n")
        self.config["env_files"] = ["listed.env"]
        self.config["log"] = {"log_to_file": False}
        # A listed file wins over the shell, and --env over both
        for args, key in (
            ((), "from-listed-file"),
            (("--env", "other.env"), "from-other-file"),
        ):
            FakeLLM.keys.clear()
            result = self.headless(*args, OPENAI_API_KEY="shell")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(set(FakeLLM.keys), {f"Bearer {key}"})
        self.assertIn("env_files[0] is a relative path", result.stderr)
        self.assertEqual(self.logs(), [])

    def test_missing_listed_env_file(self):
        self.config["env_files"] = ["absent.env"]
        result = self.headless(OPENAI_API_KEY="key")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("No such environment file", result.stderr)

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

    def test_repeated_code_fails_before_any_request(self):
        self.write(
            "terms.tsv",
            "code\tterm\tvocab\n1\tSore bellows\tx\n1\tBroken wing\tx\n",
        )
        result = self.headless(OPENAI_API_KEY="key")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("vocab 'x' code '1'", result.stderr)
        # Not even the model list was asked for
        self.assertEqual(FakeLLM.keys, [])

    def assert_fails_fast(self, message: str) -> None:
        start = time.monotonic()
        result = self.headless(OPENAI_API_KEY="key")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn(message, result.stderr)
        self.assertLess(time.monotonic() - start, 30)
        self.assertNotIn("Run: ", result.stderr)

    def test_unreachable_llm(self):
        self.config["llm"]["openai_endpoint"] = "http://127.0.0.1:1/v1"
        self.assert_fails_fast("API is not available")

    def test_bad_credentials(self):
        FakeLLM.models_status = 401
        self.assert_fails_fast("API is not available")
        self.assertEqual(FakeLLM.keys, [])

    def test_unreachable_snomed_server(self):
        for schema in ("snowstorm", "hermes"):
            with self.subTest(schema=schema):
                self.config["snomed"]["api_schema"] = schema
                self.config["snomed"]["url"] = "http://127.0.0.1:1/"
                self.assert_fails_fast("Could not connect to SNOMED CT server")

    def test_failed_run(self):
        FakeLLM.status = 400  # not retried
        result = self.headless(OPENAI_API_KEY="key")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("The run failed", result.stderr)
        output = json.loads(self.in_run_directory("output.json").read_text())
        self.assertEqual(output["items"], [])
        [failed] = output["failed"]
        self.assertEqual(failed["term"], "Sore bellows")
        self.assertEqual(failed["metadata"], {"code": "1", "vocab": "x"})
        self.assertIn("Error code: 400", failed["error"])

    def write_terms(self, *terms: str) -> None:
        rows = "".join(f'"{i}"\t"{t}"\t"x"\n' for i, t in enumerate(terms))
        self.write("terms.tsv", '"code"\t"term"\t"vocab"\n' + rows)
        self.config["run"]["max_concurrent_workers"] = 1

    def test_failed_term_does_not_stop_the_run(self):
        self.write_terms("Broken wing", "Sore bellows", "Sore wing")
        for format_ in ("JSON", "SCG", "CRS"):
            with self.subTest(format=format_):
                self.config["format"] = format_
                result = self.headless(OPENAI_API_KEY="key")
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn("1 of 3 terms failed", result.stderr)
                self.assertIn("Run: 3/3", result.stderr)
                name = "output.json" if format_ == "JSON" else "output.csv"
                # The two table formats share a name: take the newest run
                paths = self.directory.glob(f"*/{name}")
                newest = max(paths, key=lambda path: path.stat().st_mtime_ns)
                output = newest.read_text()
                if format_ == "JSON":
                    data = json.loads(output)
                    self.assertEqual(
                        [i["term"] for i in data["items"]],
                        ["Sore bellows", "Sore wing"],
                    )
                    [failed] = data["failed"]
                    self.assertEqual(failed["term"], "Broken wing")
                else:
                    self.assertNotIn("Broken", output)
                    table = newest.with_name("output.failed.csv")
                    header, failed = table.read_text().splitlines()
                    self.assertEqual(header, "vocab\tcode\tterm\terror")
                    self.assertTrue(failed.startswith("x\t0\tBroken wing\t"))

    def run_nine_failing_terms(self) -> subprocess.CompletedProcess:
        self.write_terms(*(f"Sore wing {i}" for i in range(9)))
        result = self.headless(OPENAI_API_KEY="key")
        self.assertEqual(result.returncode, 1, result.stderr)
        return result

    def failed_terms(self) -> list:
        path = str(self.in_run_directory("history.jsonl"))
        return [t for t in RunHistory.load(path).terms.values() if t.failed]

    def test_run_stops_if_the_server_check_fails_too(self):
        FakeLLM.status, FakeLLM.revoke = 403, True
        result = self.run_nine_failing_terms()
        self.assertIn("Run aborted: 5 terms in a row", result.stderr)
        self.assertIn("(4 terms were not processed)", result.stderr)
        self.assertEqual(len(self.failed_terms()), 5)
        # With predicates pending, there is no output file
        self.assertEqual(list(self.directory.glob("*/output.json")), [])

    def test_run_goes_on_while_the_server_check_passes(self):
        FakeLLM.status = 403
        result = self.run_nine_failing_terms()
        self.assertNotIn("Run aborted", result.stderr)
        self.assertEqual(len(self.failed_terms()), 9)

    def test_wrong_model_name(self):
        self.config["llm"]["model_id"] = "no-such-model"
        self.assert_fails_fast("does not offer the model 'no-such-model'")
        self.assertEqual(FakeLLM.keys, [])

    def test_run_stops_when_the_model_disappears(self):
        FakeLLM.unload = True
        result = self.run_nine_failing_terms()
        self.assertIn("Run aborted: PrompterError", result.stderr)
        self.assertLess(len(self.failed_terms()), 9)

    def test_run_stops_when_completions_find_no_model(self):
        # Listed all the same, as deployments and empty lists can not tell
        FakeLLM.status = 404
        result = self.run_nine_failing_terms()
        self.assertIn("Run aborted: PrompterError", result.stderr)
        self.assertLess(len(self.failed_terms()), 9)

    def test_run_stops_when_out_of_quota(self):
        # No server check would show it
        FakeLLM.error_code = "insufficient_quota"
        result = self.run_nine_failing_terms()
        self.assertIn("Run aborted: PrompterError", result.stderr)
        self.assertLess(len(self.failed_terms()), 9)

    def test_run_stops_at_once_on_a_rejected_key(self):
        FakeLLM.status = 401
        result = self.run_nine_failing_terms()
        self.assertIn("Run aborted: PrompterError", result.stderr)
        self.assertLess(len(self.failed_terms()), 9)

    def test_rejected_terms_do_not_stop_the_run(self):
        self.write_terms(*(f"Broken wing {i}" for i in range(9)))
        result = self.headless(OPENAI_API_KEY="key")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertNotIn("Run aborted", result.stderr)
        self.assertIn("9 of 9 terms failed", result.stderr)

    def test_resume(self):
        self.write_terms("Broken wing", "Sore bellows")
        result = self.headless(OPENAI_API_KEY="key")
        self.assertEqual(result.returncode, 1, result.stderr)
        history = self.in_run_directory("history.jsonl")
        run_dir = history.parent

        FakeLLM.keys.clear()
        result = self.run_cli(
            "--headless", "--resume", str(run_dir), OPENAI_API_KEY="other"
        )
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("Run: 2/2", result.stderr)
        self.assertEqual(set(FakeLLM.keys), {"Bearer other"})
        # Still the only run directory, with each term listed once
        output = json.loads(self.in_run_directory("output.json").read_text())
        self.assertEqual([i["term"] for i in output["items"]], ["Sore bellows"])
        self.assertEqual([f["term"] for f in output["failed"]], ["Broken wing"])

        # Nor is a history of another schema version
        lines = history.read_text().splitlines()
        old = json.loads(lines[0]) | {"format": 0}
        history.write_text("\n".join([json.dumps(old), *lines[1:], ""]))
        result = self.run_cli(
            "--headless", "--resume", str(run_dir), OPENAI_API_KEY="key"
        )
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("schema version 0,", result.stderr)
        history.write_text("\n".join([*lines, ""]))

        # A run of another SNOMED release is not resumed
        lines = history.read_text().splitlines()
        header = json.loads(lines[0]) | {"snomed_release": "2000-01-31"}
        history.write_text("\n".join([json.dumps(header), *lines[1:], ""]))
        result = self.run_cli(
            "--headless", "--resume", str(run_dir), OPENAI_API_KEY="key"
        )
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("Start a new run instead", result.stderr)

    @unittest.skipUnless(sys.platform == "linux", "moves the cache by XDG")
    def test_release_is_needed_and_never_downloaded(self):
        cache = self.directory / "cache"
        release = cache / "Bouzyges" / "rf2_releases" / "20200101"
        snapshot = Path(self.config["snomed"].pop("rf2")["filepath"])
        environment = {
            "OPENAI_API_KEY": "key",
            "XDG_CACHE_HOME": str(cache),
            # Would be used by anything that tried to download
            "UMLS_API_KEY": "unused",
        }

        result = self.headless(**environment)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("`snomedctl download`", result.stdout + result.stderr)
        self.assertEqual(self.logs(), [])

        release.parent.mkdir(parents=True)
        snapshot.rename(release)
        self.write_terms("Broken wing", "Sore bellows")
        result = self.headless(**environment)
        self.assertEqual(result.returncode, 1, result.stderr)
        run_dir = self.in_run_directory("history.jsonl").parent

        # Resuming asks for the release of the run, not for the newest one
        release.rename(release.with_name("20210101"))
        result = self.run_cli(
            "--headless", "--resume", str(run_dir), **environment
        )
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn(
            "`snomedctl download 20200101`", result.stdout + result.stderr
        )

    def test_rejected_term_replaces_its_result(self):
        self.write_terms("Sore bellows", "Sore wing")
        for format_ in ("JSON", "SCG", "CRS"):
            with self.subTest(format=format_):
                self.config["format"] = format_
                result = self.headless(OPENAI_API_KEY="key")
                self.assertEqual(result.returncode, 0, result.stderr)
                name = "output.json" if format_ == "JSON" else "output.csv"
                paths = self.directory.glob(f"*/{name}")
                output = max(paths, key=lambda path: path.stat().st_mtime_ns)
                run_dir = output.parent
                history = run_dir / "history.jsonl"
                written = output.read_text()

                # What can be exported is what the run wrote
                events = read_lines(str(history))
                exported = export(
                    RunHistory.load(str(history)),
                    format_,
                    OutputParameters(**PARAMS_WRITE),
                )
                self.assertEqual(exported.main, written)

                [job] = [
                    e["job"]
                    for e in events
                    if e["event"] == "job" and e["term"] == "Sore wing"
                ]
                reject_terms(str(history), {job})
                self.assertEqual(output.read_text(), written)
                self.assertEqual(
                    [
                        e["event"]
                        for e in read_lines(str(history))
                        if e.get("job") == job
                    ],
                    ["job", "failed"],
                )

                result = self.run_cli(
                    "--headless", "--resume", str(run_dir), OPENAI_API_KEY="key"
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                # Once, not beside the rejected one
                self.assertEqual(
                    output.read_text().count("\n"), written.count("\n")
                )
                if format_ != "CRS":
                    self.assertEqual(output.read_text().count("Sore wing"), 1)

                # Nothing is left to do, and no server is asked
                completed = output.read_text()
                output.unlink()
                FakeLLM.keys.clear()
                result = self.run_cli("--headless", "--resume", str(run_dir))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(output.read_text(), completed)
                self.assertEqual(FakeLLM.keys, [])
                shutil.rmtree(run_dir)

    def test_default_system_one_needs_its_key(self):
        del self.config["s1"]
        result = self.headless(OPENAI_API_KEY="key")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn(
            "Can not use System One without S1_API_KEY", result.stderr
        )
        self.assertEqual(list(self.directory.glob("*/output.json")), [])

    def test_history_only_writes_no_output(self):
        self.write_terms("Sore wing")
        self.config["format"] = "history_only"
        result = self.headless(OPENAI_API_KEY="key")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(list(self.directory.glob("*/output.json")), [])
        path = str(self.in_run_directory("history.jsonl"))
        self.assertIn("usage", {e["event"] for e in read_lines(path)})
        recorded = RunHistory.load(path)
        figures = statistics(recorded)
        self.assertGreater(sum(row[2] for row in figures.usage), 0)
        exported = export(recorded, "JSON", OutputParameters(**PARAMS_WRITE))
        self.assertIn("Sore wing", exported.main)

    def test_unwritable_output_stops_the_run(self):
        self.write_terms("Sore bellows", "Sore wing")
        # A CSV table that is not quoted can not hold its separator
        self.write(
            "terms.tsv", '"code"\t"term"\t"vocab"\n1\t"Sore wing"\ta,b\n'
        )
        self.config["format"] = "CRS"
        self.config["write"] = {"sep": ",", "quoting": 3}
        result = self.headless(OPENAI_API_KEY="key")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("Could not write the output file", result.stderr)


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
        run_gui.assert_called_once_with(
            welcome=False,
            resume=None,
            config=str(self.directory / "run.yaml"),
        )

        window = BouzygesWindow(loop=None)
        self.addCleanup(window.deleteLater)
        self.addCleanup(LOGGER.removeHandler, window.log_display)
        self.assertEqual(window.output.dir_input.text(), "results")
        self.assertEqual(window.inputs.file_input.text(), "terms.tsv")
