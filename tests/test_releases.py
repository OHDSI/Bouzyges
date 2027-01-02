"""Downloading and keeping releases, against invented providers."""

import asyncio
import base64
import contextlib
import io
import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import httpx2
from env_support import isolate_environment

from bouzyges import snomedctl
from bouzyges.snomedctl import (
    ReleaseError,
    ReleaseNotAvailable,
    athena,
    cli,
    providers,
)
from bouzyges.snomedctl.providers import MLDS, NLM, provider_for
from bouzyges.snomed import RF2API
from bouzyges.utils.constants import rf2_files
from bouzyges.utils.logger import LOGGER

from tests import release_fixture as rf

KEY = "very-secret-key"
PASSWORD = "very-secret-password"


def download(*args, **kwargs):
    return asyncio.run(providers.download(*args, **kwargs))


def fetch(provider, release, file):
    return asyncio.run(provider.fetch(release, file, lambda *_: None))


class ReleaseCase(unittest.TestCase):
    def setUp(self) -> None:
        isolate_environment(self)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.servers = rf.FakeServers(
            {
                "20200101": rf.archive(self.directory, "20200101"),
                "20190731": rf.archive(self.directory, "20190731"),
            }
        )

    def mlds(self) -> MLDS:
        os.environ["MLDS_USERNAME"] = "user"
        os.environ["MLDS_PASSWORD"] = PASSWORD
        return MLDS(self.servers.client())

    def nlm(self) -> NLM:
        os.environ["UMLS_API_KEY"] = KEY
        return NLM(self.servers.client())

    def assert_nothing_kept(self) -> None:
        directory = snomedctl.releases_dir()
        left = list(directory.iterdir()) if directory.is_dir() else []
        self.assertEqual(left, [])


class TestDownload(ReleaseCase):
    def test_latest_keeps_only_what_the_loader_reads(self):
        for provider in (self.mlds(), self.nlm()):
            with self.subTest(provider=provider.name):
                entry = download(provider)
                self.assertEqual(entry.release, "20200101")
                kept = sorted(
                    f.relative_to(entry.path).parts[:-1]
                    for f in entry.path.rglob("*")
                    if f.is_file()
                )
                self.assertEqual(len(kept), len(rf2_files.ALL))
                for pattern in rf2_files.ALL:
                    self.assertEqual(len(list(entry.path.glob(pattern))), 1)
                self.assertEqual(
                    [p.name for p in snomedctl.releases_dir().iterdir()],
                    ["20200101"],
                )
                snomedctl.delete("20200101")
                self.assert_nothing_kept()

    def test_older_release_and_credentials(self):
        download(self.mlds(), "20190731")
        self.assertEqual([r.release for r in snomedctl.cached()], ["20190731"])
        self.assertGreater(snomedctl.cached()[0].size, 0)
        sent = self.servers.requests[-1].headers["Authorization"]
        self.assertEqual(
            base64.b64decode(sent.split()[1]).decode(), f"user:{PASSWORD}"
        )
        # The list is public
        self.assertNotIn("Authorization", self.servers.requests[0].headers)

    def test_newest_cached_is_found(self):
        with self.assertRaisesRegex(ReleaseNotAvailable, "snomedctl download`"):
            snomedctl.find()
        download(self.mlds(), "20190731")
        download(self.mlds(), "20200101")
        self.assertEqual(snomedctl.find().release, "20200101")
        with self.assertRaisesRegex(
            ReleaseNotAvailable, "snomedctl download 20180101"
        ):
            snomedctl.find("20180101")

    def test_downloaded_release_takes_no_requests(self):
        download(self.mlds(), "20190731")
        self.servers.requests.clear()
        download(self.mlds(), "20190731")
        self.assertEqual(self.servers.requests, [])

    def test_missing_credentials(self):
        for provider, variable in (
            (MLDS(self.servers.client()), "MLDS_USERNAME"),
            (NLM(self.servers.client()), "UMLS_API_KEY"),
        ):
            with self.subTest(variable=variable):
                with self.assertRaisesRegex(ReleaseError, variable):
                    download(provider)
                self.assert_nothing_kept()

    def test_failures_leave_nothing(self):
        def corrupt():
            self.servers.truncate = True

        def refuse():
            self.servers.status = 401

        def garbage():
            self.servers.md5 = False
            self.servers.files["20200101"] = b"<html>Log in</html>"

        cases = {
            "checksum": corrupt,
            "refused the credentials": refuse,
            "not a zip file": garbage,
        }
        for message, spoil in cases.items():
            with self.subTest(message=message):
                self.servers.status, self.servers.truncate = 200, False
                spoil()
                with self.assertRaisesRegex(ReleaseError, message):
                    download(self.mlds())
                self.assert_nothing_kept()

    def test_interruption_leaves_nothing(self):
        def interrupt(*_):
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            download(self.mlds(), progress=interrupt)
        self.assert_nothing_kept()

    def test_cancelling_stops_the_thread_that_extracts(self):
        extracting = threading.Event()
        ended = threading.Event()

        def endless(archive, target, progress):
            target.mkdir()
            extracting.set()
            try:
                while True:
                    progress("Extracting", 0, 1)
                    time.sleep(0.001)
            finally:
                ended.set()

        async def cancelled():
            task = asyncio.create_task(providers.download(self.mlds()))
            while not extracting.is_set():
                await asyncio.sleep(0.001)
            # Twice: the second must not leave the thread writing
            task.cancel()
            await asyncio.sleep(0)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertTrue(ended.is_set())

        with mock.patch.object(snomedctl, "extract", endless):
            asyncio.run(cancelled())
        self.assert_nothing_kept()

    def test_abandoned_downloads_are_removed(self):
        snomedctl.releases_dir().mkdir(parents=True)
        dead = snomedctl.releases_dir() / ".partial-999999999-abc"
        alive = snomedctl.releases_dir() / f".partial-{os.getpid()}-abc"
        dead.mkdir()
        alive.mkdir()
        self.assertEqual(snomedctl.cached(), [])
        download(self.mlds())
        self.assertFalse(dead.exists())
        self.assertTrue(alive.exists())

    def test_mlds_password_goes_to_mlds_only(self):
        provider = self.mlds()
        elsewhere = providers.AvailableRelease(
            "20200101", "https://evil.test/file"
        )
        with self.assertRaisesRegex(ReleaseError, "evil.test"):
            asyncio.run(
                snomedctl.install(
                    "20200101",
                    lambda file, report: provider.fetch(
                        elsewhere, file, report
                    ),
                )
            )
        self.assertEqual(self.servers.requests, [])

    def test_redirect_does_not_pass_the_password_on(self):
        seen = []

        def answer(request):
            seen.append(request)
            if request.url.host == "mlds.ihtsdotools.org":
                return httpx2.Response(
                    302, headers={"Location": "https://storage.test/file"}
                )
            return httpx2.Response(200, content=b"data")

        provider = self.mlds()
        provider.client = httpx2.AsyncClient(
            transport=httpx2.MockTransport(answer), follow_redirects=True
        )
        url = "https://mlds.ihtsdotools.org/api/file"
        fetch(
            provider,
            providers.AvailableRelease("20200101", url),
            self.directory / "file",
        )
        self.assertIn("Authorization", seen[0].headers)
        self.assertNotIn("Authorization", seen[1].headers)

    def test_api_key_is_never_shown(self):
        log = io.StringIO()
        handler = logging.StreamHandler(log)
        root = logging.getLogger()
        root.addHandler(handler)
        self.addCleanup(root.removeHandler, handler)
        logger = logging.getLogger("httpx2")
        self.addCleanup(logger.setLevel, logger.level)
        logger.setLevel(logging.DEBUG)

        download(self.nlm())
        self.assertIn(KEY, str(self.servers.requests[-1].url))
        self.assertIn("apiKey=***", log.getvalue())

        def fail(request):
            raise httpx2.ConnectError(f"no route to {request.url}")

        provider = self.nlm()
        provider.client = httpx2.AsyncClient(
            transport=httpx2.MockTransport(fail)
        )
        with self.assertRaises(ReleaseError) as caught:
            fetch(
                provider,
                providers.AvailableRelease("20200101", "https://x.test/a"),
                self.directory / "file",
            )
        self.assertNotIn(KEY, str(caught.exception))
        self.assertIsNone(caught.exception.__cause__)
        self.assertTrue(caught.exception.__suppress_context__)
        self.assertNotIn(KEY, log.getvalue())


class TestProgress(ReleaseCase):
    """Of a download that says nothing of its size, as those of NLM."""

    def reports(self, provider) -> list[tuple[int, int]]:
        seen: list[tuple[str, int, int]] = []
        with mock.patch.object(snomedctl, "CHUNK", 1000):
            download(provider(), progress=lambda *report: seen.append(report))
        stages = [stage for stage, _, _ in seen]
        self.assertEqual(stages, sorted(stages))  # "Downloading" first
        _, done, total = [r for r in seen if r[0] == "Extracting"][-1]
        self.assertEqual(done, total)
        return [(d, t) for stage, d, t in seen if stage == "Downloading"]

    def setUp(self):
        super().setUp()
        self.servers.chunked = True
        self.size = len(self.servers.files["20200101"])

    def test_the_size_is_taken_from_the_mlds_feed(self):
        *before, last = self.reports(self.nlm)
        self.assertEqual(last, (self.size, self.size))
        self.assertEqual({total for _, total in before}, {self.size})
        self.assertEqual(max(d for d, _ in before), self.size * 99 // 100)
        # The public feed is asked without credentials
        for request in self.servers.requests:
            if str(request.url) == providers.MLDS_FEED:
                self.assertNotIn("Authorization", request.headers)

    def test_estimate_that_is_too_small_is_dropped(self):
        self.servers.published_size = self.size // 2
        *before, last = self.reports(self.nlm)
        self.assertEqual(last, (self.size, self.size))
        for done, total in before:
            self.assertTrue(total == 0 or done < total, (done, total))
        self.assertEqual(before[-1], (self.size, 0))

    def test_no_feed_no_size(self):
        self.servers.feed_status = 500
        *before, _ = self.reports(self.nlm)
        self.assertEqual({total for _, total in before}, {0})
        self.assertEqual(before[-1][0], self.size)

    def test_length_of_the_response_is_exact(self):
        self.servers.chunked = False
        self.servers.published_size = 1
        self.assertEqual(
            {total for _, total in self.reports(self.mlds)}, {self.size}
        )


class TestLists(ReleaseCase):
    def listed(self, provider_class, response: httpx2.Response):
        client = httpx2.AsyncClient(
            transport=httpx2.MockTransport(lambda request: response)
        )
        return asyncio.run(provider_class(client).list_releases())

    def test_mlds_lists_the_international_edition_only(self):
        text = rf.feed(
            rf.entry("20190731"),
            rf.entry("20200101", href="https://old.test/{0}", updated="2020"),
            rf.entry("20200101", href="https://new.test/{0}", updated="2021"),
            rf.entry(
                "20221231",
                title="SNOMED CT International Edition (Indonesia)-Release",
            ),
            rf.entry("20250101", module=11000234105),
            rf.entry("20260101", rel="related"),
        )
        found = self.listed(MLDS, httpx2.Response(200, text=text))
        self.assertEqual([r.release for r in found], ["20200101", "20190731"])
        self.assertEqual(found[0].url, "https://new.test/20200101")

    def test_nlm_lists_rf2_releases(self):
        items = [
            rf.nlm_item("20190731"),
            rf.nlm_item("20200101"),
            rf.nlm_item("20100131", "SnomedCT_INT_20100131.zip"),
        ]
        found = self.listed(NLM, httpx2.Response(200, json=items))
        self.assertEqual([r.release for r in found], ["20200101", "20190731"])

    def test_broken_lists(self):
        for provider, response in (
            (MLDS, httpx2.Response(200, text="<feed")),
            (NLM, httpx2.Response(200, text="not JSON")),
            (NLM, httpx2.Response(500)),
        ):
            with self.subTest(provider=provider.name):
                with self.assertRaises(ReleaseError):
                    self.listed(provider, response)

    def test_which_provider(self):
        self.assertEqual(provider_for().name, "mlds")
        os.environ["UMLS_API_KEY"] = KEY
        self.assertEqual(provider_for().name, "nlm")
        os.environ["MLDS_USERNAME"] = "user"
        self.assertEqual(provider_for().name, "nlm")
        os.environ["MLDS_PASSWORD"] = PASSWORD
        self.assertEqual(provider_for().name, "mlds")
        self.assertEqual(provider_for("nlm").name, "nlm")


class TestAthena(ReleaseCase):
    def ask(self) -> athena.AthenaVersion:
        return asyncio.run(athena.snomed_version(self.servers.client()))

    def test_date_from_the_notes_of_the_release_athena_serves(self):
        # A newer release that Athena does not serve yet is passed over
        self.servers.notes.insert(0, rf.notes("v20200901", "2020-07-31"))
        self.assertEqual(
            self.ask(),
            athena.AthenaVersion("v20200301", "20200101", "v20200301"),
        )
        self.assertEqual(
            [r.url.host for r in self.servers.requests],
            ["athena.ohdsi.org", "api.github.com"],
        )
        # Nothing about the user
        for request in self.servers.requests:
            self.assertNotIn("Authorization", request.headers)
            self.assertNotIn("Cookie", request.headers)

    def test_release_without_snomed_keeps_the_date_before(self):
        self.servers.athena_release = "v20200901"
        self.servers.notes.insert(0, rf.notes("v20200901", None))
        self.assertEqual(
            self.ask(),
            athena.AthenaVersion("v20200901", "20200101", "v20200301"),
        )

    def test_the_date_is_never_guessed(self):
        self.servers.athena_release = "v20200901"
        for body in (
            "SNOMED has been updated to its latest version",
            "2020-13-01 SNOMED CT International",
            "2020-01-31 SNOMED CT International, was "
            "2019-07-31 SNOMED CT International",
        ):
            with self.subTest(body=body):
                latest = {"tag_name": "v20200901_2.000000", "body": body}
                self.servers.notes = [
                    latest,
                    rf.notes("v20200301", "2020-01-01"),
                ]
                with self.assertRaisesRegex(ReleaseError, "no single"):
                    self.ask()

    def test_failures(self):
        for attribute, value, message in (
            ("athena_release", "v20210101", "no release notes"),
            ("athena_release", "5.0", "no vocabulary release"),
            ("athena_status", 403, "Athena answered HTTP 403"),
            ("github_status", 403, "GitHub answered HTTP 403"),
            ("notes", [rf.notes("v20200301", None)], "No recent"),
            ("notes", {"message": "x"}, "listed no vocabulary"),
        ):
            with self.subTest(message=message):
                before = getattr(self.servers, attribute)
                setattr(self.servers, attribute, value)
                with self.assertRaisesRegex(ReleaseError, message):
                    self.ask()
                setattr(self.servers, attribute, before)

        def offline(request):
            raise httpx2.ConnectError("offline")

        for answer, message in (
            (offline, "Could not reach"),
            (lambda r: httpx2.Response(200, text="<html>"), "JSON"),
        ):
            with self.subTest(message=message):
                self.servers.answer = answer
                with self.assertRaisesRegex(ReleaseError, message):
                    self.ask()


class TestArchives(ReleaseCase):
    def extract(self, members: dict[str, str]) -> Path:
        file = self.directory / "archive.zip"
        with zipfile.ZipFile(file, "w") as zipped:
            for name, content in members.items():
                zipped.writestr(name, content)
        target = self.directory / "target" / "Snapshot"
        snomedctl.extract(file, target, lambda *_: None)
        return target

    def test_unsafe_names_are_refused(self):
        for name in (
            "../Snapshot/Terminology/sct2_Concept_Snapshot_1.txt",
            "/Snapshot/Terminology/sct2_Concept_Snapshot_1.txt",
            "a/Snapshot/Terminology/sct2_Concept_Snapshot_..\\..\\x.txt",
        ):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ReleaseError, "unsafe"):
                    self.extract({name: "x"})
                self.assertFalse((self.directory / "target").exists())

    def test_incomplete_and_ambiguous_archives(self):
        concepts = "Snapshot/Terminology/sct2_Concept_Snapshot_{0}.txt"
        with self.assertRaisesRegex(ReleaseError, "lacks"):
            self.extract({concepts.format(1): "x"})
        with self.assertRaisesRegex(ReleaseError, "more than one"):
            self.extract({concepts.format(1): "x", concepts.format(2): "x"})

    def test_too_large(self):
        with mock.patch.object(snomedctl, "MAX_EXTRACTED_BYTES", 10):
            with self.assertRaisesRegex(ReleaseError, "too much"):
                download(self.mlds())
        self.assert_nothing_kept()


class TestLoading(unittest.IsolatedAsyncioTestCase):
    async def test_extracted_release_loads(self):
        isolate_environment(self)
        with tempfile.TemporaryDirectory() as directory:
            servers = rf.FakeServers({"20200101": rf.archive(Path(directory))})
            os.environ["UMLS_API_KEY"] = KEY
            entry = await providers.download(NLM(servers.client()))
        api = await RF2API.init(str(entry.path), mock.Mock())
        self.assertIn(404684003, api.release.index)


class TestSnomedctl(ReleaseCase):
    def setUp(self) -> None:
        super().setUp()
        self.addCleanup(LOGGER.setLevel, LOGGER.level)
        # It attaches one to the stream of the test
        self.addCleanup(setattr, LOGGER, "handlers", list(LOGGER.handlers))

    def run_command(self, *args: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with (
            mock.patch.object(providers, "_client", self.servers.client),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            status = cli.main(list(args))
        return status, out.getvalue(), err.getvalue()

    def json_of(self, *args: str, status: int = 0) -> tuple[dict, str]:
        """The document on stdout, and what went to stderr."""
        code, out, err = self.run_command(*args)
        self.assertEqual(code, status, err)
        self.assertNotIn(KEY, out + err)
        self.assertTrue(out.startswith('{\n  "command"'), out)
        return json.loads(out), err

    def test_download_list_delete(self):
        keys = self.directory / "keys.env"
        keys.write_text(f"UMLS_API_KEY={KEY}\n", encoding="utf-8")

        got, err = self.json_of("--env", str(keys), "download")
        path = snomedctl.releases_dir() / "20200101"
        size = snomedctl.cached()[0].size
        release = {
            "release": "20200101",
            "date": "2020-01-01",
            "downloaded": True,
            "path": str(path),
            "size": size,
        }
        self.assertEqual(
            got,
            {"command": "download", **release}
            | {"source": "nlm", "already_downloaded": False, "error": None},
        )
        self.assertIn("Downloading: 100%", err)

        got, _ = self.json_of("--env", str(keys), "list")
        self.assertEqual(got["source"], "nlm")
        self.assertEqual(got["directory"], str(snomedctl.releases_dir()))
        self.assertEqual(
            got["releases"],
            [
                release | {"available": True},
                {
                    "release": "20190731",
                    "date": "2019-07-31",
                    "downloaded": False,
                    "path": None,
                    "size": None,
                    "available": True,
                },
            ],
        )

        got, _ = self.json_of("download", "20200101")
        self.assertEqual(
            (got["already_downloaded"], got["source"]), (True, None)
        )
        got, _ = self.json_of("delete", "20200101")
        self.assertEqual((got["downloaded"], got["path"]), (False, None))
        self.assertEqual(snomedctl.cached(), [])

    def test_list_without_the_provider(self):
        rf.downloaded("20200101")
        self.servers.answer = lambda request: httpx2.Response(500)
        got, err = self.json_of("list", status=1)
        self.assertEqual(got["error"], "MLDS answered HTTP 500")
        self.assertIn(got["error"], err)
        (release,) = got["releases"]
        self.assertTrue(release["downloaded"])
        self.assertIsNone(release["available"])

    def test_errors(self):
        for args, message in (
            (("download",), "MLDS_USERNAME"),
            (("download", "--source", "nlm"), "UMLS_API_KEY"),
            (("download", "2020"), "YYYYMMDD"),
            (("download", "20180101"), "no release 2018-01-01"),
            (("delete", "20180101"), "not downloaded"),
            (("delete", "../x"), "YYYYMMDD"),
        ):
            with self.subTest(args=args):
                got, err = self.json_of(*args, status=1)
                self.assertEqual(got["command"], args[0])
                self.assertIn(message, got["error"])
                self.assertIn(message, err)

    def test_missing_env_file(self):
        got, _ = self.json_of("--env", "/no/such.env", "list", status=2)
        self.assertIn("/no/such.env", got["error"])


@unittest.skipUnless(sys.platform == "linux", "moves the cache by XDG")
class TestInstalledSnomedctl(ReleaseCase):
    """The entry point as a program is run, with no way to reach a provider."""

    def test_stdout_is_json(self):
        entry_point = Path(sys.executable).parent / "snomedctl"
        keys = self.directory / "keys.env"
        keys.write_text(f"UMLS_API_KEY={KEY}\n", encoding="utf-8")
        cache = self.directory / "cache"
        releases_dir = cache / "Bouzyges" / "rf2_releases"
        (releases_dir / "20200101").mkdir(parents=True)
        # Nothing listens there
        dead = "http://127.0.0.1:1"
        environment = os.environ | {
            "XDG_CACHE_HOME": str(cache),
            "HTTP_PROXY": dead,
            "HTTPS_PROXY": dead,
            "NO_PROXY": "",
        }
        for args, status in (
            (("list",), 1),
            (("download", "20200101"), 0),
            (("delete", "20200101"), 0),
        ):
            with self.subTest(args=args):
                result = subprocess.run(
                    [entry_point, "--env", keys, *args],
                    env=environment,
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                self.assertEqual(result.returncode, status, result.stderr)
                got = json.loads(result.stdout)
                self.assertEqual(got["command"], args[0])
                self.assertEqual(got["error"] is None, status == 0)
                # Logged, and so on stderr
                self.assertIn("Loading environment variables", result.stderr)
                self.assertNotIn(KEY, result.stdout + result.stderr)
