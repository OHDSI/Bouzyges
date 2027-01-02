"""Downloading and keeping releases, against invented providers."""

import base64
import contextlib
import io
import logging
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import httpx2
from env_support import isolate_environment

from bouzyges import releases, snomedctl
from bouzyges.releases import ReleaseError, ReleaseNotAvailable, providers
from bouzyges.releases.providers import MLDS, NLM, download, provider_for
from bouzyges.snomed import RF2API
from bouzyges.utils.constants import rf2_files
from bouzyges.utils.logger import LOGGER

from tests import release_fixture as rf

KEY = "very-secret-key"
PASSWORD = "very-secret-password"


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
        directory = releases.releases_dir()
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
                    [p.name for p in releases.releases_dir().iterdir()],
                    ["20200101"],
                )
                releases.delete("20200101")
                self.assert_nothing_kept()

    def test_older_release_and_credentials(self):
        download(self.mlds(), "20190731")
        self.assertEqual([r.release for r in releases.cached()], ["20190731"])
        self.assertGreater(releases.cached()[0].size, 0)
        sent = self.servers.requests[-1].headers["Authorization"]
        self.assertEqual(
            base64.b64decode(sent.split()[1]).decode(), f"user:{PASSWORD}"
        )
        # The list is public
        self.assertNotIn("Authorization", self.servers.requests[0].headers)

    def test_newest_cached_is_found(self):
        with self.assertRaisesRegex(ReleaseNotAvailable, "snomedctl download`"):
            releases.find()
        download(self.mlds(), "20190731")
        download(self.mlds(), "20200101")
        self.assertEqual(releases.find().release, "20200101")
        with self.assertRaisesRegex(
            ReleaseNotAvailable, "snomedctl download 20180101"
        ):
            releases.find("20180101")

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
        for stage in ("Downloading", "Extracting"):
            with self.subTest(stage=stage):

                def interrupt(at, done, total, stage=stage):
                    if at == stage:
                        raise KeyboardInterrupt

                with self.assertRaises(KeyboardInterrupt):
                    download(self.mlds(), progress=interrupt)
                self.assert_nothing_kept()

    def test_abandoned_downloads_are_removed(self):
        releases.releases_dir().mkdir(parents=True)
        dead = releases.releases_dir() / ".partial-999999999-abc"
        alive = releases.releases_dir() / f".partial-{os.getpid()}-abc"
        dead.mkdir()
        alive.mkdir()
        self.assertEqual(releases.cached(), [])
        download(self.mlds())
        self.assertFalse(dead.exists())
        self.assertTrue(alive.exists())

    def test_mlds_password_goes_to_mlds_only(self):
        provider = self.mlds()
        elsewhere = providers.AvailableRelease(
            "20200101", "https://evil.test/file"
        )
        with self.assertRaisesRegex(ReleaseError, "evil.test"):
            releases.install(
                "20200101",
                lambda file, report: provider.fetch(elsewhere, file, report),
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
        provider.client = httpx2.Client(
            transport=httpx2.MockTransport(answer), follow_redirects=True
        )
        url = "https://mlds.ihtsdotools.org/api/file"
        provider.fetch(
            providers.AvailableRelease("20200101", url),
            self.directory / "file",
            lambda *_: None,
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
        provider.client = httpx2.Client(transport=httpx2.MockTransport(fail))
        with self.assertRaises(ReleaseError) as caught:
            provider.fetch(
                providers.AvailableRelease("20200101", "https://x.test/a"),
                self.directory / "file",
                lambda *_: None,
            )
        self.assertNotIn(KEY, str(caught.exception))
        self.assertIsNone(caught.exception.__cause__)
        self.assertTrue(caught.exception.__suppress_context__)
        self.assertNotIn(KEY, log.getvalue())


class TestLists(ReleaseCase):
    def listed(self, provider_class, response: httpx2.Response):
        client = httpx2.Client(
            transport=httpx2.MockTransport(lambda request: response)
        )
        return provider_class(client).list_releases()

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


class TestArchives(ReleaseCase):
    def extract(self, members: dict[str, str]) -> Path:
        file = self.directory / "archive.zip"
        with zipfile.ZipFile(file, "w") as zipped:
            for name, content in members.items():
                zipped.writestr(name, content)
        target = self.directory / "target" / "Snapshot"
        releases.extract(file, target, lambda *_: None)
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
        with mock.patch.object(releases, "MAX_EXTRACTED_BYTES", 10):
            with self.assertRaisesRegex(ReleaseError, "too much"):
                download(self.mlds())
        self.assert_nothing_kept()


class TestLoading(unittest.IsolatedAsyncioTestCase):
    async def test_extracted_release_loads(self):
        isolate_environment(self)
        with tempfile.TemporaryDirectory() as directory:
            servers = rf.FakeServers({"20200101": rf.archive(Path(directory))})
            os.environ["UMLS_API_KEY"] = KEY
            entry = download(NLM(servers.client()))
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
            status = snomedctl.main(list(args))
        return status, out.getvalue(), err.getvalue()

    def test_download_list_delete(self):
        keys = self.directory / "keys.env"
        keys.write_text(f"UMLS_API_KEY={KEY}\n", encoding="utf-8")
        env = ("--env", str(keys))

        status, out, err = self.run_command(*env, "download")
        self.assertEqual(status, 0, err)
        self.assertIn("Release 20200101 (2020-01-01) downloaded", out)
        self.assertIn("Downloading: 100%", err)

        status, out, _ = self.run_command("list")
        self.assertEqual(status, 0)
        self.assertRegex(out, r"20200101 +\d+ MB +available")
        self.assertRegex(out, r"20190731 +- +available")

        status, out, _ = self.run_command("download", "20200101")
        self.assertIn("was downloaded already", out)
        status, out, _ = self.run_command("delete", "20200101")
        self.assertEqual((status, releases.cached()), (0, []))
        for output in (out, err):
            self.assertNotIn(KEY, output)

    def test_errors(self):
        for args, message in (
            (("download",), "MLDS_USERNAME"),
            (("download", "--source", "nlm"), "UMLS_API_KEY"),
            (("download", "2020"), "YYYYMMDD"),
            (("download", "20180101"), "no release 20180101"),
            (("delete", "20180101"), "not downloaded"),
            (("delete", "../x"), "YYYYMMDD"),
        ):
            with self.subTest(args=args):
                status, _, err = self.run_command(*args)
                self.assertEqual(status, 1)
                self.assertIn(message, err)
