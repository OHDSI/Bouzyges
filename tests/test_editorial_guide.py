"""Editorial Guide definitions: page parsing, edition choice, download, cache
and how they reach the prompts.

The real guide has no licence: every page here is made up, only its layout
follows the guide's.
"""

import asyncio
import datetime
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx2
import tenacity

from bouzyges.core.bouzyges import Bouzyges
from bouzyges.parameters import PARAMS
from bouzyges.parameters.defaults import DEFAULT_GUIDE_CACHE_DIR
from bouzyges.prompt import OpenAIPromptFormat, VerbosePromptFormat
from bouzyges.prompter import HumanPrompter, OpenAIPrompter
from bouzyges.snomed import HermesAPI, SnowstormAPI, editorial_guide
from bouzyges.snomed.editorial_guide import (
    EditorialGuide,
    choose_edition,
    parse_sections,
)
from bouzyges.snomed.editorial_guide import logger as guide_logger
from tests.test_worker_attribute_refresh import (
    BASE_ATTR,
    FINDING,
    NAMES,
    FakePrompter,
    FakeSnomed,
    make_worker,
)
from bouzyges.utils.exceptions import EditorialGuideError
from bouzyges.utils.logger import LOGGER

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PyQt6 import QtWidgets

    from bouzyges.gui import BouzygesWindow

    HAVE_QT = True
except ImportError:  # pragma: no cover
    HAVE_QT = False

RELEASE = datetime.date(2026, 12, 1)
TAGS = ("2025-09-26", "2026-07-31", "2026-11-02", "2026-12-01", "draft")
ROOT = "readme/authoring/domain-specific-modeling"
FINDING_PAGE = f"{ROOT}/clinical-finding-and-disorder/finding-attributes.md"
PROCEDURE_PAGE = f"{ROOT}/procedure/procedure-attributes/index.md"

SUMMARY = f"""\
# Table of contents

* [Intro](readme/intro.md)
* [Finding Attributes]({FINDING_PAGE})
* [Procedure Attributes]({PROCEDURE_PAGE})
"""

PAGE = """\
---
layout:
  title:
    visible: true
---

# Made up defining attributes

Intro text.

## Glows like

{% hint style="info" %}
A **made up** rule with a [link](https://example.test/x "title").
{% endhint %}

* first item
* second item

| Left | Right |
| ---- | ----- |
| one  | two   |

<figure><img src="a.png" alt="alt text"><figcaption>Caption</figcaption></figure>

![picture](b.png)

{% content-ref url="other.md" %}
[other.md](other.md)
{% endcontent-ref %}

### Details

Nested text.

<a href="https://example.test/f" class="button primary">Send feedback</a>

## Empty one

## 123456789 |Tastes of (attribute)|

Flavour text.
"""

OTHER_PAGE = """\
# Other attributes

## Tastes of

Flavour of procedures.
"""

PAGES = {FINDING_PAGE: PAGE, PROCEDURE_PAGE: OTHER_PAGE}


class FakeGitHub:
    """Tag listing and raw files; records the URLs asked for."""

    def __init__(self, tags=TAGS, pages=PAGES, *, offline=False, broken=()):
        self.tags = tags
        self.pages = pages
        self.offline = offline  # Tag listing can not be reached
        self.broken = broken  # Paths answered with 404
        self.urls: list[str] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        url = str(request.url)
        self.urls.append(url)
        if url.endswith("service=git-upload-pack"):
            if self.offline:
                raise httpx2.ConnectError("down", request=request)
            lines = "".join(
                f"003fabc refs/tags/{tag}\n003fabc refs/tags/{tag}^{{}}\n"
                for tag in self.tags
            )
            return httpx2.Response(200, text="001e# service\n" + lines)
        path = request.url.path.split("/", 4)[4]
        if path in self.broken:
            return httpx2.Response(404)
        if path == "SUMMARY.md":
            return httpx2.Response(200, text=SUMMARY)
        return httpx2.Response(200, text=self.pages[path])

    def downloads(self) -> list[str]:
        return [u for u in self.urls if u.endswith(".md")]


class TestParsing(unittest.TestCase):
    def test_definition_is_plain_text_without_gitbook_and_html_extras(self):
        self.assertEqual(
            parse_sections(PAGE)["glows like"], "A made up rule with a link."
        )

    def definition(self, body):
        return parse_sections(f"# T\n\n## Hums at\n\n{body}").get("hums at")

    def test_only_the_opening_sentence_is_kept(self):
        self.assertEqual(
            self.definition(
                "Names the pitch, e.g. A flat, i.e. A low one, of a hum. "
                "Avoid it.\n\nFor example,\n\n* a kettle\n"
            ),
            "Names the pitch, e.g. A flat, i.e. A low one, of a hum.",
        )

    def test_headings_and_pictures_before_the_definition_are_skipped(self):
        self.assertEqual(
            self.definition(
                "### Meaning\n\n![picture](b.png)\n\nThe pitch of a hum\n"
            ),
            "The pitch of a hum",
        )

    def test_a_section_without_prose_has_no_definition(self):
        self.assertIsNone(self.definition("| Left |\n| ---- |\n| one  |\n"))

    def test_headings_are_keyed_by_bare_name(self):
        sections = parse_sections(PAGE)
        self.assertEqual(sections["tastes of"], "Flavour text.")
        # Page title, front matter and empty sections are not definitions
        self.assertEqual(set(sections), {"glows like", "details", "tastes of"})

    def test_windows_line_endings(self):
        self.assertEqual(
            parse_sections(PAGE.replace("\n", "\r\n")), parse_sections(PAGE)
        )


class TestAttributeNote(unittest.TestCase):
    def setUp(self):
        self.guide = EditorialGuide("2026-12-01", PAGES)

    def test_the_domain_of_the_concept_picks_the_definition(self):
        note = self.guide.attribute_note
        self.assertEqual(
            note("Tastes of", ["Procedure"]), "Flavour of procedures."
        )
        self.assertEqual(
            note("Tastes of", ["Clinical finding"]), "Flavour text."
        )
        self.assertEqual(
            note("Tastes of (attribute)", ["Event"]), "Flavour text."
        )
        self.assertEqual(note("tastes OF"), "Flavour text.")

    def test_unknown_attribute_is_warned_about_once(self):
        with self.assertLogs(guide_logger, "WARNING") as logs:
            self.assertIsNone(self.guide.attribute_note("Smells of"))
            self.assertIsNone(self.guide.attribute_note("Smells of"))
        self.assertEqual(len(logs.records), 1)
        self.assertIn("Smells of", logs.output[0])

    def test_pages_without_definitions_are_an_error(self):
        with self.assertRaises(EditorialGuideError):
            EditorialGuide("x", {"a.md": "# Title only\n"})


class TestChooseEdition(unittest.TestCase):
    def choose(self, *date):
        return choose_edition(datetime.date(*date), TAGS)

    def test_edition_of_the_release(self):
        self.assertEqual(self.choose(2026, 12, 1), "2026-12-01")
        # Tagged a day after, or a day before, the release
        self.assertEqual(self.choose(2026, 11, 1), "2026-11-02")
        self.assertEqual(self.choose(2026, 8, 1), "2026-07-31")

    def test_nearest_older_edition(self):
        self.assertEqual(self.choose(2026, 3, 1), "2025-09-26")
        self.assertEqual(self.choose(2027, 2, 1), "2026-12-01")

    def test_release_before_the_first_edition(self):
        with self.assertLogs(guide_logger, "WARNING") as logs:
            self.assertEqual(self.choose(2024, 1, 1), "2025-09-26")
        self.assertIn("predates", logs.output[0])

    def test_no_editions(self):
        with self.assertRaises(EditorialGuideError):
            choose_edition(RELEASE, ["draft", "2026-13-01"])


class TestLoad(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.cache = Path(directory.name) / "cache"
        patcher = mock.patch.object(
            editorial_guide._request.retry,  # type: ignore[attr-defined]
            "wait",
            tenacity.wait_none(),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    async def load(self, server, release=RELEASE, tag=None, **kwargs):
        transport = httpx2.MockTransport(server)
        async with httpx2.AsyncClient(transport=transport) as client:
            return await EditorialGuide.load(
                release, client, self.cache, tag, **kwargs
            )

    async def test_another_repository_has_a_cache_of_its_own(self):
        server = FakeGitHub()
        await self.load(server)
        await self.load(server, repository="me/fork")
        self.assertIn(
            "https://github.com/me/fork.git/info/refs?service=git-upload-pack",
            server.urls,
        )
        self.assertIn("/me/fork/2026-12-01/SUMMARY.md", " ".join(server.urls))
        self.assertTrue((self.cache / "me_fork" / "2026-12-01.json").is_file())

    async def test_downloads_once_but_lists_tags_every_time(self):
        server = FakeGitHub()
        guide = await self.load(server)
        self.assertEqual(guide.tag, "2026-12-01")
        self.assertEqual(len(server.downloads()), 3)
        self.assertTrue(all("/2026-12-01/" in u for u in server.downloads()))

        again = await self.load(server)
        self.assertEqual(again.attribute_note("Tastes of"), "Flavour text.")
        self.assertEqual(len(server.downloads()), 3)
        self.assertEqual(len(server.urls), 5)

    async def test_saved_copy_is_used_with_a_warning_when_offline(self):
        await self.load(FakeGitHub())
        server = FakeGitHub(offline=True)
        with self.assertLogs(guide_logger, "WARNING") as logs:
            guide = await self.load(server)
        self.assertEqual(guide.tag, "2026-12-01")
        self.assertEqual(server.downloads(), [])
        self.assertIn("saved copy", "\n".join(logs.output))

    async def test_offline_without_a_saved_copy(self):
        with self.assertRaisesRegex(EditorialGuideError, "no saved copy"):
            await self.load(FakeGitHub(offline=True))

    async def test_failed_download_is_an_error_despite_other_copies(self):
        await self.load(FakeGitHub(), datetime.date(2026, 11, 1))
        server = FakeGitHub(broken=(PROCEDURE_PAGE,))
        with self.assertRaisesRegex(EditorialGuideError, "status 404"):
            await self.load(server)
        self.assertEqual(
            [p.name for p in self.cache.iterdir()], ["2026-11-02.json"]
        )

    async def test_busy_server_is_retried(self):
        server = FakeGitHub()
        failures = [httpx2.Response(503), httpx2.Response(429)]

        def busy_at_first(request):
            return failures.pop() if failures else server(request)

        guide = await self.load(busy_at_first)
        self.assertEqual(guide.tag, "2026-12-01")
        self.assertEqual(failures, [])

    async def test_retries_end_in_an_error(self):
        requests = []

        def down(request):
            requests.append(request)
            return httpx2.Response(503)

        with self.assertRaisesRegex(EditorialGuideError, "no saved copy"):
            await self.load(down)
        self.assertEqual(len(requests), 4)

    async def test_broken_saved_copy_is_downloaded_again(self):
        self.cache.mkdir()
        (self.cache / "2026-12-01.json").write_text("{")
        server = FakeGitHub()
        await self.load(server)
        self.assertEqual(len(server.downloads()), 3)
        saved = json.loads((self.cache / "2026-12-01.json").read_text())
        self.assertEqual(list(saved["pages"]), [FINDING_PAGE, PROCEDURE_PAGE])

    async def test_outdated_after_six_months(self):
        with self.assertNoLogs(guide_logger, "WARNING"):
            await self.load(FakeGitHub(), datetime.date(2026, 3, 26))
        with self.assertLogs(guide_logger, "WARNING") as logs:
            await self.load(FakeGitHub(), datetime.date(2026, 3, 27))
        self.assertIn("outdated", logs.output[0])

    async def test_forced_tag(self):
        server = FakeGitHub()
        with self.assertLogs(guide_logger, "WARNING") as logs:
            guide = await self.load(server, tag="2025-09-26")
        self.assertEqual(guide.tag, "2025-09-26")
        self.assertIn("outdated", logs.output[0])

        # Any tag name goes, but its age is unknown
        with self.assertLogs(guide_logger, "WARNING"):
            guide = await self.load(server, release=None, tag="draft")
        self.assertEqual(guide.tag, "draft")

    async def test_forced_tag_that_does_not_exist(self):
        with self.assertRaisesRegex(EditorialGuideError, "no Editorial Guide"):
            await self.load(FakeGitHub(), tag="2000-01-01")

    async def test_forced_tag_offline_needs_a_saved_copy(self):
        await self.load(FakeGitHub())
        with self.assertRaisesRegex(EditorialGuideError, "no saved copy"):
            await self.load(FakeGitHub(offline=True), tag="2026-11-02")

    async def test_unknown_release_needs_a_forced_tag(self):
        with self.assertRaisesRegex(EditorialGuideError, "release"):
            await self.load(FakeGitHub(), release=None)


class TestReleaseDate(unittest.IsolatedAsyncioTestCase):
    async def release_date(self, backend, body):
        transport = httpx2.MockTransport(
            lambda request: httpx2.Response(200, json=body)
        )
        async with httpx2.AsyncClient(transport=transport) as client:
            return await backend(
                "http://server.test/", client
            ).get_release_date()

    async def test_hermes(self):
        releases = ["Something version: 20260701 [R]"]
        modules = {"900000000000207008": {"version": "2026-12-01"}}
        for body, expected in (
            ({"releases": releases, "modules": modules}, RELEASE),
            ({"releases": releases}, datetime.date(2026, 7, 1)),
            ({"releases": ["no date"]}, None),
        ):
            with self.subTest(body=body):
                self.assertEqual(
                    await self.release_date(HermesAPI, body), expected
                )

    async def test_snowstorm(self):
        for items, expected in (
            (
                [
                    {
                        "shortName": "SNOMEDCT",
                        "latestVersion": {"effectiveDate": 20261201},
                    }
                ],
                RELEASE,
            ),
            ([{"shortName": "SNOMEDCT"}], None),
        ):
            with self.subTest(items=items):
                self.assertEqual(
                    await self.release_date(SnowstormAPI, {"items": items}),
                    expected,
                )


class RecordingPrompter(FakePrompter):
    def __init__(self):
        super().__init__()
        self.notes: list[tuple[str, str | None]] = []

    async def prompt_attr_presence(
        self, term, attribute, context=None, attribute_context=None
    ):
        self.notes.append((attribute, attribute_context))
        return await super().prompt_attr_presence(term, attribute)

    async def prompt_attr_value(
        self, term, attribute, options, *args, **kwargs
    ):
        self.notes.append((attribute, kwargs.get("attribute_context")))
        return await super().prompt_attr_value(
            term, attribute, options, *args, **kwargs
        )


class TestWorkerAsksWithDefinitions(unittest.IsolatedAsyncioTestCase):
    async def test_every_attribute_question_carries_the_definition(self):
        name = NAMES[BASE_ATTR]
        guide = EditorialGuide(
            "x", {"finding/a.md": f"# T\n\n## {name}\n\nMeaning.\n"}
        )
        prompter = RecordingPrompter()
        # The range change makes the worker refine a value too
        worker = make_worker(FakeSnomed(range_change=True), prompter)
        worker._BouzygesWorker__guide = guide
        with self.assertLogs(guide_logger, "WARNING"):  # SUB_ATTR has none
            await worker._run(lambda w: None)

        noted = [
            note for attribute, note in prompter.notes if attribute == name
        ]
        other = [
            note for attribute, note in prompter.notes if attribute != name
        ]
        # Presence, value and refinement of the value
        self.assertGreaterEqual(len(noted), 3)
        self.assertEqual(set(noted), {"Meaning."})
        self.assertEqual(set(other), {None})
        self.assertIn(FINDING, worker.portrait.ancestor_anchors)

    async def test_without_a_guide_nothing_is_added(self):
        prompter = RecordingPrompter()
        await make_worker(FakeSnomed(), prompter)._run(lambda w: None)
        self.assertEqual({note for _, note in prompter.notes}, {None})


class TestCompressedNotes(unittest.IsolatedAsyncioTestCase):
    PAGE = "# T\n\n## Colour\n\nShade of it. Extra advice.\n\n- Last item.\n"

    def setUp(self):
        self.sections: list[str] = []
        self.answer: str | Exception = " Short. "

    async def compress(self, section):
        self.sections.append(section)
        await asyncio.sleep(0)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer

    def guide(self):
        guide = EditorialGuide("x", {"finding/a.md": self.PAGE})
        guide.compress_with(self.compress)
        return guide

    async def test_off_gives_the_opening_sentence(self):
        guide = EditorialGuide("x", {"finding/a.md": self.PAGE})
        self.assertEqual(await guide.note("Colour"), "Shade of it.")

    async def test_whole_section_compressed_once(self):
        guide = self.guide()
        notes = await asyncio.gather(*(guide.note("Colour") for _ in range(5)))
        self.assertEqual(set(notes), {"Short."})
        self.assertEqual(len(self.sections), 1)
        self.assertIn("Extra advice.", self.sections[0])
        self.assertIn("Last item.", self.sections[0])

    async def test_answers_are_kept_in_the_prompt_cache(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.addCleanup(setattr, PARAMS.api, "cache_db", PARAMS.api.cache_db)
        PARAMS.api.cache_db = os.path.join(directory.name, "prompts.db")

        async def ask(content, model="m", instruction=None):
            usage = mock.Mock(total_tokens=1)
            choice = mock.Mock()
            choice.message.content = content
            completion = mock.AsyncMock(
                return_value=mock.Mock(choices=[choice], usage=usage)
            )
            async with httpx2.AsyncClient() as client:
                with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "none"}):
                    prompter = OpenAIPrompter(
                        PARAMS.api,
                        prompt_format=OpenAIPromptFormat(),
                        http_client=client,
                        model=model,
                    )
            prompter._get_completion = completion
            guide = EditorialGuide("x", {"finding/a.md": self.PAGE})
            if instruction:
                prompter.prompt_format.templates = {
                    "note_compression": (
                        {"role": "system", "content": instruction},
                        {"role": "user", "content": "{section}"},
                    )
                }
            guide.compress_with(prompter.compress_note)
            return await guide.note("Colour"), completion.await_count

        with self.assertLogs(guide_logger, "WARNING"):
            self.assertEqual((await ask("  "))[0], "Shade of it.")
        # The empty answer was not kept
        self.assertEqual(await ask("Short."), ("Short.", 1))
        self.assertEqual(await ask("Other."), ("Short.", 0))
        self.assertEqual(await ask("Other.", model="n"), ("Other.", 1))
        self.assertEqual(await ask("New.", instruction="j"), ("New.", 1))

    async def test_failure_falls_back_and_is_not_saved(self):
        for answer in (RuntimeError("down"), "  "):
            with self.subTest(answer=answer):
                self.answer, self.sections = answer, []
                guide = self.guide()
                with self.assertLogs(guide_logger, "WARNING"):
                    self.assertEqual(await guide.note("Colour"), "Shade of it.")
                self.assertEqual(await guide.note("Colour"), "Shade of it.")
                self.assertEqual(len(self.sections), 1)

    async def test_human_prompter_keeps_the_opening_sentence(self):
        saved = PARAMS.api.cache_db
        PARAMS.api.cache_db = None
        self.addCleanup(setattr, PARAMS.api, "cache_db", saved)
        prompter = HumanPrompter(
            PARAMS.api,
            prompt_function=mock.Mock(side_effect=AssertionError),
            prompt_format=VerbosePromptFormat(),
        )
        guide = EditorialGuide("x", {"finding/a.md": self.PAGE})
        guide.compress_with(prompter.compress_note)
        with self.assertLogs(guide_logger, "WARNING"):
            self.assertEqual(await guide.note("Colour"), "Shade of it.")


class SettingsCase(unittest.TestCase):
    def setUp(self):
        saved = PARAMS.api.editorial_guide, PARAMS.api.editorial_guide_tag
        self.addCleanup(
            setattr,
            PARAMS.api,
            "editorial_guide_compress",
            PARAMS.api.editorial_guide_compress,
        )
        PARAMS.api.editorial_guide_compress = False
        self.addCleanup(self.restore, saved)
        PARAMS.api.editorial_guide = True
        PARAMS.api.editorial_guide_tag = None

    @staticmethod
    def restore(saved):
        PARAMS.api.editorial_guide, PARAMS.api.editorial_guide_tag = saved


class TestSettings(SettingsCase):
    def test_on_by_default_in_older_configs(self):
        old = PARAMS.api.model_dump()
        del old["editorial_guide"], old["editorial_guide_tag"]
        del old["editorial_guide_compress"], old["editorial_guide_dir"]
        del old["editorial_guide_repo"]
        api = type(PARAMS.api).model_validate(old)
        self.assertTrue(api.editorial_guide)
        self.assertIsNone(api.editorial_guide_tag)
        self.assertFalse(api.editorial_guide_compress)
        self.assertIsNone(api.editorial_guide_dir)

    def get_guide(self, snomed):
        return asyncio.run(Bouzyges.get_guide(LOGGER, mock.sentinel.c, snomed))

    def test_turned_off(self):
        PARAMS.api.editorial_guide = False
        with mock.patch.object(EditorialGuide, "load") as load:
            self.assertIsNone(self.get_guide(mock.Mock()))
        load.assert_not_called()

    def test_turned_on_with_a_forced_tag(self):
        PARAMS.api.editorial_guide_tag = "2026-11-02"
        snomed = mock.Mock(get_release_date=mock.AsyncMock())
        with mock.patch.object(EditorialGuide, "load") as load:
            self.get_guide(snomed)
        load.assert_awaited_once_with(
            snomed.get_release_date.return_value,
            mock.sentinel.c,
            DEFAULT_GUIDE_CACHE_DIR,
            "2026-11-02",
            PARAMS.api.editorial_guide_repo,
        )

    def test_directory_can_be_set(self):
        self.addCleanup(
            setattr,
            PARAMS.api,
            "editorial_guide_dir",
            PARAMS.api.editorial_guide_dir,
        )
        snomed = mock.Mock(get_release_date=mock.AsyncMock())
        for setting, used in (
            (None, DEFAULT_GUIDE_CACHE_DIR),
            ("elsewhere/guide", "elsewhere/guide"),
        ):
            PARAMS.api.editorial_guide_dir = setting
            with mock.patch.object(EditorialGuide, "load") as load:
                self.get_guide(snomed)
            self.assertEqual(load.await_args.args[2], used)

    def test_failure_to_load_stops_preparation(self):
        snomed = mock.Mock(get_release_date=mock.AsyncMock())
        error = EditorialGuideError("down")
        with (
            mock.patch.object(EditorialGuide, "load", side_effect=error),
            self.assertRaises(EditorialGuideError),
        ):
            self.get_guide(snomed)


@unittest.skipUnless(HAVE_QT, "PyQt6 is not importable")
class TestGuideOptions(SettingsCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(
            []
        )

    def test_widgets_follow_and_set_the_settings(self):
        loop = asyncio.new_event_loop()
        self.addCleanup(loop.close)
        window = BouzygesWindow(loop)
        self.addCleanup(window.deleteLater)
        self.assertTrue(window.guide.enabled.isChecked())

        compress = window.guide.compress
        self.assertTrue(compress.isEnabled())
        self.assertFalse(compress.isChecked())
        compress.setChecked(True)
        self.assertTrue(PARAMS.api.editorial_guide_compress)

        window.guide.enabled.setChecked(False)
        self.assertFalse(compress.isEnabled())
        window.guide.tag_input.setText(" 2026-11-02 ")
        self.assertFalse(PARAMS.api.editorial_guide)
        self.assertEqual(PARAMS.api.editorial_guide_tag, "2026-11-02")
        window.guide.tag_input.setText("")
        self.assertIsNone(PARAMS.api.editorial_guide_tag)

        self.addCleanup(
            setattr,
            PARAMS.api,
            "editorial_guide_dir",
            PARAMS.api.editorial_guide_dir,
        )
        window.guide.dir_input.setText(" elsewhere ")
        self.assertEqual(PARAMS.api.editorial_guide_dir, "elsewhere")
        with mock.patch.object(
            QtWidgets.QFileDialog, "getExistingDirectory", return_value=""
        ):
            window.guide.dir_row.select()
        self.assertEqual(PARAMS.api.editorial_guide_dir, "elsewhere")
        window.guide.dir_input.setText("")
        self.assertIsNone(PARAMS.api.editorial_guide_dir)

        # A loaded configuration is shown
        PARAMS.api.editorial_guide = True
        PARAMS.api.editorial_guide_tag = "draft"
        window.load_pages()
        self.assertTrue(window.guide.enabled.isChecked())
        self.assertEqual(window.guide.tag_input.text(), "draft")


if __name__ == "__main__":
    unittest.main()
