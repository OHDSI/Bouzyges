"""Resuming a run from its history."""

import asyncio
import dataclasses
import datetime
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from bouzyges.core.bouzyges import Bouzyges
from bouzyges.core.worker import BouzygesWorker
from bouzyges.file_io import FileReader
from bouzyges.history import (
    HISTORY_FILE,
    SCHEMA_VERSION,
    Answers,
    Decision,
    History,
    Ref,
    RunHistory,
    reject_terms,
)
from bouzyges.history.lines import read_lines
from bouzyges.models import WrappedResult
from bouzyges.parameters import PARAMS, RunParameters
from bouzyges.prompt import OpenAIPromptFormat
from bouzyges.resume import ResumeError, load_resume
from bouzyges.utils.exceptions import BouzygesError
from tests.test_worker_attribute_refresh import (
    FakePrompter,
    FakeSnomed,
    make_worker,
)


class Mute(FakePrompter):
    """Fails at any question past the first `allowed` ones."""

    def __init__(self, allowed: int = 0):
        super().__init__()
        self.allowed = allowed
        self.asked = 0

    def _count(self):
        if self.asked == self.allowed:
            raise BouzygesError("no more answers")
        self.asked += 1

    async def prompt_supertype(self, *args):
        self._count()
        return await super().prompt_supertype(*args)

    async def prompt_attr_presence(self, *args, **kwargs):
        self._count()
        return await super().prompt_attr_presence(*args, **kwargs)

    async def prompt_attr_value(self, *args, **kwargs):
        self._count()
        return await super().prompt_attr_value(*args, **kwargs)

    async def prompt_subsumption(self, *args, **kwargs):
        self._count()
        return await super().prompt_subsumption(*args, **kwargs)


def primitive_snomed(**kwargs) -> FakeSnomed:
    """Asks the LLM about subsumption, too."""
    snomed = FakeSnomed(**kwargs)
    defined = snomed.get_concepts

    async def get_concepts(sctids):
        concepts = await defined(sctids)
        for concept in concepts.values():
            concept.defined = False
        return concepts

    snomed.get_concepts = get_concepts
    return snomed


class Directory(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.path = self.directory / HISTORY_FILE

    def llm(self) -> list[dict]:
        return [
            e
            for e in read_lines(str(self.path))
            if e["event"] == "decision" and e["by"] == "llm"
        ]


class TestReplay(Directory):
    async def attempt(self, prompter, **snomed):
        """One attempt at a job, replaying what the history holds."""
        worker = make_worker(primitive_snomed(**snomed), prompter)
        worker.history = History(str(self.path), "job")
        if self.path.exists():
            terms = RunHistory.load(str(self.path)).terms
            worker.answers = terms["job"].answers({"llm"})
        await worker._run(lambda w: None)
        return worker.portrait

    async def test_finished_job_is_replayed_without_questions(self):
        first = Mute(allowed=100)
        portrait = await self.attempt(first)
        replayed = await self.attempt(Mute())
        self.assertEqual(replayed.attributes, portrait.attributes)
        self.assertEqual(replayed.ancestor_anchors, portrait.ancestor_anchors)

    async def test_only_missing_questions_are_asked_at_every_resume(self):
        full = Mute(allowed=100)
        await self.attempt(full)
        self.path.unlink()

        total = 0
        for allowed in (2, 3):
            prompter = Mute(allowed)
            with self.assertRaises(BouzygesError):
                await self.attempt(prompter)
            total += prompter.asked
        last = Mute(allowed=100)
        await self.attempt(last)
        self.assertEqual(total + last.asked, full.asked)

    async def test_repeated_value_question(self):
        # A value is asked anew after its range changes
        first = Mute(allowed=100)
        portrait = await self.attempt(
            first, sub_domain=False, range_change=True
        )
        replayed = await self.attempt(
            Mute(), sub_domain=False, range_change=True
        )
        self.assertEqual(replayed.attributes, portrait.attributes)

    def test_answers_of_one_question_are_taken_in_turn(self):
        first, second = (
            Decision(
                "llm",
                "value",
                accepted,
                attribute=Ref(1),
                options=(3, 2),
            )
            for accepted in (True, False)
        )
        answers = Answers([first, second])
        taken = [
            answers.take("value", attribute=1, options=[2, 3]) for _ in range(3)
        ]
        self.assertEqual(taken, [first, second, None])


class TestHistoryLines(Directory):
    def test_cut_line_is_skipped_and_ended(self):
        self.path.write_bytes(b'{"event": "run"}\n{"event": "de\xc3')
        self.assertEqual(read_lines(str(self.path)), [{"event": "run"}])


class RunCase(Directory):
    """Runs of three terms, with the work on each replaced."""

    def setUp(self):
        super().setUp()
        self.addCleanup(PARAMS.update, PARAMS.model_dump())
        source = self.directory / "terms.tsv"
        source.write_text(
            "vocab\tcode\tterm\nv\t1\tgood\nv\t2\tbad\nv\t3\tlate\n"
        )
        PARAMS.update(RunParameters().model_dump())
        PARAMS.read.file = str(source)
        PARAMS.out_dir = str(self.directory)
        self.ran: list[str] = []
        self.during = lambda term: None
        self.anchors: dict = {}

    def snomed(self, release=None):
        snomed = mock.Mock()
        snomed.async_client.aclose = mock.AsyncMock()
        snomed.get_release_date = mock.AsyncMock(return_value=release)

        async def get_concepts(sctids):
            return {}

        snomed.get_concepts = get_concepts
        return snomed

    async def run_job(self, bad=(), resume=None) -> bool:
        reader = FileReader(PARAMS.read)
        reader.read()
        prompter = mock.Mock(model_id="model", min_attempts=3)
        prompter.prompt_format = OpenAIPromptFormat()
        job = Bouzyges(
            self.snomed(),
            prompter,
            reader.parse(),
            run_dir=str(self.directory),
            resume=resume,
        )

        async def run(worker, report_progress):
            term = worker.source_term
            self.ran.append(term)
            self.during(term)
            await asyncio.sleep(0)  # where a stopped run takes effect
            if term in bad:
                raise ValueError("no")
            result = WrappedResult(worker.portrait, self.anchors)
            return result

        with mock.patch.object(BouzygesWorker, "run", run):
            self.running = asyncio.create_task(job.run(lambda *_: None))
            return await self.running

    def cancel_at(self, term: str):
        """Stop the run, as the user does, when `term` is worked on."""

        def during(running: str) -> None:
            if running == term:
                self.running.cancel()

        return during

    def output(self) -> dict:
        return json.loads((self.directory / PARAMS.write.file).read_text())


class TestResumedRun(RunCase):
    async def test_done_terms_are_skipped_and_failures_replaced(self):
        await self.run_job(bad=("bad", "late"))
        resume = load_resume(str(self.directory))
        self.assertEqual(
            (len(resume.done), len(resume.failed), resume.pending), (1, 2, 0)
        )

        self.ran.clear()
        await self.run_job(bad=("late",), resume=resume)
        self.assertEqual(sorted(self.ran), ["bad", "late"])
        output = self.output()
        self.assertEqual(
            sorted(i["term"] for i in output["items"]), ["bad", "good"]
        )
        self.assertEqual([f["term"] for f in output["failed"]], ["late"])

        await self.run_job(resume=load_resume(str(self.directory)))
        self.assertNotIn("failed", self.output())
        self.assertEqual(len(self.output()["items"]), 3)
        with self.assertRaisesRegex(ResumeError, "Nothing is left"):
            load_resume(str(self.directory))
        headers = [e for e in read_lines(str(self.path)) if e["event"] == "run"]
        self.assertEqual(len(headers), 3)

    async def test_failures_of_a_table_are_replaced(self):
        PARAMS.format = "SCG"
        PARAMS.write.file = "out.tsv"
        await self.run_job(bad=("bad", "late"))
        failures = self.directory / "out.failed.tsv"
        await self.run_job(
            bad=("late",), resume=load_resume(str(self.directory))
        )
        rows = failures.read_text().splitlines()
        self.assertEqual(len(rows), 2)
        self.assertIn("late", rows[1])
        await self.run_job(resume=load_resume(str(self.directory)))
        self.assertFalse(failures.exists())

    async def test_cut_history_line_does_not_spoil_the_next(self):
        await self.run_job(bad=("bad",))
        with self.path.open("a") as f:
            f.write('{"event": "do')
        await self.run_job(resume=load_resume(str(self.directory)))
        self.assertEqual(
            load_resume(str(self.directory), allow_finished=True).remaining, 0
        )


class TestOutputFile(RunCase):
    """The output file is written whole, once no predicate is pending."""

    def setUp(self):
        super().setUp()
        PARAMS.run.max_concurrent_workers = 1  # one predicate after another
        self.out = self.directory / PARAMS.write.file

    async def test_nothing_is_written_while_predicates_run(self):
        seen = []
        self.during = lambda term: seen.append(self.out.exists())
        await self.run_job()
        self.assertEqual(seen, [False] * 3)
        self.assertEqual(len(self.output()["items"]), 3)

    async def test_stopped_run_with_pending_predicates_writes_nothing(self):
        self.during = self.cancel_at("bad")
        for earlier in (None, "from an earlier completion"):
            if earlier:
                self.out.write_text(earlier)
            with self.assertRaises(asyncio.CancelledError):
                await self.run_job()
            self.assertEqual(
                self.out.read_text() if self.out.exists() else None, earlier
            )

    async def test_stopped_retry_completes_the_run(self):
        await self.run_job(bad=("bad", "late"))
        self.out.unlink()
        self.during = self.cancel_at("late")
        with self.assertRaises(asyncio.CancelledError):
            await self.run_job(resume=load_resume(str(self.directory)))
        output = self.output()
        self.assertEqual(
            sorted(i["term"] for i in output["items"]), ["bad", "good"]
        )
        self.assertEqual([f["term"] for f in output["failed"]], ["late"])

    async def test_rejecting_leaves_the_file_until_the_next_completion(self):
        PARAMS.format = "SCG"
        PARAMS.write.file = "out.tsv"
        self.out = self.directory / PARAMS.write.file
        await self.run_job()
        written = self.out.read_text()
        reject_terms(str(self.path), set(RunHistory.load(str(self.path)).terms))
        self.assertEqual(self.out.read_text(), written)

        await self.run_job(
            bad=("good", "bad", "late"),
            resume=load_resume(str(self.directory)),
        )
        # Nothing is left of the results, and the table of failures appears
        self.assertFalse(self.out.exists())
        failures = self.directory / "out.failed.tsv"
        self.assertEqual(len(failures.read_text().splitlines()), 4)

    async def test_start_date_is_that_of_the_first_run(self):
        PARAMS.format = "CRS"
        PARAMS.write.file = "out.tsv"
        self.out = self.directory / PARAMS.write.file
        self.anchors = {1: "One"}
        await self.run_job(bad=("bad",))
        lines = self.path.read_text().splitlines()
        first = json.loads(lines[0]) | {"time": "2001-02-03T04:05:06+00:00"}
        self.path.write_text("\n".join([json.dumps(first), *lines[1:]]) + "\n")

        await self.run_job(resume=load_resume(str(self.directory)))
        rows = self.out.read_text().splitlines()[1:]
        self.assertEqual({r.split("\t")[5] for r in rows}, {"2001-02-03"})

    async def test_resume_writes_the_file_of_a_finished_run_anew(self):
        await self.run_job()
        written = self.out.read_text()
        for left_behind in (None, "spoilt"):
            if left_behind is None:
                self.out.unlink()
            else:
                self.out.write_text(left_behind)
            load_resume(str(self.directory), allow_finished=True).write_output()
            self.assertEqual(self.out.read_text(), written)

    async def test_history_only_writes_nothing(self):
        PARAMS.format = "history_only"
        self.assertTrue(await self.run_job())
        self.assertFalse(self.out.exists())

    async def test_unwritable_output_fails_the_run(self):
        self.out.mkdir()
        self.assertFalse(await self.run_job())


class TestRefusals(RunCase):
    def assert_refused(self, message: str):
        with self.assertRaisesRegex(ResumeError, message):
            load_resume(str(self.directory))

    def test_no_history(self):
        self.assert_refused("has no history.jsonl")

    def test_no_header(self):
        self.path.write_text('{"event": "ru')
        self.assert_refused("does not record")

    def test_config_that_no_longer_loads(self):
        header = {"event": "run", "format": SCHEMA_VERSION}
        self.path.write_text(json.dumps(header | {"config": {"gone": 1}}))
        self.assert_refused("no longer load")

    def test_another_schema_version(self):
        for fields, recorded in (
            ({"format": SCHEMA_VERSION + 1}, str(SCHEMA_VERSION + 1)),
            ({}, "(not recorded)"),
        ):
            with self.subTest(recorded=recorded):
                header = {"event": "run", "config": {}} | fields
                self.path.write_text(json.dumps(header))
                with self.assertRaises(ResumeError) as refusal:
                    load_resume(str(self.directory))
                message = str(refusal.exception)
                self.assertIn(f"schema version {recorded},", message)
                self.assertIn(f"schema version {SCHEMA_VERSION}.", message)
                self.assertIn("Start a new run", message)

    async def test_input_with_repeated_codes(self):
        await self.run_job(bad=("bad",))
        source = Path(PARAMS.read.file)
        source.write_text(source.read_text() + "v\t1\tother\n")
        self.assert_refused("vocab 'v' code '1'")

    async def test_missing_input(self):
        await self.run_job(bad=("bad",))
        Path(PARAMS.read.file).unlink()
        self.assert_refused("Could not read the input")

    async def test_recorded_settings_are_applied(self):
        PARAMS.llm.model_id = "recorded"
        await self.run_job(bad=("bad",))
        source = PARAMS.read.file
        PARAMS.update(RunParameters().model_dump())
        load_resume(str(self.directory)).apply()
        self.assertEqual(PARAMS.llm.model_id, "recorded")
        self.assertEqual(PARAMS.read.file, source)

    async def test_another_snomed_release(self):
        await self.run_job(bad=("bad",))
        resume = load_resume(str(self.directory))
        await resume.check_release(self.snomed())
        with self.assertRaisesRegex(ResumeError, "new run"):
            await resume.check_release(self.snomed(datetime.date(2026, 12, 1)))


class TestSchemaVersion(unittest.TestCase):
    """\
A resumed run asks its remaining questions with the default prompts of the
installed version, so they are part of the schema.
"""

    # Of the default prompts, by the schema version that came with them
    PROMPTS = {
        1: "f29f44e18fb6ac96e3faa02bbe103a34f24fbddeeddac24a319ecce9ff184d9e",
        2: "924262b4480dcdb1dab7a7bdf2ad73c3323c724745b19e5840bb573aabed064c",
        3: "a1420ff275f3c467862c20e79855977181e75a1b959aa7921d5396907ba46c37",
        4: "a1420ff275f3c467862c20e79855977181e75a1b959aa7921d5396907ba46c37",
    }

    def test_default_prompts_are_those_of_the_schema_version(self):
        default = OpenAIPromptFormat()
        prompts = {
            "templates": {
                name: [dict(message) for message in template]
                for name, template in default.templates.items()
            },
            "words": dataclasses.asdict(default.words),
            "api_options": dict(default.default_api_options),
        }
        text = json.dumps(prompts, sort_keys=True)
        digest = hashlib.sha256(text.encode()).hexdigest()
        self.assertEqual(
            digest,
            self.PROMPTS.get(SCHEMA_VERSION),
            "The default prompts are not those of schema version "
            f"{SCHEMA_VERSION}: raise SCHEMA_VERSION in bouzyges/history/lines.py "
            "and add the new hash here, so that runs made with the old "
            "prompts are not resumed with the new ones",
        )


if __name__ == "__main__":
    unittest.main()
