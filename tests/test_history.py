"""The history of a run."""

import asyncio
import json
import httpx2
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from frozendict import frozendict

from bouzyges.core.bouzyges import Bouzyges
from bouzyges.core.worker import BouzygesWorker
from bouzyges.history import HISTORY_FILE, SCHEMA_VERSION, History
from bouzyges.models import SemanticPortrait, WrappedResult
from bouzyges.parameters import PARAMS, LLMParameters, OutputParameters
from bouzyges.prompt import OpenAIPromptFormat
from bouzyges.prompter import OpenAIPrompter
from bouzyges.utils.exceptions import OutputError
from tests.test_worker_attribute_refresh import (
    BASE_ATTR,
    DISEASE,
    FINDING,
    LEAF,
    FakePrompter,
    FakeSnomed,
    make_worker,
)


class HistoryCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.path = self.directory / HISTORY_FILE

    def events(self, *kinds: str) -> list[dict]:
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        events = [json.loads(line) for line in lines]
        return [e for e in events if not kinds or e["event"] in kinds]


class TestHistory(HistoryCase):
    def test_events_are_appended_as_lines(self):
        history = History(str(self.path))
        history.write("run", model="m")
        history.for_job("abc").decision("llm", "attribute", False)
        first, second = self.events()
        self.assertEqual((first["event"], first["model"]), ("run", "m"))
        self.assertNotIn("job", first)
        self.assertEqual((second["job"], second["accepted"]), ("abc", False))
        self.assertIn("time", second)

    def test_unwritable_history_is_an_output_error(self):
        with self.assertRaises(OutputError):
            History(str(self.directory / "absent" / "h")).write("run")

    def test_output_can_not_take_the_name_of_the_history(self):
        with self.assertRaises(ValueError):
            OutputParameters(file=HISTORY_FILE)


class TestDecisions(HistoryCase):
    async def decisions(
        self, prompter=None, snomed=None, rules=True
    ) -> list[dict]:
        worker = make_worker(snomed or FakeSnomed(), prompter or FakePrompter())
        worker.history = History(str(self.path), "job", rules=rules)
        await worker._run(lambda w: None)
        return self.events("decision")

    async def test_llm_answers_with_concept_and_parents(self):
        decisions = await self.decisions(FakePrompter(present=(BASE_ATTR,)))
        llm = [d for d in decisions if d["by"] == "llm"]
        self.assertEqual({d["job"] for d in llm}, {"job"})
        self.assertEqual(llm[0]["question"], "supertype")
        self.assertEqual(llm[0]["concept"]["id"], FINDING)
        attributes = {
            d["attribute"]["id"]: d["accepted"]
            for d in llm
            if d["question"] == "attribute"
        }
        self.assertTrue(attributes[BASE_ATTR])
        value = next(d for d in llm if d["question"] == "value")
        self.assertEqual(value["attribute"]["id"], BASE_ATTR)
        self.assertTrue(value["accepted"])

    async def test_asked_supertype_has_the_anchor_it_is_under(self):
        snomed = FakeSnomed()

        async def primitive(sctids):
            concepts = await FakeSnomed.get_concepts(snomed, sctids)
            for concept in concepts.values():
                concept.defined = False
            return concepts

        snomed.get_concepts = primitive
        worker = make_worker(snomed, FakePrompter())
        worker.history = History(str(self.path), "job")
        await worker._run(lambda w: None)
        asked = {
            d["concept"]["id"]: d["parents"]
            for d in self.events("decision")
            if d["question"] == "supertype"
        }
        self.assertEqual(asked[DISEASE], [FINDING])
        self.assertEqual(asked[LEAF], [DISEASE])

    def rules(self, decisions) -> dict[str, list[dict]]:
        reasons: dict[str, list[dict]] = {}
        for decision in decisions:
            if decision["by"] == "rule":
                reasons.setdefault(decision["reason"], []).append(decision)
        return reasons

    async def test_attribute_match_accepts_a_defined_child(self):
        matched = self.rules(await self.decisions())["attribute_match"]
        self.assertEqual(
            [(d["concept"]["id"], d["parents"]) for d in matched],
            [(DISEASE, [FINDING]), (LEAF, [DISEASE])],
        )
        self.assertTrue(all(d["accepted"] for d in matched))

    async def test_redundant_ancestors_and_missing_values(self):
        snomed = FakeSnomed()
        snomed.get_attribute_values = mock.AsyncMock(return_value={})

        async def remove(portrait):
            portrait.ancestor_anchors.discard(FINDING)

        snomed.remove_redundant_ancestors = remove
        reasons = self.rules(await self.decisions(snomed=snomed))
        [redundant] = reasons["redundant_ancestor"]
        self.assertEqual(redundant["concept"]["id"], FINDING)
        self.assertEqual(reasons["no_values"][0]["attribute"]["id"], BASE_ATTR)

    async def test_descendants_of_rejected_concepts_and_mismatches(self):
        snomed = FakeSnomed()

        async def reject_all(children, bad_parents):
            return set()

        snomed.filter_bad_descendants = reject_all
        reasons = self.rules(await self.decisions(snomed=snomed))
        [pruned] = reasons["descendant_of_rejected"]
        self.assertEqual(
            (pruned["concept"]["id"], pruned["parents"]), (DISEASE, [FINDING])
        )

        self.path.unlink()
        snomed = FakeSnomed()

        async def never(child, portrait):
            return False

        snomed.check_inferred_subsumption = never
        reasons = self.rules(await self.decisions(snomed=snomed))
        self.assertEqual(
            reasons["attribute_mismatch"][0]["concept"]["id"], DISEASE
        )

    async def test_value_dropped_out_of_range(self):
        snomed = FakeSnomed(range_change=True)

        async def never_within(value, parent):
            return False

        snomed.is_concept_descendant_of = never_within
        reasons = self.rules(await self.decisions(snomed=snomed))
        self.assertEqual(
            reasons["out_of_range"][0]["attribute"]["id"], BASE_ATTR
        )

    async def test_rules_turned_off(self):
        decisions = await self.decisions(rules=False)
        self.assertEqual({d["by"] for d in decisions}, {"llm"})


class TestLlmDetail(HistoryCase):
    def prompter(self) -> OpenAIPrompter:
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "key"}):
            prompter = OpenAIPrompter(
                llm_parameters=LLMParameters(),
                cache_db=None,
                prompt_format=OpenAIPromptFormat(),
                http_client=httpx2.AsyncClient(),
                repeat_prompts=1,
                model="model",
            )

        def completion(text):
            message = mock.Mock(content=text)
            return mock.Mock(choices=[mock.Mock(message=message)], usage=None)

        prompter._get_completion = mock.AsyncMock(
            side_effect=[completion("no idea"), completion("[AYE]")]
        )
        return prompter

    async def ask(self, **settings) -> list[dict]:
        history = History(str(self.path), "job", **settings)
        with history.current():
            self.assertTrue(
                await self.prompter().prompt_attr_presence("term", "Site")
            )
        return self.events()

    async def test_every_answer_and_the_vote(self):
        first, second, vote = await self.ask(llm_detail=True)
        self.assertEqual(
            [first["response"], second["response"]], ["no idea", "[AYE]"]
        )
        self.assertEqual(first["job"], "job")
        self.assertIn("Site", json.dumps(first["messages"]))
        self.assertFalse(first["cached"])
        self.assertEqual(
            (vote["event"], vote["answer"], vote["votes"]),
            ("llm_vote", True, {"True": 1}),
        )

    async def test_off_by_default(self):
        self.assertEqual(await self.ask(), [])


class TestTerminalEvents(HistoryCase):
    def job(self, *terms: str) -> Bouzyges:
        snomed = mock.Mock()
        snomed.async_client.aclose = mock.AsyncMock()
        snomed.get_release_date = mock.AsyncMock(return_value=None)
        prompter = mock.Mock(model_id="model", min_attempts=3)
        portraits = [
            SemanticPortrait(t, ["left"], frozendict(vocab="v", code=t))
            for t in terms
        ]
        return Bouzyges(
            snomed, prompter, portraits, run_dir=str(self.directory)
        )

    async def run_job(self, job, run) -> None:
        with mock.patch.object(BouzygesWorker, "run", run):
            await job.run(lambda *_: None)

    async def test_header_jobs_and_outcomes(self):
        async def run(worker, report_progress):
            if worker.source_term == "bad":
                raise ValueError("no")
            worker.portrait.ancestor_anchors.add(DISEASE)
            return WrappedResult(worker.portrait, {DISEASE: "Disease"})

        job = self.job("good", "bad")
        await self.run_job(job, run)
        header = self.events()[0]
        self.assertEqual(header["event"], "run")
        self.assertEqual(header["model"], "model")
        self.assertEqual(header["format"], SCHEMA_VERSION)
        self.assertIsNone(header["snomed_release"])
        self.assertEqual(header["run"], self.directory.name)
        self.assertIn("app_version", header)
        self.assertNotIn("env", header["config"])

        jobs = {e["job"]: e for e in self.events("job")}
        self.assertEqual(list(jobs), list(job.portraits))
        first = next(iter(jobs.values()))
        self.assertEqual(
            (first["vocab"], first["code"], first["term"], first["context"]),
            ("v", "good", "good", ["left"]),
        )
        ended = {
            jobs[e["job"]]["term"]: e
            for e in self.events("done", "failed", "stopped")
        }
        self.assertEqual(ended["good"]["event"], "done")
        self.assertEqual(
            ended["good"]["anchors"], [{"id": DISEASE, "term": "Disease"}]
        )
        self.assertEqual(ended["bad"]["error"], "ValueError: no")

    async def test_cancelled_terms_are_stopped(self):
        async def hang(worker, report_progress):
            await asyncio.Event().wait()

        with mock.patch.object(PARAMS.run, "max_concurrent_workers", 1):
            running = asyncio.create_task(
                self.run_job(self.job("a", "b"), hang)
            )
            await asyncio.sleep(0.05)
            running.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await running
        stopped = self.events("stopped")
        self.assertEqual(len(stopped), 2)
        self.assertEqual({e["reason"] for e in stopped}, {"cancelled"})

    async def test_abandoned_terms_are_stopped(self):
        async def run(worker, report_progress):
            raise OutputError("disk full")

        await self.run_job(self.job("a", "b"), run)
        stopped = self.events("stopped")
        self.assertEqual(len(stopped), 2)
        self.assertEqual({e["reason"] for e in stopped}, {"aborted"})

    async def test_turned_off(self):
        async def run(worker, report_progress):
            raise ValueError("no")

        with mock.patch.object(PARAMS.history, "enabled", False):
            await self.run_job(self.job("a"), run)
        self.assertFalse(self.path.exists())


if __name__ == "__main__":
    unittest.main()
