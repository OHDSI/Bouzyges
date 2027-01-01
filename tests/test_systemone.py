"""\
System One: its client, the cascade to the LLM, and runs that use it, all
against a fake server.
"""

import json
import logging
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx2

from bouzyges.core.bouzyges import Bouzyges
from bouzyges.decider import (
    ATTRIBUTE,
    SUBSUMPTION,
    SUPERTYPE,
    VALUE,
    CascadeDecider,
    LLMDecider,
    Question,
)
from bouzyges.file_io import FileReader
from bouzyges.history.lines import read_lines as read_history
from bouzyges.parameters import PARAMS, RunParameters, SystemOneParameters
from bouzyges.prompt import OpenAIPromptFormat
from bouzyges.resume import load_resume
from bouzyges.history import (
    HISTORY_FILE,
    RunHistory,
    ACCEPTED_LLM,
    ACCEPTED_S1,
    REJECTED_S1,
)
from bouzyges.systemone import (
    TOKEN_MARGIN,
    AnswerCache,
    SystemOneClient,
    estimate_tokens,
)
from bouzyges.utils.exceptions import (
    BouzygesError,
    SystemOneError,
    SystemOneUnavailableError,
)
from bouzyges.utils.types import EscapeHatch
from tests.env_support import isolate_environment
from tests.test_worker_attribute_refresh import FakePrompter
from tests.test_resume import primitive_snomed


class Server:
    """\
A System One that answers with the probabilities given for a text found in the
instructions, else surely: "yes", and the first option.
"""

    def __init__(self, nouls=None, choices=None):
        self.nouls: dict[str, float] = nouls or {}
        self.choices: dict[str, dict[str, float]] = choices or {}
        self.bodies: list[dict] = []
        self.headers: list[str] = []
        self.status: int | None = None
        # Turns down requests from this one on
        self.fail_from: int | None = None
        self.listed = ["jev", "jev-latest"]
        # Addresses asked for a list, or about a key
        self.gets: list[str] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.headers.append(request.headers["authorization"])
        if request.method == "GET":
            self.gets.append(str(request.url))
            if self.status:
                return httpx2.Response(self.status, json={"detail": "no"})
            models = [{"name": name} for name in self.listed]
            return httpx2.Response(200, json={"models": models})
        body = json.loads(request.content)
        self.bodies.append(body)
        if self.fail_from is not None and len(self.bodies) >= self.fail_from:
            return httpx2.Response(401, json={"detail": "no"})
        if self.status:
            return httpx2.Response(self.status, json={"detail": "no"})
        answers = {
            name: self.answer(question)
            for name, question in body["questions"].items()
        }
        return httpx2.Response(
            200,
            json={"answers": answers, "usage": {"input_tokens": 100}},
        )

    def answer(self, question: dict) -> dict:
        text = question.get("instructions", "")
        if question["type"] == "noul":
            found = (p for part, p in self.nouls.items() if part in text)
            return {"noul": next(found, 0.99)}
        options = list(question["criteria"])
        found = (p for part, p in self.choices.items() if part in text)
        probabilities = next(found, None) or {
            option: 0.97 if option == options[0] else 0.01 for option in options
        }
        # Without `confidence`, which is not relied on
        return {
            "choice": max(probabilities, key=probabilities.get),
            "probabilities": probabilities,
        }

    def asked(self) -> list[str]:
        return [
            question["instructions"]
            for body in self.bodies
            for question in body["questions"].values()
        ]


# The first entry domain by name is one the fake SNOMED can not describe
FINDING = {"closest supertype": {"Finding": 0.97, "Event": 0.01}}


class Llm(FakePrompter):
    """Records what gets past System One."""

    model_id = "model"
    min_attempts = 1
    prompt_format = OpenAIPromptFormat()

    def __init__(self, yes=True, value=None):
        super().__init__()
        self.yes = yes
        self.value = value
        self.asked: list[tuple] = []

    async def check_connection(self):
        return None

    async def prompt_supertype(self, term, decode, *args):
        self.asked.append(("supertype", sorted(decode)))
        return "Finding"

    async def prompt_attr_presence(self, term, attribute, *args, **kwargs):
        self.asked.append(("attribute", attribute))
        return self.yes

    async def prompt_attr_value(self, term, attribute, options, *a, **kw):
        options = list(options)
        self.asked.append(("value", sorted(options)))
        return self.value or options[0]

    async def prompt_subsumption(self, term, prospective_supertype, **kwargs):
        self.asked.append(("subsumption", prospective_supertype))
        return self.yes


def client_of(server, cache=None) -> SystemOneClient:
    return SystemOneClient(
        "http://s1.test/v1/systemone",
        "jev",
        "secret",
        httpx2.AsyncClient(transport=httpx2.MockTransport(server)),
        5,
        cache,
    )


def cascade_of(server, llm, cache=None, **parameters) -> CascadeDecider:
    return CascadeDecider(
        client_of(server, cache),
        LLMDecider(llm),
        SystemOneParameters(enabled=True, **parameters),
    )


async def verdicts(decider, *questions) -> list:
    found = [None] * len(questions)
    async for index, verdict in decider.decide("term", "ctx", questions):
        found[index] = verdict
    return found


NOUL = {"type": "noul", "instructions": "Is it?"}


class TestClient(unittest.IsolatedAsyncioTestCase):
    async def test_request_and_usage(self):
        server = Server()
        client = client_of(server)
        answers = await client.ask({"term": "t"}, {"a": NOUL})
        self.assertEqual(answers, {"a": {"noul": 0.99}})
        self.assertEqual(server.headers, ["Bearer secret"])
        self.assertEqual(
            server.bodies,
            [
                {
                    "model": "jev",
                    "state": {"term": "t"},
                    "questions": {"a": NOUL},
                }
            ],
        )
        self.assertEqual((client.requests, client.input_tokens), (1, 100))

    async def test_answers_are_cached_by_question(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = AnswerCache(os.path.join(directory, "cache.db"))
            server = Server()
            client = client_of(server, cache)
            other = {"type": "noul", "instructions": "Is it not?"}
            await client.ask("state", {"a": NOUL})
            # Under another name and beside a new one
            answers = await client.ask("state", {"x": NOUL, "y": other})
            self.assertEqual(list(server.bodies[1]["questions"]), ["y"])
            self.assertEqual(set(answers), {"x", "y"})
            await client.ask("another state", {"a": NOUL})
            self.assertEqual(len(server.bodies), 3)

    async def test_overload_is_retried_then_stops(self):
        for status in (429, 529, 503):
            server = Server()
            server.status = status
            with mock.patch("asyncio.sleep", mock.AsyncMock()):
                with self.assertRaises(SystemOneUnavailableError):
                    await client_of(server).ask("s", {"a": NOUL})
            self.assertGreater(len(server.bodies), 1, status)

    async def test_rejected_key_is_not_retried(self):
        server = Server()
        server.status = 401
        with self.assertRaises(SystemOneUnavailableError):
            await client_of(server).ask("s", {"a": NOUL})
        self.assertEqual(len(server.bodies), 1)

    async def test_rejected_request_fails_the_term_only(self):
        server = Server()
        server.status = 422
        with self.assertRaises(SystemOneError) as raised:
            await client_of(server).ask("s", {"a": NOUL})
        self.assertNotIsInstance(raised.exception, SystemOneUnavailableError)

    async def test_check_lists_models_and_asks_nothing(self):
        server = Server()
        self.assertIsNone(await client_of(server).check_connection())
        self.assertEqual(server.gets, ["http://s1.test/v1/models"])
        self.assertEqual(server.headers, ["Bearer secret"])
        self.assertEqual(server.bodies, [])

    async def test_check_stops_at_an_unknown_model_or_key(self):
        server = Server()
        server.listed = ["other"]
        with self.assertRaisesRegex(SystemOneUnavailableError, "other"):
            await client_of(server).check_connection()
        for status in (401, 404):
            server.status = status
            with self.assertRaises(SystemOneUnavailableError):
                await client_of(server).check_connection()
        # What can not be told is only warned of
        server.status = 405
        self.assertIn("not checked", await client_of(server).check_connection())
        server.status, server.listed = None, []
        self.assertIn("not checked", await client_of(server).check_connection())

    async def test_check_of_openrouter(self):
        asked = []

        def openrouter(request: httpx2.Request) -> httpx2.Response:
            asked.append((request.method, str(request.url)))
            if request.url.path.endswith("/key"):
                return httpx2.Response(200, json={"data": {}})
            decides = {"output_modalities": ["decisions"]}
            writes = {"output_modalities": ["text"]}
            models = [
                {"id": "~typesafe/jev-latest", "architecture": decides},
                {"id": "some/writer", "architecture": writes},
            ]
            return httpx2.Response(200, json={"data": models})

        client = client_of(openrouter)
        client.endpoint = "https://openrouter.ai/api/v1/systemone"
        client.model = "typesafe/jev-latest"
        self.assertIsNone(await client.check_connection())
        self.assertEqual(
            asked,
            [
                ("GET", "https://openrouter.ai/api/v1/key"),
                (
                    "GET",
                    "https://openrouter.ai/api/v1/models?output_modalities=all",
                ),
            ],
        )
        client.model = "jev-latest"
        with self.assertRaises(SystemOneUnavailableError) as raised:
            await client.check_connection()
        self.assertNotIn("writer", str(raised.exception))

    async def test_unreadable_replies(self):
        for reply in (
            httpx2.Response(200, text="<html>"),
            httpx2.Response(200, json={"answers": {}}),
            httpx2.Response(200, json={"answers": {"a": {"noul": "yes"}}}),
        ):
            client = client_of(lambda _: reply)
            with self.assertRaises(SystemOneUnavailableError):
                await client.ask("s", {"a": NOUL})


class TestCascade(unittest.IsolatedAsyncioTestCase):
    async def test_noul_band(self):
        nouls = {"'low'": 0.2, "'mid'": 0.5, "'high'": 0.8}
        server, llm = Server(nouls=nouls), Llm(yes=False)
        found = await verdicts(
            cascade_of(server, llm),
            *(Question(ATTRIBUTE, name) for name in ("low", "mid", "high")),
        )
        self.assertEqual(
            [(v.answer, v.by) for v in found],
            [(False, "s1"), (False, "llm"), (True, "s1")],
        )
        self.assertEqual(found[1].s1, {"noul": 0.5})
        self.assertEqual(llm.asked, [("attribute", "mid")])
        # All in one request
        self.assertEqual(len(server.bodies), 1)
        self.assertEqual(server.bodies[0]["state"]["term"], "term")

    async def test_thresholds_apply_to_cached_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = AnswerCache(os.path.join(directory, "cache.db"))
            server, llm = Server(nouls={"'x'": 0.7}), Llm(yes=False)
            question = Question(SUBSUMPTION, "x")
            for accept, by in ((0.8, "llm"), (0.6, "s1")):
                decider = cascade_of(server, llm, cache, noul_accept=accept)
                (verdict,) = await verdicts(decider, question)
                self.assertEqual(verdict.by, by)
            self.assertEqual(len(server.bodies), 1)

    async def choice(self, probabilities, fits=0.99, **parameters):
        llm = Llm(value=EscapeHatch.WORD)
        server = Server(
            nouls={"Does any": fits}, choices={"Choose": probabilities}
        )
        (verdict,) = await verdicts(
            cascade_of(server, llm, **parameters),
            Question(VALUE, "site", list(probabilities)),
        )
        return verdict, llm.asked

    async def test_clear_leader_is_taken(self):
        verdict, asked = await self.choice({"a": 0.9, "b": 0.05, "c": 0.05})
        self.assertEqual((verdict.answer, verdict.by, asked), ("a", "s1", []))

    async def test_close_options_go_to_the_llm_alone(self):
        verdict, asked = await self.choice({"a": 0.5, "b": 0.4, "c": 0.1})
        self.assertEqual(asked, [("value", ["a", "b"])])
        self.assertEqual(verdict.by, "llm")
        # It may refuse them
        self.assertEqual(verdict.answer, EscapeHatch.WORD)

    async def test_weak_leader_goes_alone(self):
        _, asked = await self.choice({"a": 0.5, "b": 0.25, "c": 0.25})
        self.assertEqual(asked, [("value", ["a"])])

    async def test_nothing_fits_stands(self):
        verdict, asked = await self.choice({"a": 0.9, "b": 0.1}, fits=0.1)
        self.assertEqual((verdict.by, asked), ("s1", []))
        self.assertIsInstance(verdict.answer, EscapeHatch)

    async def test_doubtful_fit_goes_to_the_llm(self):
        verdict, asked = await self.choice({"a": 0.9, "b": 0.1}, fits=0.5)
        self.assertEqual(asked, [("value", ["a"])])
        self.assertEqual(verdict.s1["fits"], 0.5)

    async def test_entry_domain_offers_all_and_no_refusal(self):
        server = Server(choices={"supertype": {"Event": 0.5, "Finding": 0.5}})
        llm = Llm()
        options = {"Finding": 1, "Event": 2}
        (verdict,) = await verdicts(
            cascade_of(server, llm), Question(SUPERTYPE, options=options)
        )
        self.assertEqual(llm.asked, [("supertype", ["Event", "Finding"])])
        self.assertEqual(verdict.by, "llm")
        self.assertEqual(len(server.bodies[0]["questions"]), 1)

    async def test_too_many_options_go_to_the_llm(self):
        server, llm = Server(), Llm()
        options = [f"option {i:03}" for i in range(256)]
        (verdict,) = await verdicts(
            cascade_of(server, llm), Question(VALUE, "site", options)
        )
        self.assertEqual(server.bodies, [])
        self.assertEqual(llm.asked, [("value", options)])
        self.assertEqual((verdict.by, verdict.s1), ("llm", None))

    async def test_every_question_is_announced_once(self):
        server, asked = Server(nouls={"'doubtful'": 0.5}), []
        questions = [
            Question(ATTRIBUTE, "doubtful"),
            Question(ATTRIBUTE, "sure"),
            Question(ATTRIBUTE, "long", note="word " * 40_000),
        ]
        async for _ in cascade_of(server, Llm()).decide(
            "term", None, questions, asked.append
        ):
            pass
        self.assertEqual(sorted(asked), [0, 1, 2])

    async def test_long_batches_are_split(self):
        server, llm = Server(nouls={"Does any": 0.99}), Llm()
        questions = [Question(VALUE, f"site {i}", ["a", "b"]) for i in range(5)]
        alone = cascade_of(server, llm)._requests("0", "term", questions[0])
        pair = sum(estimate_tokens({k: v}) for k, v in alone.items())
        # Room for two questions with their companions, not for three
        limit = (estimate_tokens({"term": "term"}) + 2.5 * pair) / TOKEN_MARGIN
        sent_at = []
        with mock.patch("bouzyges.decider.REQUEST_TOKEN_LIMIT", limit):
            async for index, verdict in cascade_of(server, llm).decide(
                "term", None, questions
            ):
                sent_at.append((index, verdict.by, len(server.bodies)))
        self.assertEqual(
            [list(body["questions"]) for body in server.bodies],
            [
                ["0", "0_fits", "1", "1_fits"],
                ["2", "2_fits", "3", "3_fits"],
                ["4", "4_fits"],
            ],
        )
        # Every verdict is there before the next request is made
        self.assertEqual(sent_at, [(i, "s1", i // 2 + 1) for i in range(5)])

    async def test_question_too_long_for_system_one_goes_to_the_llm(self):
        server, llm = Server(), Llm()
        long = Question(ATTRIBUTE, "long", note="word " * 40_000)
        found = await verdicts(
            cascade_of(server, llm), long, Question(ATTRIBUTE, "short")
        )
        self.assertEqual([v.by for v in found], ["llm", "s1"])
        self.assertEqual(llm.asked, [("attribute", "long")])
        self.assertEqual(list(server.bodies[0]["questions"]), ["1"])

    async def test_settled_answers_come_before_the_llm_is_asked(self):
        class Failing(Llm):
            async def prompt_attr_presence(self, *args, **kwargs):
                raise BouzygesError("LLM is down")

        server = Server(nouls={"'doubtful'": 0.5})
        found = []
        with self.assertRaises(BouzygesError):
            async for index, _ in cascade_of(server, Failing()).decide(
                "term",
                None,
                [
                    Question(ATTRIBUTE, "doubtful"),
                    Question(ATTRIBUTE, "sure"),
                ],
            ):
                found.append(index)
        self.assertEqual(found, [1])


class TestRun(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.addCleanup(PARAMS.update, PARAMS.model_dump())
        source = self.directory / "terms.tsv"
        source.write_text("vocab\tcode\tterm\nv\t1\tsome term\n")
        PARAMS.update(RunParameters().model_dump())
        PARAMS.read.file = str(source)
        PARAMS.out_dir = str(self.directory)
        PARAMS.s1.enabled = True

    async def run_job(self, server, llm, resume=None):
        reader = FileReader(PARAMS.read)
        reader.read()
        snomed = primitive_snomed()
        snomed.async_client = mock.Mock(aclose=mock.AsyncMock())
        snomed.get_release_date = mock.AsyncMock(return_value=None)
        job = Bouzyges(
            snomed,
            llm,
            reader.parse(),
            run_dir=str(self.directory),
            resume=resume,
            decider=cascade_of(server, llm),
        )
        done = await job.run(lambda *_: None)
        return job, done

    def events(self, event="decision") -> list[dict]:
        path = str(self.directory / HISTORY_FILE)
        return [e for e in read_history(path) if e["event"] == event]

    def view(self):
        view = RunHistory.load(str(self.directory / HISTORY_FILE))
        (term,) = view.terms.values()
        return term.latest

    async def test_run_with_an_escalation(self):
        # The presence of an attribute is in doubt, and the subsumption of Leaf
        server = Server(
            nouls={"'Base attribute' be": 0.5, "concept 'Leaf'": 0.05},
            choices=FINDING,
        )
        llm = Llm()
        job, done = await self.run_job(server, llm)
        self.assertTrue(done)
        self.assertEqual(llm.asked, [("attribute", "Base attribute")])
        by = {
            (e["question"], e["by"]) for e in self.events() if e["by"] != "rule"
        }
        self.assertEqual(
            by,
            {
                ("supertype", "s1"),
                ("attribute", "llm"),
                ("attribute", "s1"),
                ("value", "s1"),
            },
        )
        header = self.events("run")[0]
        self.assertEqual(header["s1"]["model"], "jev")
        self.assertTrue(header["config"]["s1"]["enabled"])
        self.assertNotIn("secret", json.dumps(header))
        states = {node.state for node in self.view().nodes.values()}
        self.assertLessEqual({ACCEPTED_S1, REJECTED_S1}, states)
        self.assertNotIn(ACCEPTED_LLM, states)
        # Offered the full list, recorded as such
        walk = next(e for e in self.events() if e["question"] == "value")
        self.assertEqual(len(walk["options"]), 1)
        self.assertIn("probabilities", walk["s1"])

    async def test_outage_stops_the_run_and_resume_replays(self):
        nouls = {"'Base attribute' be": 0.5, "concept 'Leaf'": 0.05}
        broken = Server(nouls, FINDING)
        broken.fail_from = 3
        first = Llm()
        with self.assertLogs("Bouzyges", logging.ERROR):
            _, done = await self.run_job(broken, first)
        self.assertFalse(done)
        self.assertEqual(self.events("failed"), [])
        (stopped,) = self.events("stopped")
        self.assertEqual(stopped["reason"], "aborted")
        recorded = [e for e in self.events() if e["by"] != "rule"]
        self.assertEqual({e["by"] for e in recorded}, {"s1", "llm"})

        server, llm = Server(nouls, FINDING), Llm()
        _, done = await self.run_job(
            server, llm, resume=load_resume(str(self.directory))
        )
        self.assertTrue(done)
        # Neither model is asked anything again
        self.assertEqual(llm.asked, [])
        self.assertNotIn("closest supertype", " ".join(server.asked()))
        replayed = [e for e in self.events() if e.get("replayed")]
        self.assertEqual(
            [(e["question"], e["by"], e.get("s1")) for e in replayed],
            [(e["question"], e["by"], e.get("s1")) for e in recorded],
        )
        self.assertIn(
            REJECTED_S1, {n.state for n in self.view().nodes.values()}
        )

    async def test_llm_only_run_records_no_scores(self):
        llm = Llm()
        PARAMS.s1.enabled = False
        reader = FileReader(PARAMS.read)
        reader.read()
        snomed = primitive_snomed()
        snomed.async_client = mock.Mock(aclose=mock.AsyncMock())
        snomed.get_release_date = mock.AsyncMock(return_value=None)
        job = Bouzyges(snomed, llm, reader.parse(), run_dir=str(self.directory))
        self.assertTrue(await job.run(lambda *_: None))
        decisions = [e for e in self.events() if e["by"] != "rule"]
        self.assertEqual({e["by"] for e in decisions}, {"llm"})
        self.assertFalse(any("s1" in e for e in decisions))
        self.assertIsNone(self.events("run")[0]["s1"])


class TestSettings(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.addCleanup(PARAMS.update, PARAMS.model_dump())
        isolate_environment(self)
        PARAMS.update(RunParameters().model_dump())

    async def test_can_be_turned_off(self):
        PARAMS.s1.enabled = False
        self.assertIsNone(await Bouzyges.get_decider(None, Llm()))

    async def test_key_is_required(self):
        PARAMS.s1.enabled = True
        with self.assertRaisesRegex(BouzygesError, "S1_API_KEY"):
            await Bouzyges.get_decider(None, Llm())

    async def test_endpoint_and_key_from_the_environment(self):
        PARAMS.s1.enabled = True
        PARAMS.run.cache_db = None
        server = Server()
        env = {"S1_API_KEY": "k", "S1_ENDPOINT": "http://env.test/s1"}
        async with httpx2.AsyncClient(
            transport=httpx2.MockTransport(server)
        ) as http:
            with mock.patch.dict(os.environ, env):
                decider = await Bouzyges.get_decider(http, Llm())
        self.assertEqual(decider.describe()["endpoint"], env["S1_ENDPOINT"])
        self.assertEqual(server.headers, ["Bearer k"])

    def test_thresholds_are_in_order(self):
        with self.assertRaises(ValueError):
            SystemOneParameters(noul_reject=0.9, noul_accept=0.1)


if __name__ == "__main__":
    unittest.main()
