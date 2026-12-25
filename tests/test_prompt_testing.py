"""The prompt cross-testing harness, with a fake completion; no model."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from openai.resources.chat.completions import AsyncCompletions
from openai.types.chat import ChatCompletion

from prompt import OpenAIPromptFormat
from prompt_testing import report, run
from prompt_testing.variants import VARIANTS
from prompter.cache import PromptCache

QUESTIONS = [
    {
        "id": f"q{number}",
        "type": "subsumption",
        "term": f"term {number}",
        "concept": f"concept {number}",
        "expected": expected,
        "split": "dev",
    }
    for number, expected in ((1, "AYE"), (2, "NAY"))
]
CONFIG = {
    "endpoint": "http://llm.test/v1",
    "model": "test-model",
    "options": {"max_tokens": 2048, "extra_body": {"top_k": 1}},
}


def completion(content: str, finish_reason: str = "stop") -> ChatCompletion:
    return ChatCompletion.model_validate(
        {
            "id": "1",
            "object": "chat.completion",
            "created": 0,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": finish_reason,
                    "message": {"role": "assistant", "content": content},
                }
            ],
            "usage": {
                "prompt_tokens": 3,
                "completion_tokens": 4,
                "total_tokens": 7,
            },
        }
    )


class Harness(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.out = Path(directory.name) / "results.jsonl"

        self.create = mock.AsyncMock(return_value=completion("[AYE]"))
        self.props = mock.AsyncMock(return_value={"model_path": "a.gguf"})
        self.cache = mock.Mock(side_effect=AssertionError("cache used"))
        for patcher in (
            mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}),
            mock.patch.object(AsyncCompletions, "create", self.create),
            mock.patch.object(run, "fetch_props", self.props),
            mock.patch.object(PromptCache, "use_db", self.cache),
            mock.patch("builtins.print"),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    async def run_harness(self, reps=1, config=CONFIG, variants=("baseline",)):
        return await run.run(config, list(variants), QUESTIONS, reps, self.out)

    def asks(self) -> list[dict]:
        records, _ = run.read_results(self.out)
        return [r for r in records if r["type"] == "ask"]

    def test_baseline_is_the_production_prompt(self):
        self.assertEqual(
            run.form_prompt("baseline", QUESTIONS[0]),
            OpenAIPromptFormat().form_subsumption("term 1", "concept 1"),
        )

    def test_legacy_is_frozen(self):
        # Variant hash of the `baseline` lines in results/first.jsonl
        self.assertEqual(run.variant_hash(VARIANTS["legacy"]), "bf1dfff22eb6")

    def test_added_rules_change_only_the_question(self):
        def messages(variant):
            return run.form_prompt(variant, QUESTIONS[0]).prompt_message

        baseline = messages("baseline")
        for variant in VARIANTS.keys() - {"baseline", "legacy"}:
            with self.subTest(variant):
                changed = messages(variant)
                self.assertEqual(len(changed), len(baseline))
                self.assertEqual(
                    [i for i, m in enumerate(changed) if m != baseline[i]],
                    [1],
                )
                self.assertTrue(
                    changed[1]["content"].startswith(baseline[1]["content"])
                )

    async def test_every_rep_is_a_request_and_no_cache_is_used(self):
        await self.run_harness(reps=20)
        self.assertEqual(self.create.await_count, 40)
        self.cache.assert_not_called()

    async def test_order_is_round_robin(self):
        await self.run_harness(reps=2, variants=("baseline", "legacy"))
        self.assertEqual(
            [(a["rep"], a["question_id"], a["variant"]) for a in self.asks()][
                :5
            ],
            [
                (1, "q1", "baseline"),
                (1, "q1", "legacy"),
                (1, "q2", "baseline"),
                (1, "q2", "legacy"),
                (2, "q1", "baseline"),
            ],
        )

    async def test_unparseable_answers(self):
        self.create.side_effect = [
            completion("Not [AYE], so [NAY]"),
            completion("[AYE]", finish_reason="length"),
        ]
        await self.run_harness()
        self.assertEqual([a["answer"] for a in self.asks()], [None, None])

    async def test_restart_issues_only_missing_asks(self):
        await self.run_harness(reps=1)
        with self.out.open("a") as file:
            file.write('{"type": "ask", "vari')
        self.assertEqual(await self.run_harness(reps=2), 2)
        self.assertEqual(self.create.await_count, 4)
        self.assertEqual(len(self.asks()), 4)
        self.assertEqual(await self.run_harness(reps=2), 0)

        changed = {**CONFIG, "options": {"max_tokens": 16}}
        self.assertEqual(await self.run_harness(reps=2, config=changed), 4)

    async def test_changed_server_defaults_are_refused(self):
        await self.run_harness()
        self.props.return_value = {"model_path": "b.gguf"}
        with self.assertRaises(SystemExit):
            await self.run_harness(reps=2)
        self.assertEqual(self.create.await_count, 2)

    async def test_options_reach_the_request_and_the_line(self):
        await self.run_harness()
        sent = self.create.call_args.kwargs
        options = {"presence_penalty": -0.25, **CONFIG["options"]}
        self.assertEqual({k: sent[k] for k in options}, options)
        self.assertEqual(sent["model"], "test-model")
        line = self.asks()[0]
        self.assertEqual(line["options"], options)
        self.assertEqual(line["completion_tokens"], 4)


class Report(unittest.TestCase):
    @staticmethod
    def lines(variant: str, question: dict, answers: list) -> list[dict]:
        return [
            {
                "type": "ask",
                "config_hash": "c",
                "variant": variant,
                "variant_hash": "v",
                "question_id": question["id"],
                "term": question["term"],
                "concept": question["concept"],
                "model": "test-model",
                "endpoint": "http://llm.test/v1",
                "options": {},
                "answer": answer,
            }
            for answer in answers
        ]

    def test_numbers_match_a_hand_computed_file(self):
        yes, no = QUESTIONS
        records = (
            self.lines("baseline", yes, ["AYE"] * 3 + ["NAY"])
            + self.lines("baseline", no, ["AYE", "AYE", "NAY", None])
            + self.lines("necessity", yes, ["AYE", "AYE", "NAY", "NAY"])
            + self.lines("necessity", no, ["NAY"] * 4)
        )
        text = report.render(json.loads(json.dumps(records)), QUESTIONS).split(
            "--- necessity"
        )

        # 3/4 correct: Wilson 0.30-0.95; p = 1/4 gives 2of3 error 0.156
        self.assertRegex(text[0], r"q1 +AYE +3/4 +0\.30-0\.95 +0 +16%")
        # 1/4 correct; p = 2/3 of parseable gives 0.741
        self.assertRegex(text[0], r"q2 +NAY +1/4 +0\.05-0\.70 +1 +74%")
        self.assertIn("False AYE rate (NAY questions): 50% (2/4)", text[0])
        self.assertIn("False NAY rate (AYE questions): 25% (1/4)", text[0])
        self.assertIn("Unparseable rate: 12% (1/8)", text[0])
        self.assertIn("False AYE rate (NAY questions): 0% (0/4)", text[1])
        self.assertRegex(text[1], r"q1 +-25%")
        self.assertRegex(text[1], r"q2 +\+75%")
        self.assertIn("Worse: q1", text[1])


if __name__ == "__main__":
    unittest.main()
