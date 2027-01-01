"""Structured output: its requests, its replies and long lists of options."""

import json
import unittest
from types import SimpleNamespace

from bouzyges.parameters import (
    PARAMS,
    LLMParameters,
    StructuredPromptParameters,
    WordParameters,
)
from bouzyges.prompt import (
    OpenAIPromptFormat,
    StructuredPromptFormat,
    prompt_format_for,
)
from bouzyges.prompt.validation import prompt_problems
from bouzyges.prompter import (
    OpenAIAzurePrompter,
    OpenAIPrompter,
    Prompter,
)
from bouzyges.utils.constants import NULL_ANSWER
from bouzyges.utils.exceptions import PrompterError


def reply(answer) -> str:
    return json.dumps({"reasoning": "Because.", "answer": answer})


def enum_of(prompt) -> list[str]:
    schema = prompt.api_options["response_format"]["json_schema"]["schema"]
    return schema["properties"]["answer"]["enum"]


class Format(unittest.TestCase):
    def test_azure_api_version_has_structured_output(self):
        # The first version that does is 2024-08-01-preview
        self.assertGreater(OpenAIAzurePrompter.DEFAULT_VERSION, "2024-08-01")

    def test_settings_choose_the_format(self):
        text = LLMParameters(structured_output=False)
        self.assertNotIsInstance(
            prompt_format_for(text), StructuredPromptFormat
        )
        params = LLMParameters(api_options={"temperature": 0})
        prompt = prompt_format_for(params).form_supertype("t", ["B", "A"])
        self.assertEqual(prompt.api_options["temperature"], 0)
        self.assertEqual(enum_of(prompt), ["A", "B", "None"])

    def test_nothing_is_in_brackets(self):
        fmt = StructuredPromptFormat()
        for prompt in (
            fmt.form_supertype("t", ["A"]),
            fmt.form_attr_value("t", "Attr", ["A"]),
            fmt.form_attr_presence("t", "Attr"),
            fmt.form_subsumption("t", "A"),
        ):
            text = " ".join(m["content"] for m in prompt.prompt_message)
            self.assertNotIn("[", text)
            self.assertNotIn("The answer is", text)

    def test_no_refusal_where_it_is_not_allowed(self):
        prompt = StructuredPromptFormat().form_supertype(
            "t", ["A"], allow_escape=False
        )
        self.assertEqual(enum_of(prompt), ["A"])

    def test_own_words_and_templates(self):
        custom = StructuredPromptParameters(
            words=WordParameters(aye="Yes", nay="No")
        )
        fmt = StructuredPromptFormat(custom)
        self.assertEqual(
            enum_of(fmt.form_attr_presence("t", "A")), ["No", "Yes"]
        )
        self.assertEqual(prompt_problems(custom), [])
        bad = StructuredPromptParameters(
            supertype=[{"role": "system", "content": "{term}"}]
        )
        self.assertIn("Structured output: Supertype", prompt_problems(bad)[0])

    def test_note_compression_stays_text(self):
        params = LLMParameters()
        prompt = prompt_format_for(params).form_note_compression("Section")
        self.assertIsNone(prompt.api_options)
        self.assertEqual(
            prompt, OpenAIPromptFormat().form_note_compression("Section")
        )

    def test_long_lists_are_split_evenly(self):
        fmt = StructuredPromptFormat()
        short = [f"{i:04}" for i in range(999)]
        self.assertEqual(len(fmt.split_options(short, True)), 1)
        self.assertEqual(
            [len(p) for p in fmt.split_options([*short, "x"], True)],
            [500, 500],
        )
        # Over 250 values, their length counts too
        long = [f"{i:060}" for i in range(251)]
        self.assertEqual(
            [len(p) for p in fmt.split_options(long, True)], [126, 125]
        )
        self.assertEqual(
            len(OpenAIPromptFormat().split_options([*short, "x"], True)), 1
        )


class Client:
    """Stands for the completions of the openai client."""

    def __init__(self, choose):
        self.choose = choose
        self.asked = []
        self.chat = SimpleNamespace(completions=self)

    async def create(self, **request):
        enum = request["extra_body"]["response_format"]["json_schema"]
        values = enum["schema"]["properties"]["answer"]["enum"]
        self.asked.append(values)
        content = self.choose(values)
        message = SimpleNamespace(content=content)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message)], usage=None
        )


class Small(StructuredPromptFormat):
    MAX_VALUES = 3


def prompter(choose, fmt=None) -> OpenAIPrompter:
    made = OpenAIPrompter.__new__(OpenAIPrompter)
    Prompter.__init__(
        made,
        PARAMS.llm.model_copy(),
        cache_db=None,
        prompt_format=fmt or StructuredPromptFormat(),
    )
    made._model_id = "fake"
    made._request_timeout = 0
    made._estimation_encoding = None
    made._estimated_token_usage = {}
    made._actual_token_usage = {}
    made._client = Client(choose)
    made.min_attempts = 1
    return made


class Replies(unittest.IsolatedAsyncioTestCase):
    async def test_answers_are_read(self):
        asked = prompter(lambda values: reply("True"))
        self.assertTrue(await asked.prompt_attr_presence("t", "A"))
        asked = prompter(lambda values: reply("None"))
        self.assertEqual(await asked.prompt_supertype("t", ["A"]), NULL_ANSWER)

    async def test_other_replies_fail_after_retries(self):
        for content in ("The answer is [A]", reply("Z"), "[]", None):
            asked = prompter(lambda values: content)
            with self.assertRaises(PrompterError):
                await asked.prompt_supertype("t", ["A"])
            self.assertEqual(len(asked._client.asked), 4)

    async def test_winners_are_asked_again_in_rounds(self):
        # Two options in each part, and the last of each wins
        asked = prompter(lambda values: reply(values[-2]), Small())
        options = [f"o{i}" for i in range(8)]
        self.assertEqual(await asked.prompt_attr_value("t", "A", options), "o7")
        self.assertEqual(
            asked._client.asked,
            [
                ["o0", "o1", "None"],
                ["o2", "o3", "None"],
                ["o4", "o5", "None"],
                ["o6", "o7", "None"],
                ["o1", "o3", "None"],
                ["o5", "o7", "None"],
                ["o3", "o7", "None"],
            ],
        )

    async def test_parts_that_are_all_refused(self):
        asked = prompter(lambda values: reply("None"), Small())
        got = await asked.prompt_supertype("t", ["a", "b", "c", "d"])
        self.assertEqual(got, NULL_ANSWER)
        self.assertEqual(len(asked._client.asked), 2)

    async def test_a_single_winner_is_not_asked_again(self):
        asked = prompter(
            lambda values: reply("a" if "a" in values else "None"), Small()
        )
        got = await asked.prompt_supertype("t", ["a", "b", "c", "d"])
        self.assertEqual(got, "a")
        self.assertEqual(len(asked._client.asked), 2)


if __name__ == "__main__":
    unittest.main()
