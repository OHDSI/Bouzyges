"""Custom prompts: what is allowed, how it is stored and used."""

import os
import unittest
from unittest import mock

from gui_support import WindowTest

from bouzyges.core import Bouzyges
from bouzyges.parameters import PARAMS, PromptParameters, RunParameters
from bouzyges.prompt import OpenAIPromptFormat
from bouzyges.prompt.templates import DEFAULT_TEMPLATES
from bouzyges.prompt.validation import (
    ROLES,
    check_message,
    check_template,
    prompt_problems,
)
from bouzyges.utils.exceptions import BouzygesError

SECTION = {"role": "user", "content": "{section}"}


def custom(**prompts) -> PromptParameters:
    return PromptParameters(**prompts)


class Validation(unittest.TestCase):
    def test_default_templates_are_valid(self):
        self.assertEqual(
            prompt_problems(
                custom(
                    **{k: list(v) for k, v in DEFAULT_TEMPLATES.items()},
                )
            ),
            [],
        )

    def test_roles_are_those_of_the_library(self):
        self.assertEqual(
            set(ROLES),
            {"developer", "system", "user", "assistant", "tool", "function"},
        )

    def test_any_shape_the_library_declares(self):
        for message in (
            {"role": "developer", "content": "x"},
            {"role": "user", "content": [{"type": "text", "text": "x"}]},
            {"role": "assistant"},
            {"role": "tool", "content": "x", "tool_call_id": "1"},
        ):
            with self.subTest(message=message):
                self.assertEqual(check_message(message), [])
        # No system message is needed
        self.assertEqual(check_template("note_compression", [SECTION]), [])

    def test_what_the_library_does_not_declare(self):
        for message in (
            "text",
            {"content": "x"},
            {"role": "assisstant", "content": "x"},
            {"role": "user"},
            {"role": "user", "content": 5},
            {"role": "user", "content": "x", "nmae": "y"},
            {"role": "user", "content": [{"type": "bogus"}]},
            {"role": "user", "content": [{"type": "text", "text": "", "x": 1}]},
            {"role": "system", "content": [{"type": "image_url"}]},
            {"role": "tool", "content": "x"},
        ):
            with self.subTest(message=message):
                self.assertTrue(check_message(message))

    def test_placeholders_must_be_exactly_those_of_the_template(self):
        extra = {"role": "user", "content": "{term} {braces are text}"}
        self.assertEqual(
            check_template("note_compression", [SECTION, extra]),
            ["Unknown {term}."],
        )
        self.assertEqual(
            check_template(
                "note_compression", [{"role": "user", "content": "x"}]
            ),
            ["Missing {section}."],
        )
        self.assertTrue(check_template("note_compression", []))

    def test_words(self):
        for words in (
            {"aye": " "},
            {"aye": "[Y]"},
            {"aye": "NAY"},
            {"escape_instruction": "Refuse."},
            {"none_of_the_above": ""},
            {"none_of_the_above": "{none}"},
        ):
            with self.subTest(words=words):
                self.assertTrue(prompt_problems(custom(words=words)))


class Rendering(unittest.TestCase):
    def test_custom_words_reach_prompts_and_answers(self):
        fmt = OpenAIPromptFormat(
            custom(words={"aye": "YES", "none": "ZILCH"}),
        )
        boolean = fmt.form_attr_presence("t", "a")
        self.assertIn("- [YES]:", boolean.prompt_message[-1]["content"])
        choice = fmt.form_supertype("t", ["A"])
        self.assertEqual(choice.escape_hatch, "[ZILCH]")
        self.assertIn("word [ZILCH].", choice.prompt_message[0]["content"])
        self.assertIn(" - [ZILCH]: None", choice.prompt_message[-1]["content"])

    def test_marked_messages_need_every_placeholder_filled(self):
        def marked(content):
            return {"role": "user", "content": content, "only_if_filled": True}

        template = [
            {"role": "system", "content": "{escape_instruction}"},
            {"role": "user", "content": "{term_context}"},
            marked("{term} {term_context}"),
            marked("Fixed"),
            marked("{term}{options}"),
        ]
        self.assertEqual(check_template("supertype", template), [])
        fmt = OpenAIPromptFormat(custom(supertype=template))
        prompt = fmt.form_supertype("t", ["A"], allow_escape=False)
        self.assertEqual(
            list(prompt.prompt_message),
            [
                {"role": "system", "content": ""},
                {"role": "user", "content": ""},
                {"role": "user", "content": "Fixed"},
                {"role": "user", "content": "t - [A]\n"},
            ],
        )
        filled = fmt.form_supertype("t", ["A"], term_context="c")
        self.assertEqual(len(filled.prompt_message), 5)
        self.assertEqual(filled.prompt_message[2]["content"], "t c")

    def test_term_without_context_gets_no_context_message(self):
        fmt = OpenAIPromptFormat()
        for context in (None, ""):
            with self.subTest(context=context):
                without = fmt.form_supertype("t", ["A"], term_context=context)
                with_context = fmt.form_supertype("t", ["A"], term_context="c")
                extra = list(with_context.prompt_message)
                self.assertIn("about the term: c", extra.pop(2)["content"])
                self.assertEqual(list(without.prompt_message), extra)

    def test_mark_must_be_true_or_false(self):
        message = {**SECTION, "only_if_filled": "yes"}
        self.assertEqual(
            check_template("note_compression", [message]),
            ["Message 1: only_if_filled must be true or false."],
        )

    def test_content_parts_are_filled(self):
        part = {"type": "text", "text": "{section}"}
        fmt = OpenAIPromptFormat(
            custom(note_compression=[{"role": "user", "content": [part]}])
        )
        prompt = fmt.form_note_compression("S")
        self.assertEqual(prompt.prompt_message[0]["content"][0]["text"], "S")
        self.assertIsInstance(hash(prompt), int)


class Storage(WindowTest):
    def test_only_changes_are_saved(self):
        self.assertEqual(PARAMS.model_dump()["prompts"], {})
        PARAMS.prompts = custom(
            note_compression=[SECTION], words={"aye": "YES"}
        )
        file = self.directory / "run.yaml"
        PARAMS.save(str(file))
        loaded = RunParameters.from_file(str(file))
        self.assertEqual(
            loaded.model_dump()["prompts"],
            {"note_compression": [SECTION], "words": {"aye": "YES"}},
        )

    def test_invalid_prompts_load_but_block_the_run(self):
        data = PARAMS.model_dump()
        data["prompts"] = {"supertype": [{"role": "user", "content": "x"}]}
        PARAMS.update(data)
        window = self.open_window()
        self.assertFalse(window.is_marked_valid(window.advanced))
        self.assertFalse(window.review.run_button.isEnabled())


class BeforeARun(unittest.IsolatedAsyncioTestCase):
    async def test_prompts_are_verified(self):
        self.addCleanup(setattr, PARAMS, "prompts", PARAMS.prompts)
        PARAMS.prompts = custom(words={"aye": ""})
        with self.assertRaisesRegex(BouzygesError, "AYE word is empty"):
            await Bouzyges.prepare(
                mock.Mock(side_effect=AssertionError), run_dir=""
            )

    async def test_human_prompter_warns(self):
        self.addCleanup(setattr, PARAMS, "prompts", PARAMS.prompts)
        self.addCleanup(setattr, PARAMS, "api", PARAMS.api)
        PARAMS.prompts = custom(words={"aye": "YES"})
        PARAMS.api = PARAMS.api.model_copy(
            update={"prompter": "human", "cache_db": None}
        )
        logger = mock.Mock()
        with mock.patch.dict(os.environ):
            await Bouzyges.get_prompter(logger, None, {}, mock.Mock())
        logger.warning.assert_called_once()


if __name__ == "__main__":
    unittest.main()
