"""Custom System One prompts: what is allowed, stored and sent."""

import unittest

import pydantic

from bouzyges.parameters import RunParameters, S1PromptParameters
from bouzyges.prompt.systemone import (
    DEFAULT_S1_PROMPTS,
    S1PromptFormat,
    example,
)
from bouzyges.prompt.validation import s1_prompt_problems
from bouzyges.systemone import format_problems


class S1Prompts(unittest.TestCase):
    def test_custom_texts_are_filled_in(self):
        custom = S1PromptParameters(
            attr_presence={
                "when_true": "{attribute} is there.",
                "eg_background": "Guide: {eg_attribute_context}",
            }
        )
        fmt = S1PromptFormat(custom)
        question = fmt.attribute_presence("t", "Colour", "A {term} note.")
        # What is filled in is not filled in again
        self.assertTrue(
            question["instructions"].endswith(" Guide: A {term} note.")
        )
        self.assertEqual(question["criteria"]["true"], "Colour is there.")
        bare = fmt.attribute_presence("t", "Colour", None)
        self.assertNotIn("Guide:", bare["instructions"])

    def test_default_requests_are_in_the_format(self):
        fmt = S1PromptFormat()
        for name in DEFAULT_S1_PROMPTS:
            for filled in (True, False):
                with self.subTest(name=name, filled=filled):
                    asked = example(name, fmt, filled)
                    self.assertEqual(format_problems(asked), [])

    def test_what_is_not_in_the_format(self):
        noul = {"type": "noul", "instructions": "x"}
        self.assertEqual(
            format_problems({"state": "t", "questions": {"q": noul}}), []
        )
        for questions in (
            {"q": noul | {"extra": 1}},
            {"q": {"type": "choice", "instructions": "x"}},
            {"q": noul | {"type": "rank"}},
            {"q": {"instructions": "x"}},
        ):
            with self.subTest(questions=questions):
                asked = {"state": "t", "questions": questions}
                self.assertTrue(format_problems(asked))

    def test_state(self):
        default = S1PromptFormat()
        self.assertEqual(default.state("t", None), {"term": "t"})
        self.assertEqual(
            default.state("t", "c"),
            {"term": "t", "information_about_the_term": "c"},
        )
        custom = S1PromptFormat(
            S1PromptParameters(
                state={
                    "{term}": "Term: {term}",
                    "about": {"note": "{term_context}"},
                    "list": ["{term_context}", 1],
                    "empty": {},
                }
            )
        )
        self.assertEqual(
            custom.state("t", ""),
            {"{term}": "Term: t", "list": [1], "empty": {}},
        )
        self.assertEqual(
            custom.state("t", "{term}")["about"], {"note": "{term}"}
        )

    def test_state_problems(self):
        for state, message in (
            ({"a": "{term}"}, "Missing {term_context}"),
            ({"{term}": "{term_context}"}, "Missing {term}"),
            ({"a": "{term} {term_context}"}, "needs a value without"),
            ({"a": "{term}", "b": "{term_context}{x}"}, "Unknown {x}"),
        ):
            with self.subTest(message=message):
                custom = S1PromptParameters(state=state)
                self.assertIn(message, s1_prompt_problems(custom)[0])

    def test_only_changes_are_written(self):
        params = RunParameters.model_validate(
            {"s1": {"prompts": {"supertype": {"instructions": "{term}?"}}}}
        )
        self.assertEqual(
            params.model_dump()["s1"]["prompts"],
            {"supertype": {"instructions": "{term}?"}},
        )

    def test_a_question_has_only_its_own_fields(self):
        with self.assertRaises(pydantic.ValidationError):
            S1PromptParameters(supertype={"eg_background": "x"})

    def test_problems(self):
        self.assertEqual(s1_prompt_problems(S1PromptParameters()), [])
        for fields, message in (
            ({"instructions": "{term}"}, "Missing {attribute}"),
            ({"instructions": " "}, "instructions needs a text"),
            ({"eg_background": "none"}, "Missing {eg_attribute_context}"),
        ):
            with self.subTest(message=message):
                custom = S1PromptParameters(attr_value=fields)
                self.assertIn(message, s1_prompt_problems(custom)[0])


if __name__ == "__main__":
    unittest.main()
