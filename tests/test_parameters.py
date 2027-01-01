import copy
import unittest

import pydantic

from bouzyges.parameters import PARAMS, LLMParameters, RunParameters
from bouzyges.prompt import OpenAIPromptFormat, prompt_format_for


class ParametersTest(unittest.TestCase):
    def dump(self) -> dict:
        return copy.deepcopy(PARAMS.model_dump())

    def test_defaults(self):
        self.assertEqual(PARAMS.snomed.api_schema, "snowstorm")
        self.assertEqual(PARAMS.snomed.url, "http://localhost:8080/")

    def test_round_trip(self):
        data = self.dump()
        self.assertIn("api_schema", data["snomed"])
        self.assertIn("url", data["snomed"])
        again = RunParameters.model_validate(data)
        self.assertEqual(again.model_dump(), data)

    def test_hermes_schema(self):
        data = self.dump()
        data["snomed"]["api_schema"] = "hermes"
        self.assertEqual(
            RunParameters.model_validate(data).snomed.api_schema, "hermes"
        )

    def test_unknown_schema_fails(self):
        data = self.dump()
        data["snomed"]["api_schema"] = "elastic"
        with self.assertRaises(pydantic.ValidationError):
            RunParameters.model_validate(data)

    def test_retired_sections_are_rejected(self):
        for old in ("api", "prompts"):
            data = self.dump() | {old: {}}
            with self.assertRaisesRegex(pydantic.ValidationError, old):
                RunParameters.model_validate(data)

    def test_failed_update_keeps_state(self):
        before = self.dump()
        bad = self.dump()
        bad["snomed"].pop("url")
        bad["snomed"]["snowstorm_url"] = "http://old/"
        with self.assertRaises(pydantic.ValidationError):
            PARAMS.update(bad)
        self.assertEqual(PARAMS.model_dump(), before)

    def test_api_options_leave_the_request_to_bouzyges(self):
        with self.assertRaises(pydantic.ValidationError):
            LLMParameters(api_options={"model": "other"})

    def test_default_api_options_are_sent(self):
        for structured in (True, False):
            with self.subTest(structured=structured):
                params = LLMParameters(structured_output=structured)
                prompt = prompt_format_for(params).form_subsumption("t", "A")
                sent = dict(prompt.api_options)
                sent.pop("response_format", None)
                self.assertEqual(sent, {"presence_penalty": -0.25})

    def test_api_options_replace_the_default(self):
        for options, expected in (
            ({"temperature": 0}, {"temperature": 0}),
            ({"presence_penalty": None}, {"presence_penalty": None}),
            ({}, {}),
            (None, {"presence_penalty": -0.25}),
        ):
            with self.subTest(options=options):
                params = LLMParameters(api_options=options)
                prompt_format = OpenAIPromptFormat(
                    api_options=params.api_options
                )
                self.assertEqual(dict(prompt_format.api_options), expected)


if __name__ == "__main__":
    unittest.main()
