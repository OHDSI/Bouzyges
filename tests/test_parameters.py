import copy
import unittest

import pydantic

from bouzyges.parameters import PARAMS, RunParameters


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


if __name__ == "__main__":
    unittest.main()
