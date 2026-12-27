import copy
import unittest

import pydantic

from bouzyges.parameters import PARAMS, APIParameters, RunParameters


class ParametersTest(unittest.TestCase):
    def dump(self) -> dict:
        return copy.deepcopy(PARAMS.model_dump())

    def test_defaults(self):
        self.assertEqual(PARAMS.api.snomed_api_schema, "snowstorm")
        self.assertEqual(PARAMS.api.snomed_url, "http://localhost:8080/")

    def test_round_trip(self):
        data = self.dump()
        self.assertIn("snomed_api_schema", data["api"])
        self.assertIn("snomed_url", data["api"])
        again = RunParameters.model_validate(data)
        self.assertEqual(again.model_dump(), data)

    def test_hermes_schema(self):
        data = self.dump()
        data["api"]["snomed_api_schema"] = "hermes"
        self.assertEqual(
            RunParameters.model_validate(data).api.snomed_api_schema, "hermes"
        )

    def test_unknown_schema_fails(self):
        data = self.dump()
        data["api"]["snomed_api_schema"] = "elastic"
        with self.assertRaises(pydantic.ValidationError):
            RunParameters.model_validate(data)

    def test_old_keys_rejected_with_clear_message(self):
        for old in ("snowstorm_url", "snomed_provider"):
            data = self.dump()["api"]
            data[old] = "x"
            with self.assertRaises(pydantic.ValidationError) as ctx:
                APIParameters.model_validate(data)
            message = str(ctx.exception)
            self.assertIn(old, message)
            self.assertIn("1.0.0", message)
            self.assertIn("snomed_url", message)
            self.assertIn("snomed_api_schema", message)

    def test_failed_update_keeps_state(self):
        before = self.dump()
        bad = self.dump()
        bad["api"].pop("snomed_url")
        bad["api"]["snowstorm_url"] = "http://old/"
        with self.assertRaises(pydantic.ValidationError):
            PARAMS.update(bad)
        self.assertEqual(PARAMS.model_dump(), before)


if __name__ == "__main__":
    unittest.main()
