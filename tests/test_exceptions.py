import unittest
from unittest import mock

from bouzyges.utils.exceptions import (
    BouzygesError,
    SnomedAPIError,
    SnomedRequestError,
)


class FakeResponse:
    def __init__(self, status_code, body=None, truthy=True):
        self.status_code = status_code
        self._body = body
        self._truthy = truthy
        self.request = type(
            "Req", (), {"method": "GET", "url": "http://x.test/y"}
        )()
        self.json_calls = 0

    def __bool__(self):
        return self._truthy

    def json(self):
        self.json_calls += 1
        return self._body


class TestSnomedRequestError(unittest.TestCase):
    def test_keeps_response_and_text(self):
        response = FakeResponse(500)
        error = SnomedRequestError("failed", response, "ignored", "extras")
        self.assertEqual(str(error), "failed")
        self.assertIs(error.response, response)

    def test_is_a_snomed_api_error_and_not_a_bouzyges_error(self):
        self.assertTrue(issubclass(SnomedRequestError, SnomedAPIError))
        self.assertFalse(issubclass(SnomedRequestError, BouzygesError))

    def test_from_response_reports_the_status_code(self):
        response = FakeResponse(404, {"message": "gone"})
        with self.assertLogs("Bouzyges", "ERROR") as logs:
            error = SnomedRequestError.from_response(response)
        self.assertIn("404", str(error))
        self.assertIs(error.response, response)
        self.assertTrue(any("GET" in line for line in logs.output))
        self.assertTrue(any("gone" in line for line in logs.output))

    def test_from_response_survives_non_json_body(self):
        response = FakeResponse(502)
        response.json = mock.Mock(side_effect=ValueError("not json"))
        response.text = "Bad Gateway"
        with self.assertLogs("Bouzyges", "ERROR") as logs:
            error = SnomedRequestError.from_response(response)
        self.assertIn("502", str(error))
        self.assertTrue(any("Bad Gateway" in line for line in logs.output))

    def test_falsy_response_body_is_not_parsed(self):
        response = FakeResponse(503, truthy=False)
        with self.assertLogs("Bouzyges", "ERROR"):
            error = SnomedRequestError.from_response(response)
        self.assertEqual(response.json_calls, 0)
        self.assertIn("503", str(error))


if __name__ == "__main__":
    unittest.main()
