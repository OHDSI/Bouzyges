"""An environment variable beats the config file, which beats the default."""

import logging
import os
import unittest

from env_support import isolate_environment

from bouzyges.parameters import PARAMS, SnomedParameters
from bouzyges.parameters.endpoints import ENDPOINTS

CONFIGURED = "http://config.test/"


class EndpointTest(unittest.TestCase):
    def setUp(self):
        isolate_environment(self)

    def test_precedence_of_every_endpoint(self):
        for name, endpoint in ENDPOINTS.items():
            with self.subTest(name):
                self.assertEqual(endpoint.url(None), endpoint.default)
                self.assertEqual(endpoint.url(CONFIGURED), CONFIGURED)
                # The last listed first, so that each next one has to beat it
                for variable in reversed(endpoint.variables):
                    os.environ[variable] = f"http://{variable}.test/"
                    self.assertEqual(endpoint.override(), variable)
                    self.assertEqual(
                        endpoint.url(CONFIGURED), os.environ[variable]
                    )

    def test_the_library_reads_its_own_variable(self):
        azure = ENDPOINTS["azure"]
        self.assertEqual(azure.client_argument(CONFIGURED), CONFIGURED)
        os.environ["AZURE_API_ENDPOINT"] = "http://ours.test/"
        self.assertEqual(azure.client_argument(CONFIGURED), "http://ours.test/")
        os.environ["AZURE_OPENAI_ENDPOINT"] = "http://sdk.test/"
        self.assertIsNone(azure.client_argument(CONFIGURED))

    def test_warning_only_if_a_configured_address_is_replaced(self):
        logger = logging.getLogger("test_endpoints")
        os.environ["HERMES_ENDPOINT"] = "http://env.test/"
        with self.assertNoLogs(logger):
            SnomedParameters(api_schema="hermes").warn_if_overridden(logger)
        with self.assertLogs(logger, "WARNING") as logs:
            params = SnomedParameters(api_schema="hermes", url=CONFIGURED)
            params.warn_if_overridden(logger)
        self.assertIn("HERMES_ENDPOINT", logs.output[0])
        self.assertIn("http://env.test/", logs.output[0])
        # The same address, or the default one written down, is still replaced
        for url in ("http://env.test/", ENDPOINTS["hermes"].default):
            with self.assertLogs(logger, "WARNING"):
                params = SnomedParameters(api_schema="hermes", url=url)
                params.warn_if_overridden(logger)

    def test_files_have_no_server(self):
        os.environ["SNOWSTORM_ENDPOINT"] = "http://env.test/"
        params = SnomedParameters(api_schema="rf2", url="/release")
        self.assertEqual(params.server_url(), "/release")
        self.assertEqual(PARAMS.snomed.server_url(), "http://env.test/")


if __name__ == "__main__":
    unittest.main()
