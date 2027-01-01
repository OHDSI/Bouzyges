"""Start-up selection of the SNOMED backend and the prompter in core/bouzyges."""

import logging
import typing
import unittest
from unittest import mock

import httpx2
from env_support import isolate_environment

from bouzyges.core.bouzyges import Bouzyges
from bouzyges.parameters import PARAMS, LLMParameters
from bouzyges.prompt import OpenAIPromptFormat
from bouzyges.prompter import OpenAIAzurePrompter
from bouzyges.snomed import AVAILABLE_SCHEMAS, RF2API, HermesAPI, SnowstormAPI
from bouzyges.parameters.defaults import DEFAULT_SNOMED_URLS
from bouzyges.utils.constants import AVAILABLE_SNOMED_SCHEMAS
from bouzyges.utils.exceptions import BouzygesError

LOGGER = logging.getLogger("test.provider")


def fake_backend(name: str) -> type:
    class Fake:
        inits: typing.ClassVar[list] = []

        def __init__(self, url, client):
            self.url, self.client, self.kind = url, client, name

        @classmethod
        async def init(cls, url, http_client):
            cls.inits.append((url, http_client))
            return cls(url, http_client)

        async def load_entry_domains(self, sctids):
            self.entry_domain_sctid = sctids

    Fake.__name__ = name
    return Fake


class ParamsCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        isolate_environment(self)
        saved = (
            PARAMS.snomed.api_schema,
            PARAMS.snomed.url,
            PARAMS.llm.prompter,
            PARAMS.run.cache_db,
            PARAMS.read.file,
        )
        self.addCleanup(self.restore, saved)

    @staticmethod
    def restore(saved) -> None:
        (
            PARAMS.snomed.api_schema,
            PARAMS.snomed.url,
            PARAMS.llm.prompter,
            PARAMS.run.cache_db,
            PARAMS.read.file,
        ) = saved


class TestSchemaSelection(ParamsCase):
    def test_every_selectable_schema_has_a_backend_and_a_default_url(self):
        self.assertEqual(set(AVAILABLE_SCHEMAS), set(AVAILABLE_SNOMED_SCHEMAS))
        self.assertEqual(set(AVAILABLE_SCHEMAS), set(DEFAULT_SNOMED_URLS))

    def test_schema_names_map_to_their_classes(self):
        self.assertIs(AVAILABLE_SCHEMAS["snowstorm"], SnowstormAPI)
        self.assertIs(AVAILABLE_SCHEMAS["hermes"], HermesAPI)
        self.assertIs(AVAILABLE_SCHEMAS["rf2"], RF2API)

    async def run_get_snomed(self, schema, url):
        fakes = {"snowstorm": fake_backend("S"), "hermes": fake_backend("H")}
        for fake in fakes.values():
            fake.inits = []
        PARAMS.snomed.api_schema = schema
        PARAMS.snomed.url = url
        prep, ready, client = {}, mock.Mock(), object()
        with mock.patch.dict(AVAILABLE_SCHEMAS, fakes):
            await Bouzyges.get_snomed(LOGGER, client, prep, ready)  # type: ignore[arg-type]
        return fakes, prep, ready, client

    async def test_hermes_schema_builds_hermes_backend_with_the_url(self):
        fakes, prep, ready, client = await self.run_get_snomed(
            "hermes", "http://hermes.test:8090"
        )
        self.assertEqual(prep["snomed"].kind, "H")
        self.assertEqual(
            fakes["hermes"].inits, [("http://hermes.test:8090", client)]
        )
        self.assertEqual(fakes["snowstorm"].inits, [])
        ready.assert_called_once_with()

    async def test_snowstorm_schema_builds_snowstorm_backend_with_the_url(self):
        fakes, prep, _ready, client = await self.run_get_snomed(
            "snowstorm", "http://snow.test/"
        )
        self.assertEqual(prep["snomed"].kind, "S")
        self.assertEqual(
            fakes["snowstorm"].inits, [("http://snow.test/", client)]
        )
        self.assertEqual(fakes["hermes"].inits, [])

    async def test_connection_failure_propagates_and_is_not_reported_ready(
        self,
    ):
        class Broken:
            @classmethod
            async def init(cls, url, http_client):
                raise ConnectionError("down")

        PARAMS.snomed.api_schema = "hermes"
        prep, ready = {}, mock.Mock()
        with (
            mock.patch.dict(AVAILABLE_SCHEMAS, {"hermes": Broken}),
            self.assertRaises(ConnectionError),
        ):
            await Bouzyges.get_snomed(LOGGER, object(), prep, ready)  # type: ignore[arg-type]
        self.assertNotIn("snomed", prep)
        ready.assert_not_called()


class TestPrompterSelection(ParamsCase):
    async def test_unknown_prompter_is_refused(self):
        PARAMS.llm.prompter = "carrier pigeon"  # type: ignore[assignment]
        prep, ready = {}, mock.Mock()
        with self.assertRaises(ValueError):
            await Bouzyges.get_prompter(LOGGER, object(), prep, ready)  # type: ignore[arg-type]
        ready.assert_not_called()


class TestAzurePrompter(unittest.TestCase):
    def test_can_be_constructed(self):
        prompter = OpenAIAzurePrompter(
            prompt_format=OpenAIPromptFormat(),
            llm_parameters=LLMParameters(),
            cache_db=None,
            http_client=httpx2.AsyncClient(),
            repeat_prompts=1,
            api_key="key",
            azure_endpoint="https://azure.test/",
            model="deployment",
        )
        self.assertIsInstance(prompter.prompt_format, OpenAIPromptFormat)


class TestReadFile(ParamsCase):
    async def test_missing_input_file_name_is_an_error(self):
        PARAMS.read.file = ""
        ready = mock.Mock()
        with self.assertRaises(BouzygesError):
            await Bouzyges.read_file(LOGGER, object(), {}, ready)  # type: ignore[arg-type]
        ready.assert_not_called()


if __name__ == "__main__":
    unittest.main()
