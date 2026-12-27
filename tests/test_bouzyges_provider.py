"""Start-up selection of the SNOMED backend and the prompter in core/bouzyges."""

import logging
import typing
import unittest
from unittest import mock

import httpx2

from bouzyges.core.bouzyges import Bouzyges
from bouzyges.parameters import PARAMS, APIParameters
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

    Fake.__name__ = name
    return Fake


class ParamsCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        saved = (
            PARAMS.api.snomed_api_schema,
            PARAMS.api.snomed_url,
            PARAMS.api.prompter,
            PARAMS.api.cache_db,
            PARAMS.read.file,
        )
        self.addCleanup(self.restore, saved)

    @staticmethod
    def restore(saved) -> None:
        (
            PARAMS.api.snomed_api_schema,
            PARAMS.api.snomed_url,
            PARAMS.api.prompter,
            PARAMS.api.cache_db,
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
        PARAMS.api.snomed_api_schema = schema
        PARAMS.api.snomed_url = url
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

        PARAMS.api.snomed_api_schema = "hermes"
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
        PARAMS.api.prompter = "carrier pigeon"  # type: ignore[assignment]
        prep, ready = {}, mock.Mock()
        with self.assertRaises(ValueError):
            await Bouzyges.get_prompter(LOGGER, object(), prep, ready)  # type: ignore[arg-type]
        ready.assert_not_called()

    async def test_human_prompter_can_be_built(self):
        PARAMS.api.prompter = "human"
        PARAMS.api.cache_db = None
        prep, ready = {}, mock.Mock()
        await Bouzyges.get_prompter(LOGGER, object(), prep, ready)  # type: ignore[arg-type]
        self.assertIn("prompter", prep)


class TestAzureEndpoint(ParamsCase):
    async def built_with(self, setting: str | None) -> str:
        PARAMS.api.prompter = "azure"
        PARAMS.api.cache_db = None
        endpoint, variable = PARAMS.api.azure_endpoint, PARAMS.env
        self.addCleanup(setattr, PARAMS.api, "azure_endpoint", endpoint)
        self.addCleanup(setattr, PARAMS, "env", variable)
        PARAMS.api.azure_endpoint = setting
        PARAMS.env = variable.model_copy(
            update={
                "AZURE_API_KEY": "key",
                "AZURE_API_ENDPOINT": "https://variable.test/",
            }
        )
        with mock.patch.object(
            OpenAIAzurePrompter, "check_connection", mock.AsyncMock()
        ):
            prep = {}
            async with httpx2.AsyncClient() as client:
                await Bouzyges.get_prompter(LOGGER, client, prep, mock.Mock())
        return str(prep["prompter"]._client.base_url)

    async def test_setting_overrides_the_variable(self):
        url = await self.built_with("https://setting.test/")
        self.assertIn("setting.test", url)

    async def test_variable_is_used_without_the_setting(self):
        self.assertIn("variable.test", await self.built_with(None))


class TestAzurePrompter(unittest.TestCase):
    def test_can_be_constructed(self):
        prompter = OpenAIAzurePrompter(
            prompt_format=OpenAIPromptFormat(),
            api_parameters=APIParameters(cache_db=None),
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
