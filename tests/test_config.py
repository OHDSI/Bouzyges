"""Run configuration files."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pydantic
import yaml

from bouzyges.parameters import PARAMS, RunParameters
from bouzyges.parameters.defaults import DEFAULT_SNOMED_URLS
from bouzyges.parameters.schema import SCHEMA_PATH, schema_text
from bouzyges.parameters.template import config_template


class ConfigFileTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def write(self, name: str, text: str) -> str:
        path = self.directory / name
        path.write_text(text, encoding="utf-8")
        return str(path)

    def test_saved_file_is_yaml(self):
        path = str(self.directory / "run.yaml")
        PARAMS.save(path)
        text = Path(path).read_text(encoding="utf-8")
        self.assertIn("\nllm:\n", "\n" + text)
        self.assertNotIn("AZURE", text)
        # Files have no address, and an unset one is not written
        expected = PARAMS.model_dump()
        del expected["snomed"]["url"]
        self.assertEqual(yaml.safe_load(text), expected)
        self.assertEqual(
            RunParameters.from_file(path).model_dump(), PARAMS.model_dump()
        )

    def test_old_json_file_loads(self):
        data = PARAMS.model_dump()
        # json.dump escapes this as a surrogate pair
        data["out_dir"] = "/tmp/\N{GRINNING FACE}"
        path = self.write("run.json", json.dumps(data, indent=2))
        self.assertEqual(RunParameters.from_file(path).model_dump(), data)

    def test_file_without_a_mapping_fails(self):
        for text in ("- 1\n", "just text\n", "1: 2\n"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                RunParameters.from_file(self.write("bad.yaml", text))

    def test_omitted_settings_take_defaults(self):
        for text in ("", "# nothing\n", "llm:\n  # prompter: azure\n"):
            with self.subTest(text=text):
                params = RunParameters.from_file(self.write("a.yaml", text))
                self.assertEqual(
                    params.model_dump(), RunParameters().model_dump()
                )
        params = RunParameters.from_file(
            self.write("b.yaml", "write:\n  sep: ','\n")
        )
        self.assertEqual(params.output_file, "output.json")
        self.assertEqual(params.write.sep, ",")

    def test_omitted_url_follows_the_schema(self):
        for schema, url in DEFAULT_SNOMED_URLS.items():
            path = self.write("a.yaml", f"snomed:\n  api_schema: {schema}")
            self.assertEqual(RunParameters.from_file(path).snomed.url, url)

    def test_mistakes_fail(self):
        for text in (
            "apy: {}\n",
            "apy:\n",
            "prof:\n  enabled: false\n",
            "prof:\n",
            "llm:\n  modle: x\n",
            "log:\n  logging_level: 15\n",
            "run:\n  max_concurrent_workers: 0\n",
        ):
            with (
                self.subTest(text=text),
                self.assertRaises(pydantic.ValidationError),
            ):
                RunParameters.from_file(self.write("a.yaml", text))
        with self.assertRaisesRegex(ValueError, "Secrets"):
            RunParameters.from_file(self.write("a.yaml", "env: {}\n"))


class DocumentationTest(unittest.TestCase):
    def test_committed_schema_matches_the_models(self):
        self.assertEqual(
            SCHEMA_PATH.read_text(encoding="utf-8"),
            schema_text(),
            "Run `python -m bouzyges.parameters.schema` and commit the result",
        )

    def test_template_holds_every_default(self):
        expected = RunParameters().model_dump()
        # These differ between machines
        del expected["out_dir"]
        del expected["run"]["cache_db"]
        self.assertEqual(yaml.safe_load(config_template()), expected)

    def test_every_setting_is_described(self):
        schema = RunParameters.model_json_schema()
        for model in [schema, *schema["$defs"].values()]:
            # Definitions of plain values, as JsonValue, have no settings
            for name, field in model.get("properties", {}).items():
                self.assertIn("description", field, name)

    def test_print_config_writes_only_the_config(self):
        output = subprocess.run(
            [sys.executable, "-m", "bouzyges", "--print-config"],
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        ).stdout
        self.assertEqual(output, config_template())
