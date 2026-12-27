"""Run configuration files."""

import json
import tempfile
import unittest
from pathlib import Path

import yaml

from bouzyges.parameters import PARAMS, RunParameters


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
        self.assertIn("\napi:\n", "\n" + text)
        self.assertNotIn("AZURE", text)
        self.assertEqual(yaml.safe_load(text), PARAMS.model_dump())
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
