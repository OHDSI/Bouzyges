"""SNOMED server options of the main window, run headless (offscreen Qt)."""

import asyncio
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PyQt6 import QtWidgets

    from bouzyges.gui import BouzygesWindow

    HAVE_QT = True
except ImportError:  # pragma: no cover
    HAVE_QT = False

from bouzyges.parameters import PARAMS
from bouzyges.parameters.defaults import DEFAULT_SNOMED_URLS


@unittest.skipUnless(HAVE_QT, "PyQt6 is not importable")
class TestSnomedOptions(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(
            []
        )

    def setUp(self) -> None:
        saved = PARAMS.api.snomed_api_schema, PARAMS.api.snomed_url
        self.addCleanup(self.restore, saved)
        PARAMS.api.snomed_api_schema = "snowstorm"
        PARAMS.api.snomed_url = DEFAULT_SNOMED_URLS["snowstorm"]

        loop = asyncio.new_event_loop()
        self.addCleanup(loop.close)
        self.window = BouzygesWindow(loop)
        self.addCleanup(self.window.deleteLater)
        self.combo = self.window.snomed_schema_options
        self.url = self.window.snomed_url_input

    @staticmethod
    def restore(saved) -> None:
        PARAMS.api.snomed_api_schema, PARAMS.api.snomed_url = saved

    def choose(self, schema: str) -> None:
        self.combo.setCurrentIndex(self.combo.findText(schema.capitalize()))

    def test_starts_on_the_configured_schema(self):
        self.assertEqual(self.combo.currentText(), "Snowstorm")
        self.assertEqual(self.url.text(), DEFAULT_SNOMED_URLS["snowstorm"])
        self.assertEqual(
            self.url.placeholderText(), DEFAULT_SNOMED_URLS["snowstorm"]
        )

    def test_choosing_a_schema_updates_params_and_placeholder(self):
        self.choose("hermes")
        self.assertEqual(PARAMS.api.snomed_api_schema, "hermes")
        self.assertEqual(
            self.url.placeholderText(), DEFAULT_SNOMED_URLS["hermes"]
        )

    def test_default_url_follows_the_schema(self):
        self.choose("hermes")
        self.assertEqual(self.url.text(), DEFAULT_SNOMED_URLS["hermes"])
        self.assertEqual(PARAMS.api.snomed_url, DEFAULT_SNOMED_URLS["hermes"])
        self.choose("snowstorm")
        self.assertEqual(PARAMS.api.snomed_api_schema, "snowstorm")
        self.assertEqual(
            PARAMS.api.snomed_url, DEFAULT_SNOMED_URLS["snowstorm"]
        )

    def test_typed_url_survives_a_schema_change(self):
        self.url.setText("http://my.host:1234/")
        self.choose("hermes")
        self.assertEqual(self.url.text(), "http://my.host:1234/")
        self.assertEqual(PARAMS.api.snomed_url, "http://my.host:1234/")
        self.assertEqual(PARAMS.api.snomed_api_schema, "hermes")
        self.assertEqual(
            self.url.placeholderText(), DEFAULT_SNOMED_URLS["hermes"]
        )

    def test_rf2_asks_for_a_directory(self):
        self.combo.setCurrentIndex(self.combo.findText("RF2"))
        self.assertEqual(PARAMS.api.snomed_api_schema, "rf2")
        self.assertEqual(
            self.window.snomed_url_label.text(), "RF2 Snapshot directory:"
        )
        self.assertEqual(self.url.text(), "")
        self.assertEqual(PARAMS.api.snomed_url, "")
        self.choose("hermes")
        self.assertEqual(self.window.snomed_url_label.text(), "Endpoint URL:")
        self.assertEqual(self.url.text(), DEFAULT_SNOMED_URLS["hermes"])

    def test_typing_updates_params(self):
        self.url.setText("http://other:1/")
        self.assertEqual(PARAMS.api.snomed_url, "http://other:1/")

    def test_empty_url_falls_back_to_the_default_of_the_schema(self):
        self.url.setText("")
        self.assertEqual(
            PARAMS.api.snomed_url, DEFAULT_SNOMED_URLS["snowstorm"]
        )
        self.choose("hermes")
        self.url.setText("")
        self.assertEqual(PARAMS.api.snomed_url, DEFAULT_SNOMED_URLS["hermes"])

    def test_empty_field_gets_the_new_default_on_schema_change(self):
        self.url.setText("")
        self.choose("hermes")
        self.assertEqual(self.url.text(), DEFAULT_SNOMED_URLS["hermes"])
        self.assertEqual(PARAMS.api.snomed_url, DEFAULT_SNOMED_URLS["hermes"])

    def test_reset_ui_shows_params_without_rewriting_them(self):
        PARAMS.api.snomed_api_schema = "hermes"
        PARAMS.api.snomed_url = "http://kept.host:9/"
        self.window.reset_ui()
        self.assertEqual(self.combo.currentText(), "Hermes")
        self.assertEqual(self.url.text(), "http://kept.host:9/")
        self.assertEqual(
            self.url.placeholderText(), DEFAULT_SNOMED_URLS["hermes"]
        )
        self.assertEqual(PARAMS.api.snomed_api_schema, "hermes")
        self.assertEqual(PARAMS.api.snomed_url, "http://kept.host:9/")


if __name__ == "__main__":
    unittest.main()
