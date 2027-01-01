"""SNOMED server options of the window, run headless (offscreen Qt)."""

import unittest

from gui_support import WindowTest

from bouzyges.parameters import PARAMS
from bouzyges.parameters.defaults import DEFAULT_SNOMED_URLS


class TestSnomedOptions(WindowTest):
    def setUp(self) -> None:
        super().setUp()
        self.window = self.open_window()
        self.combo = self.window.snomed.schema_options
        self.url = self.window.snomed.url_input

    def choose(self, schema: str) -> None:
        self.combo.setCurrentIndex(
            self.combo.findText(f"{schema.capitalize()} API")
        )

    def choose_files(self) -> None:
        self.combo.setCurrentIndex(
            self.combo.findText("RF2 files (recommended)")
        )

    def test_rf2_is_listed_first(self):
        self.assertEqual(self.combo.itemText(0), "RF2 files (recommended)")

    def test_starts_on_the_configured_schema(self):
        self.assertEqual(self.combo.currentText(), "Snowstorm API")
        self.assertEqual(self.url.text(), DEFAULT_SNOMED_URLS["snowstorm"])
        self.assertEqual(
            self.url.placeholderText(), DEFAULT_SNOMED_URLS["snowstorm"]
        )

    def test_choosing_a_schema_updates_params_and_placeholder(self):
        self.choose("hermes")
        self.assertEqual(PARAMS.snomed.api_schema, "hermes")
        self.assertEqual(
            self.url.placeholderText(), DEFAULT_SNOMED_URLS["hermes"]
        )

    def test_default_url_follows_the_schema(self):
        self.choose("hermes")
        self.assertEqual(self.url.text(), DEFAULT_SNOMED_URLS["hermes"])
        self.assertEqual(PARAMS.snomed.url, DEFAULT_SNOMED_URLS["hermes"])
        self.choose("snowstorm")
        self.assertEqual(PARAMS.snomed.api_schema, "snowstorm")
        self.assertEqual(PARAMS.snomed.url, DEFAULT_SNOMED_URLS["snowstorm"])

    def test_typed_url_survives_a_schema_change(self):
        self.url.setText("http://my.host:1234/")
        self.choose("hermes")
        self.assertEqual(self.url.text(), "http://my.host:1234/")
        self.assertEqual(PARAMS.snomed.url, "http://my.host:1234/")
        self.assertEqual(PARAMS.snomed.api_schema, "hermes")
        self.assertEqual(
            self.url.placeholderText(), DEFAULT_SNOMED_URLS["hermes"]
        )

    def test_rf2_has_no_address(self):
        self.url.setText("http://kept.host:9/")
        self.choose_files()
        self.assertEqual(PARAMS.snomed.api_schema, "rf2")
        self.assertEqual(PARAMS.snomed.url, "")
        self.assertTrue(self.window.snomed.url_box.isHidden())
        self.assertFalse(self.window.snomed.release_box.isHidden())
        # What was typed for a server is not lost
        self.choose("hermes")
        self.assertEqual(PARAMS.snomed.url, "http://kept.host:9/")
        self.assertFalse(self.window.snomed.url_box.isHidden())
        self.assertTrue(self.window.snomed.release_box.isHidden())

    def test_typing_updates_params(self):
        self.url.setText("http://other:1/")
        self.assertEqual(PARAMS.snomed.url, "http://other:1/")

    def test_empty_url_falls_back_to_the_default_of_the_schema(self):
        self.url.setText("")
        self.assertEqual(PARAMS.snomed.url, DEFAULT_SNOMED_URLS["snowstorm"])
        self.choose("hermes")
        self.url.setText("")
        self.assertEqual(PARAMS.snomed.url, DEFAULT_SNOMED_URLS["hermes"])

    def test_empty_field_gets_the_new_default_on_schema_change(self):
        self.url.setText("")
        self.choose("hermes")
        self.assertEqual(self.url.text(), DEFAULT_SNOMED_URLS["hermes"])
        self.assertEqual(PARAMS.snomed.url, DEFAULT_SNOMED_URLS["hermes"])

    def test_loading_shows_params_without_rewriting_them(self):
        PARAMS.snomed.api_schema = "hermes"
        PARAMS.snomed.url = "http://kept.host:9/"
        self.window.load_pages()
        self.assertEqual(self.combo.currentText(), "Hermes API")
        self.assertEqual(self.url.text(), "http://kept.host:9/")
        self.assertEqual(
            self.url.placeholderText(), DEFAULT_SNOMED_URLS["hermes"]
        )
        self.assertEqual(PARAMS.snomed.api_schema, "hermes")
        self.assertEqual(PARAMS.snomed.url, "http://kept.host:9/")

    def test_only_a_typed_address_is_configured(self):
        given = PARAMS.snomed.model_fields_set
        self.choose("hermes")
        self.assertNotIn("url", given)
        self.url.setText("http://my.host/")
        self.assertIn("url", given)
        self.url.setText("")
        self.assertNotIn("url", given)


if __name__ == "__main__":
    unittest.main()
