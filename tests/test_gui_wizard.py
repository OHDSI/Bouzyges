"""The outline of the steps, their marks, and what each finds wrong."""

import json
import os
import unittest

from gui_support import WindowTest

from bouzyges.parameters import PARAMS
from bouzyges.utils.logger import LOGGER

try:
    from PyQt6 import sip
except ImportError:  # pragma: no cover
    sip = None


class NavigationTest(WindowTest):
    def setUp(self):
        super().setUp()
        self.window = self.open_window()

    def test_steps_are_listed_in_order(self):
        outline = self.window.outline
        self.assertEqual(
            [outline.item(i).text() for i in range(outline.count())],
            [
                "1. SNOMED CT source",
                "2. Editorial Guide",
                "3. System One",
                "4. Large Language Model",
                "5. Input",
                "6. Output",
                "7. Advanced",
                "8. Environment",
                "9. Review and run",
            ],
        )

    def test_next_and_back(self):
        self.assertFalse(self.window.back_button.isEnabled())
        self.window.next_button.click()
        self.assertEqual(self.window.stack.currentIndex(), 1)
        self.window.back_button.click()
        self.assertEqual(self.window.stack.currentIndex(), 0)

    def test_log_is_hidden_on_every_step_until_turned_on(self):
        panel = self.window.log_panel
        for index in range(len(self.window.steps)):
            self.window.go_to(index)
            self.assertFalse(panel.isVisibleTo(self.window))
        self.window.log_action.trigger()
        self.window.go_to(0)
        self.assertTrue(panel.isVisibleTo(self.window))
        self.window.log_action.trigger()
        self.assertFalse(panel.isVisibleTo(self.window))

    def test_any_step_can_be_opened_while_others_are_invalid(self):
        self.window.outline.setCurrentRow(8)
        self.assertEqual(self.window.stack.currentIndex(), 8)
        self.assertFalse(self.window.next_button.isEnabled())
        self.assertFalse(self.window.review.run_button.isEnabled())


class LogTest(WindowTest):
    def test_logging_survives_a_deleted_log_view(self):
        window = self.open_window()
        sip.delete(window.log_display.widget)
        LOGGER.warning("after the view")


class ValidationTest(WindowTest):
    def setUp(self):
        super().setUp()
        os.environ["OPENAI_API_KEY"] = "key"
        self.window = self.open_window()

    def test_request_parameters_are_checked(self):
        page = next(p for p in self.window.steps if p.title == "Advanced")
        page.options.setPlainText('{"temperature": 0}')
        self.assertEqual(PARAMS.llm.api_options, {"temperature": 0})
        self.assertFalse(page.problems())
        for text in ("{", "[1]", '{"model": "other"}'):
            with self.subTest(text=text):
                page.options.setPlainText(text)
                self.assert_invalid(page)
        self.assertEqual(PARAMS.llm.api_options, {"temperature": 0})
        page.options.setPlainText("")
        self.assertEqual(PARAMS.llm.api_options, {})

    def test_request_parameters_show_what_is_sent(self):
        page = next(p for p in self.window.steps if p.title == "Advanced")
        self.assertEqual(
            json.loads(page.options.toPlainText()), {"presence_penalty": -0.25}
        )
        self.assertEqual(page.options.placeholderText(), "")

    def assert_invalid(self, page):
        self.assertTrue(page.problems())
        self.assertFalse(self.window.is_marked_valid(page))
        self.assertFalse(self.window.review.run_button.isEnabled())

    def test_complete_settings_can_run(self):
        for page in self.window.steps[:-1]:
            with self.subTest(page=page.title):
                self.assertTrue(self.window.is_marked_valid(page))
        self.assertTrue(self.window.review.run_button.isEnabled())
        self.assertEqual(self.window.review.run_status.text(), "Status: Ready")

    def test_status_names_the_failing_step(self):
        self.window.inputs.file_input.setText("no such file")
        self.assertEqual(
            self.window.review.run_status.text(),
            'Status: Not ready, fix <a href="4">5. Input</a>',
        )

    def test_problem_is_shown_under_its_field(self):
        page = self.window.inputs
        error = page._errors[page.file_box]
        page.file_input.setText("no such file")
        self.assertIn("does not exist", error.text())
        self.assertTrue(error.isVisibleTo(page))
        page.file_input.setText(str(self.input))
        self.assertFalse(error.isVisibleTo(page))
        self.assertEqual(page.contents.text(), "0 terms in the file.")

    def test_a_step_is_marked_once_left(self):
        window = self.window
        index = window.steps.index(window.inputs)
        window.inputs.file_input.setText("")

        from bouzyges.gui.window import _mark

        def look(icon):
            return icon.pixmap(18, 18).toImage()

        item = window.outline.item(index)
        window.go_to(index)
        self.assertEqual(look(item.icon()), look(_mark(None)))
        window.go_to(0)
        self.assertEqual(look(item.icon()), look(_mark(False)))

    def test_variable_is_named_but_not_shown(self):
        os.environ["S1_ENDPOINT"] = "http://secret.test/"
        self.window.environment_changed()
        field = self.window.systemone.endpoint_field
        self.assertFalse(field.warning.isHidden())
        self.assertIn("S1_ENDPOINT", field.warning.text())
        self.assertNotIn("secret", field.warning.text())

    def test_endpoint_without_scheme(self):
        self.window.snomed.url_input.setText("localhost:8080")
        self.assert_invalid(self.window.snomed)

    def test_guide_directory_that_is_a_file(self):
        self.window.guide.dir_input.setText(str(self.input))
        self.assert_invalid(self.window.guide)

    def test_missing_key(self):
        del os.environ["OPENAI_API_KEY"]
        self.window.environment_changed()
        model = self.window.model
        self.assert_invalid(model)
        self.assertEqual(
            model.credential_status.text().splitlines(),
            ["OPENAI_API_KEY: not set", "OPENAI_BASE_URL: not set"],
        )

    def test_azure_needs_key_and_endpoint(self):
        model = self.window.model
        model.prompter_options.setCurrentIndex(1)
        self.assertEqual(len(model.problems()), 2)
        PARAMS.env.AZURE_API_KEY = "key"
        os.environ["AZURE_API_ENDPOINT"] = "https://a.example/"
        self.window.environment_changed()
        self.assertEqual(model.problems(), [])

    def test_each_prompter_has_its_endpoint_field(self):
        model = self.window.model
        openai, azure = model.endpoints["openai"], model.endpoints["azure"]
        self.assertTrue(openai.isVisibleTo(model))
        self.assertFalse(azure.isVisibleTo(model))
        openai.setText("http://local:1/v1")
        model.prompter_options.setCurrentIndex(1)
        self.assertFalse(openai.isVisibleTo(model))
        self.assertTrue(azure.isVisibleTo(model))
        azure.setText("https://a.example/")
        self.assertEqual(PARAMS.llm.azure_endpoint, "https://a.example/")
        self.assertEqual(PARAMS.llm.openai_endpoint, "http://local:1/v1")
        azure.setText("")
        self.assertIsNone(PARAMS.llm.azure_endpoint)

    def test_azure_endpoint_from_the_field_is_enough(self):
        model = self.window.model
        model.prompter_options.setCurrentIndex(1)
        PARAMS.env.AZURE_API_KEY = "key"
        model.endpoints["azure"].setText("https://a.example/")
        self.assertEqual(model.problems(), [])

    def test_missing_input_file(self):
        self.window.inputs.file_input.setText("no such file")
        self.assert_invalid(self.window.inputs)

    def test_input_without_required_columns(self):
        self.input.write_text("vocab,code,term\n", encoding="utf-8")
        self.window.refresh()
        self.assert_invalid(self.window.inputs)

    def test_output_directory_that_is_a_file(self):
        self.window.output.dir_input.setText(str(self.input))
        self.assert_invalid(self.window.output)

    def test_cache_that_is_a_directory(self):
        self.window.advanced.cache_input.setText(str(self.directory))
        self.assert_invalid(self.window.advanced)


if __name__ == "__main__":
    unittest.main()
