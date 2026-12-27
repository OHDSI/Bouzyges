"""The outline of the steps, their marks, and what each finds wrong."""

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
                "1. SNOMED source",
                "2. Editorial Guide",
                "3. Language model",
                "4. Input",
                "5. Output",
                "6. Advanced",
                "7. Review and run",
            ],
        )

    def test_next_and_back(self):
        self.assertFalse(self.window.back_button.isEnabled())
        self.window.next_button.click()
        self.assertEqual(self.window.stack.currentIndex(), 1)
        self.window.back_button.click()
        self.assertEqual(self.window.stack.currentIndex(), 0)

    def test_any_step_can_be_opened_while_others_are_invalid(self):
        self.window.outline.setCurrentRow(6)
        self.assertEqual(self.window.stack.currentIndex(), 6)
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
            'Status: Not ready, fix <a href="3">4. Input</a>',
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

    def test_endpoint_without_scheme(self):
        self.window.snomed.url_input.setText("localhost:8080")
        self.assert_invalid(self.window.snomed)

    def test_guide_directory_that_is_a_file(self):
        self.window.guide.dir_input.setText(str(self.input))
        self.assert_invalid(self.window.guide)

    def test_missing_key(self):
        self.window.model.credentials["OPENAI_API_KEY"].setText("")
        self.assertNotIn("OPENAI_API_KEY", os.environ)
        self.assert_invalid(self.window.model)

    def test_entered_key_reaches_the_environment(self):
        self.window.model.credentials["OPENAI_API_KEY"].setText("new-key")
        self.assertEqual(os.environ["OPENAI_API_KEY"], "new-key")
        self.assertEqual(PARAMS.env.OPENAI_API_KEY, "new-key")

    def test_azure_needs_key_and_endpoint(self):
        model = self.window.model
        model.prompter_options.setCurrentIndex(1)
        self.assertEqual(len(model.problems()), 2)
        model.credentials["AZURE_API_KEY"].setText("key")
        model.credentials["AZURE_API_ENDPOINT"].setText("https://a.example/")
        self.assertEqual(model.problems(), [])

    def test_missing_input_file(self):
        self.window.inputs.file_input.setText("no such file")
        self.assert_invalid(self.window.inputs)

    def test_input_without_required_columns(self):
        self.input.write_text("vocab,code,term\n", encoding="utf-8")
        self.window.refresh()
        self.assert_invalid(self.window.inputs)

    def test_missing_output_directory(self):
        self.window.output.dir_input.setText(str(self.directory / "none"))
        self.assert_invalid(self.window.output)

    def test_cache_in_missing_directory(self):
        self.window.advanced.cache_input.setText(
            str(self.directory / "none" / "cache.db")
        )
        self.assert_invalid(self.window.advanced)


if __name__ == "__main__":
    unittest.main()
