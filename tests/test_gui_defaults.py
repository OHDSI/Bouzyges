""" "Reset this page" puts the settings of one step back."""

from unittest import mock

from gui_support import QtWidgets, WindowTest

from bouzyges.parameters import PARAMS, RunParameters


class DefaultButtonTest(WindowTest):
    def setUp(self):
        super().setUp()
        self.window = self.open_window()

    def test_every_step_before_review_has_it(self):
        with_button = [
            hasattr(page, "default_button") for page in self.window.steps
        ]
        self.assertEqual(with_button, [True] * 8 + [False])

    def test_review_names_no_input_when_none_is_chosen(self):
        PARAMS.read.file = ""
        self.assertEqual(self.window.inputs.summary(), "No file chosen")

    def test_every_step_resets_its_own_settings(self):
        defaults = RunParameters()
        PARAMS.llm.model_id = "other"
        PARAMS.s1.model = "other"
        self.window.load_pages()
        self.window.model.default_button.click()
        self.assertEqual(PARAMS.llm.model_id, defaults.llm.model_id)
        self.assertEqual(
            self.window.model.model_input.text(), defaults.llm.model_id
        )
        self.assertEqual(PARAMS.s1.model, "other")
        for page in self.window.steps[:-1]:
            with self.subTest(page=page.title):
                page.default_button.click()
        self.assertEqual(PARAMS.s1.model, defaults.s1.model)
        self.assertNotIn("url", PARAMS.snomed.model_fields_set)

    def test_custom_prompts_are_not_dropped_unasked(self):
        PARAMS.llm.prompts.words = {"aye": "YES"}
        box = QtWidgets.QMessageBox
        with mock.patch.object(
            box, "question", return_value=box.StandardButton.No
        ):
            self.window.advanced.default_button.click()
        self.assertTrue(PARAMS.llm.prompts.model_dump())
