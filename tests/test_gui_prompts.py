"""The prompt editor."""

import json
import unittest
from unittest import mock

from gui_support import QtWidgets, WindowTest

from bouzyges.parameters import (
    PARAMS,
    CompressionPromptParameters,
    S1PromptParameters,
)
from bouzyges.prompt.templates import DEFAULT_TEMPLATES

if QtWidgets is not None:
    from PyQt6 import QtGui

    from bouzyges.gui import prompt_editor
    from bouzyges.gui.prompt_editor import (
        CompressionPromptDialog,
        LLMPromptDialog,
        S1PromptDialog,
        StructuredPromptDialog,
        irc_html,
    )

PARTS = [{"role": "user", "content": [{"type": "text", "text": "{section}"}]}]


class PromptEditorTest(WindowTest):
    def editor(self, mode, dialog=LLMPromptDialog):
        editor = dialog(None, mode)
        self.addCleanup(editor.deleteLater)
        return editor

    def compression(self, mode):
        return self.editor(mode, CompressionPromptDialog)

    def answer(self, button: str):
        buttons = QtWidgets.QMessageBox.StandardButton
        return mock.patch.object(
            QtWidgets.QMessageBox,
            "question",
            return_value=getattr(buttons, button),
        )

    def test_structured_prompts_are_kept_apart(self):
        self.addCleanup(
            setattr,
            PARAMS.llm,
            "structured_prompts",
            PARAMS.llm.structured_prompts,
        )
        for mode in ("blocks", "json"):
            with self.subTest(mode):
                dialog = StructuredPromptDialog(None, mode)
                self.assertTrue(dialog.save_button.isEnabled())
                self.assertEqual(dialog.parameters().model_dump(), {})
                self.assertIn("True", dialog.words_tab.example_html())
                for tab in dialog.templates.values():
                    self.assertNotIn("[", tab.example_html())
        dialog.words_tab.fields["aye"].setText("Yes")
        dialog.accept()
        self.assertEqual(
            PARAMS.llm.structured_prompts.model_dump(),
            {"words": {"aye": "Yes"}},
        )
        self.assertEqual(PARAMS.llm.prompts.model_dump(), {})

    def test_untouched_prompts_stay_default(self):
        for mode in ("blocks", "json"):
            with self.subTest(mode=mode):
                editor = self.editor(mode)
                self.assertTrue(editor.save_button.isEnabled())
                self.assertEqual(editor.tabs.count(), 5)
                editor.accept()
                self.assertEqual(PARAMS.llm.prompts.model_dump(), {})

    def test_cells(self):
        editor = self.compression("blocks")
        tab = editor.templates["note_compression"]
        first = tab.cells[0]
        self.assertEqual(first.role.currentText(), "system")
        self.assertFalse(first.role.isEnabled())
        self.assertFalse(first.remove_button.isEnabled())

        tab.add_button.click()
        tab.cells[-1].content.setPlainText("Hi {term}")
        self.assertFalse(editor.save_button.isEnabled())
        self.assertIn("Unknown {term}", tab.error.text())
        self.assertIn("(!)", editor.tabs.tabText(0))

        tab.cells[-1].content.setPlainText("Hi")
        tab.cells[-1].role.setCurrentText("assistant")
        self.assertTrue(editor.save_button.isEnabled())
        editor.accept()
        self.assertEqual(
            PARAMS.llm.compression_prompts.note_compression[-1],
            {"role": "assistant", "content": "Hi"},
        )

        tab = self.compression("blocks").templates["note_compression"]
        tab.cells[-1].remove_button.click()
        self.assertEqual(len(tab.cells), 2)

    def test_optional_cells(self):
        tab = self.editor("blocks").templates["supertype"]
        self.assertEqual(
            [cell.optional.isChecked() for cell in tab.cells],
            [False, False, True, False],
        )
        editor = self.editor("blocks")
        editor.templates["supertype"].cells[1].optional.setChecked(True)
        editor.accept()
        self.assertIs(PARAMS.llm.prompts.supertype[1]["only_if_filled"], True)
        tab = self.editor("blocks").templates["supertype"]
        self.assertTrue(tab.cells[1].optional.isChecked())

    def test_special_cells_are_explained(self):
        editor = self.editor("blocks")
        first, second = editor.templates["supertype"].cells[:2]
        first_note = prompt_editor.FIRST_CELL_NOTE
        escape_note = prompt_editor.ESCAPE_NOTE
        self.assertEqual(first.mark.text(), "?!")
        self.assertEqual(first.mark.toolTip().count("<p>"), 2)
        self.assertEqual(
            first.mark.accessibleName(), "First cell, Escape instruction"
        )
        self.assertEqual(
            first.mark.accessibleDescription(),
            f"{first_note}\n\n{escape_note}",
        )
        self.assertTrue(second.mark.isHidden())

        second.content.insertPlainText("{escape_instruction}")
        self.assertFalse(second.mark.isHidden())
        self.assertEqual(second.mark.text(), "!")
        self.assertEqual(second.mark.accessibleDescription(), escape_note)
        second.content.setPlainText("{term}")
        self.assertTrue(second.mark.isHidden())

        first.content.setPlainText("Text")
        self.assertEqual(first.mark.text(), "?")
        self.assertEqual(first.mark.accessibleDescription(), first_note)

    def test_what_cells_can_not_show_is_kept(self):
        PARAMS.llm.compression_prompts = CompressionPromptParameters(
            note_compression=PARTS
        )
        editor = self.compression("blocks")
        tab = editor.templates["note_compression"]
        self.assertFalse(tab.notice.isHidden())
        self.assertEqual(tab.cells, [])
        editor.accept()
        self.assertEqual(PARAMS.llm.compression_prompts.note_compression, PARTS)

    def test_json(self):
        editor = self.compression("json")
        tab = editor.templates["note_compression"]
        tab.editor.setPlainText("[")
        self.assertFalse(editor.save_button.isEnabled())
        self.assertFalse(tab.example_button.isEnabled())
        self.assertIn("Not valid JSON", tab.error.text())

        tab.editor.setPlainText(json.dumps(PARTS))
        self.assertTrue(editor.save_button.isEnabled())
        editor.accept()
        self.assertEqual(PARAMS.llm.compression_prompts.note_compression, PARTS)

    def test_cancel(self):
        editor = self.editor("json")
        editor.words_tab.fields["aye"].setText("YES")
        editor.reject()
        self.assertEqual(PARAMS.llm.prompts.model_dump(), {})

    def test_words(self):
        editor = self.editor("blocks")
        editor.words_tab.fields["aye"].setText("NAY")
        self.assertFalse(editor.save_button.isEnabled())
        editor.words_tab.fields["aye"].setText("YES")
        editor.accept()
        self.assertEqual(
            PARAMS.llm.prompts.model_dump(), {"words": {"aye": "YES"}}
        )

    def test_reset_is_confirmed(self):
        PARAMS.llm.compression_prompts = CompressionPromptParameters(
            note_compression=PARTS
        )
        editor = self.compression("blocks")
        tab = editor.templates["note_compression"]
        with self.answer("No"):
            tab.reset_button.click()
        self.assertEqual(tab.template(), PARTS)
        with self.answer("Yes"):
            tab.reset_button.click()
        self.assertEqual(
            tab.template(), list(DEFAULT_TEMPLATES["note_compression"])
        )
        editor.accept()
        self.assertEqual(PARAMS.llm.compression_prompts.model_dump(), {})

    def test_examples(self):
        editor = self.editor("blocks")
        editor.words_tab.fields["aye"].setText("YES")
        said = editor.templates["attr_presence"].example_html()
        self.assertIn("[YES]", said)
        for tab in (*editor.templates.values(), editor.words_tab):
            text = tab.example_html()
            self.assertIn("&lt;system&gt;", text)
            self.assertNotIn("{", text)
        shown = []
        with mock.patch.object(
            prompt_editor.ExampleDialog,
            "exec",
            lambda dialog: shown.append(dialog.view.toPlainText()),
        ):
            editor.templates["supertype"].example_button.click()
        self.assertIn("Options, in no particular order:", shown[0])
        irc_html(PARTS)

    def test_a_message_is_one_entry_of_the_example(self):
        text = "one\r\ntwo\nthree\n"
        document = QtGui.QTextDocument()
        document.setHtml(irc_html([{"role": "user", "content": text}]))
        said = document.toPlainText()
        self.assertEqual(said.count("<user>"), 1)
        # Line breaks within one cell of the table, not further entries
        self.assertEqual(said.split(), ["<user>", "one", "two", "three"])

    def test_placeholders_are_bold(self):
        editor = self.compression("json")
        document = editor.templates["note_compression"].editor.document()
        self.app.processEvents()
        bold = []
        block = document.begin()
        while block.isValid():
            for span in block.layout().formats():
                self.assertEqual(
                    span.format.fontWeight(), QtGui.QFont.Weight.Bold
                )
                bold.append(block.text()[span.start :][: span.length])
            block = block.next()
        self.assertEqual(bold, ["{section}"])

    def test_advanced_step_opens_both(self):
        window = self.open_window()
        opened = []
        with mock.patch.object(
            QtWidgets.QDialog,
            "exec",
            lambda editor: opened.append(editor.windowTitle()),
        ):
            window.advanced.blocks_button.click()
            window.advanced.json_button.click()
            window.advanced.compression_blocks_button.click()
            window.advanced.s1_blocks_button.click()
            window.advanced.s1_json_button.click()
        self.assertEqual(
            opened,
            [
                "Plain text prompts as blocks",
                "Plain text prompts as JSON",
                "Guide compression prompt as blocks",
                "System One prompts as blocks",
                "System One prompts as JSON",
            ],
        )


class S1PromptDialogTest(WindowTest):
    def dialog(self, mode):
        dialog = S1PromptDialog(None, mode)
        self.addCleanup(dialog.deleteLater)
        return dialog

    def test_untouched_prompts_stay_default(self):
        for mode in ("blocks", "json"):
            with self.subTest(mode=mode):
                dialog = self.dialog(mode)
                self.assertEqual(dialog.tabs.count(), 8)
                self.assertTrue(dialog.save_button.isEnabled())
                dialog.accept()
                self.assertEqual(PARAMS.s1.prompts.model_dump(), {})

    def test_only_changed_fields_are_saved_and_shown_again(self):
        dialog = self.dialog("blocks")
        editors = dialog.templates["attr_presence"].editors
        editors["when_true"].setPlainText("Present.")
        dialog.accept()
        self.assertEqual(
            PARAMS.s1.prompts.model_dump(),
            {"attr_presence": {"when_true": "Present."}},
        )
        shown = self.dialog("json").templates["attr_presence"].fields()
        self.assertEqual(shown["when_true"], "Present.")

    def test_mistakes_block_saving(self):
        dialog = self.dialog("blocks")
        editor = dialog.templates["supertype"].editors["instructions"]
        editor.setPlainText("Which one for {attribute}?")
        self.assertFalse(dialog.save_button.isEnabled())
        self.assertIn("{term}", dialog.templates["supertype"].error.text())

    def test_state_as_json(self):
        dialog = self.dialog("json")
        editor = dialog.state_tab.editor
        editor.setPlainText('{"t": "{term}"}')
        self.assertFalse(dialog.save_button.isEnabled())
        editor.setPlainText('{"t": "{term}", "c": "{term_context}"}')
        example = dialog.templates["supertype"].example_html()
        self.assertIn("&quot;c&quot;", example)
        dialog.accept()
        self.assertEqual(
            PARAMS.s1.prompts.model_dump(),
            {"state": {"t": "{term}", "c": "{term_context}"}},
        )

    def test_state_as_cells(self):
        dialog = self.dialog("blocks")
        tab = dialog.state_tab
        first, second = tab.cells
        second.key.setText("term")
        self.assertIn("same key name", tab.error.text())
        second.key.setText("")
        self.assertIn("needs a key name", tab.error.text())
        second.key.setText("about")
        tab.add()
        added = tab.cells[-1]
        added.key.setText("task")
        added.content.setPlainText("coding")
        first.key.setText("name")
        dialog.accept()
        self.assertEqual(
            list(PARAMS.s1.prompts.state),
            ["name", "about", "task"],
        )
        tab = self.dialog("blocks").state_tab
        tab.remove(tab.cells[-1])
        self.assertEqual(list(tab.template()), ["name", "about"])

    def test_nested_state_is_kept_by_the_cells(self):
        nested = {"a": "{term}", "b": {"c": "{term_context}"}}
        PARAMS.s1.prompts = S1PromptParameters(state=nested)
        dialog = self.dialog("blocks")
        self.assertFalse(dialog.state_tab.notice.isHidden())
        self.assertEqual(dialog.state_tab.cells, [])
        dialog.accept()
        self.assertEqual(PARAMS.s1.prompts.state, nested)

    def test_example_is_the_request(self):
        dialog = self.dialog("blocks")
        for name, tab in dialog.templates.items():
            with self.subTest(name=name):
                text = tab.example_html()
                self.assertIn("information_about_the_term", text)
                self.assertNotIn("{term}", text)


if __name__ == "__main__":
    unittest.main()
