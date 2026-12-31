"""\
The dialogs that edit the custom prompts of the LLM and of System One, as
blocks or as JSON, and show what they look like when sent.
"""

import html
import json
from abc import ABCMeta, abstractmethod
from typing import Any, Literal

from PyQt6 import QtCore, QtGui, QtWidgets

from bouzyges.parameters import (
    PARAMS,
    PromptParameters,
    S1PromptParameters,
    WordParameters,
)
from bouzyges.prompt import OpenAIPromptFormat, Prompt
from bouzyges.prompt.base import Words
from bouzyges.prompt.systemone import (
    DEFAULT_S1_PROMPTS,
    EG_BACKGROUND,
    S1PromptFormat,
    state,
)
from bouzyges.prompt.templates import (
    DEFAULT_TEMPLATES,
    ONLY_IF_FILLED,
    PLACEHOLDER,
)
from bouzyges.prompt.validation import (
    LABELS,
    ROLES,
    S1_LABELS,
    WORDS_LABEL,
    check_message,
    check_s1_prompt,
    check_template,
    check_words,
    words_from,
)

from .pages.base import ERROR_STYLE
from .widgets import hint, set_icon

Mode = Literal["blocks", "json"]

# The roles whose messages can be nothing but a role and a text
BLOCK_ROLES = tuple(
    role
    for role in ROLES
    if not check_message({"role": role, "content": "text"})
)
NOT_BLOCKS = (
    "This prompt holds something that cells can not show, such as content "
    "parts, other fields or a first message that is not a system one. Edit it "
    "as JSON. It is kept as it is, unless you reset it."
)
NICK_COLOURS = {
    "system": "#c0392b",
    "developer": "#8e44ad",
    "user": "#2471a3",
    "assistant": "#1e8449",
}
OTHER_COLOUR = "#b9770e"

FIRST_CELL_NOTE = (
    "The first cell is always the system message: its role can not be changed "
    "and it can not be removed."
)
ESCAPE_NOTE = (
    "{escape_instruction} is the instruction that allows to refuse every "
    'option with "none of the above". It is empty when a question does not '
    'allow that, and with "Only if filled" checked, this whole message is then '
    "left out."
)

_TERM = "laparoscopic appendectomy"
_TERM_CONTEXT = "Removal of the appendix through small incisions."
_ATTRIBUTE = "Procedure site - Direct"
_ATTRIBUTE_CONTEXT = "The body structure that the procedure acts on."
_OPTIONS = ["Appendix structure", "Cecum structure"]
_CURRENT = "Intestinal structure"

S1_FIELD_LABELS = {
    "instructions": "What is asked (instructions)",
    "when_true": 'What a "yes" means (when_true)',
    "when_false": 'What a "no" means (when_false)',
    EG_BACKGROUND: (
        "Added when the Editorial Guide defines the attribute (eg_background)"
    ),
}


class PlaceholderHighlighter(QtGui.QSyntaxHighlighter):
    """Shows `{placeholders}` in bold."""

    def highlightBlock(self, text: str) -> None:
        bold = QtGui.QTextCharFormat()
        bold.setFontWeight(QtGui.QFont.Weight.Bold)
        for match in PLACEHOLDER.finditer(text):
            self.setFormat(match.start(), len(match[0]), bold)


def _editor(text: str = "") -> QtWidgets.QPlainTextEdit:
    editor = QtWidgets.QPlainTextEdit()
    editor.setTabChangesFocus(True)
    # PyQt drops the override unless the object is referred to
    editor.highlighter = PlaceholderHighlighter(editor.document())
    editor.setPlainText(text)
    return editor


def _error_label() -> QtWidgets.QLabel:
    label = QtWidgets.QLabel()
    label.setWordWrap(True)
    label.setTextFormat(QtCore.Qt.TextFormat.PlainText)
    label.setStyleSheet(ERROR_STYLE)
    return label


## Examples
def example_prompt(name: str, fmt: OpenAIPromptFormat) -> Prompt:
    """The prompt of the given kind, about a sample term."""
    match name:
        case "supertype":
            return fmt.form_supertype(
                _TERM,
                ["Appendectomy", "Laparoscopic procedure"],
                term_context=_TERM_CONTEXT,
                options_context={"Appendectomy": "Excision of the appendix."},
            )
        case "attr_presence":
            return fmt.form_attr_presence(
                _TERM, _ATTRIBUTE, _TERM_CONTEXT, _ATTRIBUTE_CONTEXT
            )
        case "attr_value":
            return fmt.form_attr_value(
                _TERM,
                _ATTRIBUTE,
                _OPTIONS,
                _TERM_CONTEXT,
                _ATTRIBUTE_CONTEXT,
            )
        case "subsumption":
            return fmt.form_subsumption(
                _TERM,
                "Excision of appendix",
                _TERM_CONTEXT,
                "Surgical removal of the appendix or a part of it.",
                "Procedure",
            )
        case _:
            return fmt.form_note_compression(
                f"{_ATTRIBUTE}\n{_ATTRIBUTE_CONTEXT} Use it for procedures "
                "that act on the structure itself."
            )


def _said(message: dict) -> str:
    """The text of a message; anything else it holds is only named."""
    content = message.get("content")
    if isinstance(content, str):
        said = [content]
    else:
        said = [
            part.get("text") or part.get("refusal") or f"[{part['type']}]"
            for part in content or ()
        ]
    said += [
        f"[{key}]"
        for key in message
        if key not in ("role", "content", "name", "tool_call_id")
    ]
    return "\n".join(said)


def irc_html(messages) -> str:
    """\
The messages as an excerpt of a chat: each is one entry under its role, and its
further lines stay indented beside that name.
"""
    rows = []
    for message in messages:
        role = message["role"]
        colour = NICK_COLOURS.get(role, OTHER_COLOUR)
        said = "<br>".join(
            html.escape(line)
            for line in _said(message).rstrip("\r\n").splitlines()
        )
        rows.append(
            '<tr><td align="right" style="white-space: nowrap; '
            f'color: {colour}; font-weight: bold;">&lt;{role}&gt;</td>'
            f'<td style="white-space: pre-wrap;">{said}</td></tr>'
        )
    return f'<table cellspacing="0" cellpadding="2">{"".join(rows)}</table>'


class ExampleDialog(QtWidgets.QDialog):
    def __init__(self, parent: QtWidgets.QWidget, content: str) -> None:
        super().__init__(parent)
        self.setWindowTitle("Example")
        self.view = QtWidgets.QTextBrowser()
        self.view.setFont(
            QtGui.QFontDatabase.systemFont(
                QtGui.QFontDatabase.SystemFont.FixedFont
            )
        )
        self.view.setHtml(content)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Close
        )
        buttons.rejected.connect(self.reject)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self.view)
        layout.addWidget(buttons)
        self.resize(720, 520)


def s1_example(name: str, fmt: S1PromptFormat) -> dict:
    """The request that asks the question of the given kind."""
    match name:
        case "supertype":
            question = fmt.supertype(
                _TERM, ["Appendectomy", "Laparoscopic procedure"]
            )
        case "attr_presence":
            question = fmt.attribute_presence(
                _TERM, _ATTRIBUTE, _ATTRIBUTE_CONTEXT
            )
        case "subsumption":
            question = fmt.subsumption(_TERM, "Excision of appendix")
        case _:
            form = (
                fmt.any_value_fits
                if name.startswith("any_value_fits")
                else fmt.attribute_value
            )
            question = form(
                _TERM,
                _ATTRIBUTE,
                _OPTIONS,
                _ATTRIBUTE_CONTEXT,
                _CURRENT if name.endswith("_narrow") else None,
            )
    return {
        "state": state(_TERM, _TERM_CONTEXT),
        "questions": {name: question},
    }


class _QtABCMeta(ABCMeta, type(QtWidgets.QWidget)):
    """Lets a Qt widget be an abstract base class."""


## Tabs
class Tab(QtWidgets.QWidget, metaclass=_QtABCMeta):
    """One tab of the editor: its fields, their problems and two buttons."""

    changed = QtCore.pyqtSignal()
    reset_question: str

    def __init__(self) -> None:
        super().__init__()
        self.body = QtWidgets.QVBoxLayout()
        self.error = _error_label()
        self.reset_button = QtWidgets.QPushButton("Reset to default")
        set_icon(self.reset_button, QtGui.QIcon.ThemeIcon.EditUndo)
        self.reset_button.clicked.connect(self.confirm_reset)
        self.example_button = QtWidgets.QPushButton("Show example")
        set_icon(
            self.example_button, QtGui.QIcon.ThemeIcon.DocumentPrintPreview
        )
        self.example_button.clicked.connect(self.show_example)

        buttons = QtWidgets.QHBoxLayout()
        buttons.addWidget(self.reset_button)
        buttons.addStretch()
        buttons.addWidget(self.example_button)

        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(self.body, 1)
        layout.addWidget(self.error)
        layout.addLayout(buttons)

    @abstractmethod
    def problems(self) -> list[str]:
        """Why what was edited can not be saved."""

    def check(self) -> bool:
        """Say what is wrong. Return whether nothing is."""
        problems = self.problems()
        self.error.setText("\n".join(problems))
        self.error.setVisible(bool(problems))
        self.example_button.setEnabled(not problems)
        return not problems

    def confirm_reset(self) -> None:
        buttons = QtWidgets.QMessageBox.StandardButton
        answer = QtWidgets.QMessageBox.question(
            self,
            "Are you sure?",
            self.reset_question,
            buttons.Yes | buttons.No,
            buttons.No,
        )
        if answer == buttons.Yes:
            self.reset()
            self.changed.emit()

    @abstractmethod
    def reset(self) -> None:
        """Put the default back."""

    @abstractmethod
    def example_html(self) -> str:
        """What is sent about a sample term, as rich text."""

    def show_example(self) -> None:
        ExampleDialog(self, self.example_html()).exec()


class TemplateTab(Tab):
    """The messages of one prompt."""

    reset_question = (
        "Replace this prompt with the default one? Your text of it is lost."
    )

    def __init__(self, name: str, template: Any, words_tab: "WordsTab") -> None:
        super().__init__()
        self.name = name
        self.words_tab = words_tab
        self.show_template(template)

    @abstractmethod
    def show_template(self, template: Any) -> None:
        """Fill the fields in."""

    @abstractmethod
    def template(self) -> Any:
        """What was edited, or ValueError if it can not be read."""

    def problems(self) -> list[str]:
        try:
            template = self.template()
        except ValueError as e:
            return [f"Not valid JSON: {e}"]
        return check_template(self.name, template)

    def reset(self) -> None:
        self.show_template(list(DEFAULT_TEMPLATES[self.name]))

    def example_html(self) -> str:
        # With the words as they are being edited, if they can be used
        words = self.words_tab.words()
        custom = PromptParameters(**{self.name: self.template()})
        if not check_words(words):
            custom.words = self.words_tab.parameters()
        fmt = OpenAIPromptFormat(custom)
        return irc_html(example_prompt(self.name, fmt).prompt_message)


class JsonTab(TemplateTab):
    def __init__(self, *args) -> None:
        self.editor = None
        super().__init__(*args)

    def show_template(self, template: Any) -> None:
        text = json.dumps(template, indent=2, ensure_ascii=False)
        if self.editor is None:
            self.editor = _editor(text)
            self.editor.textChanged.connect(self.changed)
            self.body.addWidget(self.editor)
        else:
            self.editor.setPlainText(text)

    def template(self) -> Any:
        return json.loads(self.editor.toPlainText())


class Cell(QtWidgets.QFrame):
    """A message: its role, its text and whether it is optional."""

    changed = QtCore.pyqtSignal()
    removed = QtCore.pyqtSignal()

    def __init__(self, message: dict, first: bool) -> None:
        super().__init__()
        self.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)
        self.role = QtWidgets.QComboBox()
        self.role.addItems(BLOCK_ROLES)
        self.role.setCurrentText(message["role"])
        self.role.setEnabled(not first)
        self.remove_button = QtWidgets.QPushButton("Remove")
        set_icon(self.remove_button, QtGui.QIcon.ThemeIcon.ListRemove)
        self.remove_button.setEnabled(not first)
        self.optional = QtWidgets.QCheckBox("Only if filled")
        self.optional.setToolTip(
            "Send this message only when every placeholder in it has a value."
        )
        self.optional.setChecked(message.get(ONLY_IF_FILLED, False))
        self.content = _editor(message["content"])
        self.content.setMinimumHeight(90)
        self.first = first
        self.mark = QtWidgets.QLabel()
        self.mark.setStyleSheet("font-weight: bold; padding: 0 6px;")

        top = QtWidgets.QHBoxLayout()
        top.addWidget(self.role)
        top.addWidget(self.optional)
        top.addWidget(self.mark)
        top.addStretch()
        top.addWidget(self.remove_button)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.content)
        # Shown after it has a parent, or it would be a window
        self.show_mark()

        self.content.textChanged.connect(self.show_mark)
        self.role.currentIndexChanged.connect(self.changed)
        self.content.textChanged.connect(self.changed)
        self.optional.toggled.connect(self.changed)
        self.remove_button.clicked.connect(self.removed)

    def show_mark(self) -> None:
        """Mark what is special about the cell, and explain it on hover."""
        notes = []
        if self.first:
            notes.append(("?", "First cell", FIRST_CELL_NOTE))
        if "{escape_instruction}" in self.content.toPlainText():
            notes.append(("!", "Escape instruction", ESCAPE_NOTE))
        explanation = [note for _, _, note in notes]
        self.mark.setText("".join(mark for mark, _, _ in notes))
        # As rich text, a long tooltip wraps
        self.mark.setToolTip(
            "".join(f"<p>{html.escape(note)}</p>" for note in explanation)
        )
        self.mark.setAccessibleName(", ".join(name for _, name, _ in notes))
        self.mark.setAccessibleDescription("\n\n".join(explanation))
        self.mark.setVisible(bool(notes))

    def message(self) -> dict:
        message = {
            "role": self.role.currentText(),
            "content": self.content.toPlainText(),
        }
        if self.optional.isChecked():
            message[ONLY_IF_FILLED] = True
        return message


def fits_cells(template: Any) -> bool:
    return (
        isinstance(template, list)
        and bool(template)
        and all(
            isinstance(message, dict)
            and message.keys() - {ONLY_IF_FILLED} == {"role", "content"}
            and isinstance(message.get(ONLY_IF_FILLED, False), bool)
            and message["role"] in BLOCK_ROLES
            and isinstance(message["content"], str)
            for message in template
        )
        and template[0]["role"] == "system"
    )


class BlocksTab(TemplateTab):
    def __init__(self, *args) -> None:
        self.cells: list[Cell] = []
        self.kept: Any = None  # A template that cells can not show
        self.notice = hint(NOT_BLOCKS)
        self.add_button = QtWidgets.QPushButton("Add cell")
        set_icon(self.add_button, QtGui.QIcon.ThemeIcon.ListAdd)
        holder = QtWidgets.QWidget()
        self.cell_layout = QtWidgets.QVBoxLayout(holder)
        self.cell_layout.addStretch()
        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setWidget(holder)
        super().__init__(*args)
        self.body.addWidget(self.notice)
        self.body.addWidget(self.scroll, 1)
        self.body.addWidget(
            self.add_button, 0, QtCore.Qt.AlignmentFlag.AlignLeft
        )
        self.body.addStretch()
        self.add_button.clicked.connect(self.add)

    def show_template(self, template: Any) -> None:
        for cell in list(self.cells):
            self._drop(cell)
        fits = fits_cells(template)
        self.kept = None if fits else template
        self.notice.setHidden(fits)
        self.scroll.setHidden(not fits)
        self.add_button.setHidden(not fits)
        if fits:
            for message in template:
                self._append(message)

    def _append(self, message: dict) -> None:
        cell = Cell(message, first=not self.cells)
        cell.changed.connect(self.changed)
        cell.removed.connect(lambda: self.remove(cell))
        self.cell_layout.insertWidget(len(self.cells), cell)
        self.cells.append(cell)

    def _drop(self, cell: Cell) -> None:
        self.cells.remove(cell)
        self.cell_layout.removeWidget(cell)
        cell.hide()
        cell.deleteLater()

    def add(self) -> None:
        self._append({"role": "user", "content": ""})
        self.changed.emit()

    def remove(self, cell: Cell) -> None:
        self._drop(cell)
        self.changed.emit()

    def template(self) -> Any:
        if not self.cells:
            return self.kept
        return [cell.message() for cell in self.cells]


class WordsTab(Tab):
    reset_question = (
        "Replace all special words with the default ones? Your words are lost."
    )
    FIELDS = (
        ("aye", 'AYE: the "yes" answer, {yes} in prompts'),
        ("nay", 'NAY: the "no" answer, {no} in prompts'),
        ("none", "NONE: refuses every option, {none}"),
        (
            "escape_instruction",
            "Instruction that allows to refuse, with {none}",
        ),
        ("none_of_the_above", "What the refusal is called among the options"),
    )

    def __init__(self, custom: WordParameters | None) -> None:
        super().__init__()
        self.fields: dict[str, QtWidgets.QWidget] = {}
        self.body.addWidget(
            hint("Answers are written and read in square brackets.")
        )
        for name, label in self.FIELDS:
            if name == "escape_instruction":
                field = _editor()
                field.setMaximumHeight(110)
            else:
                field = QtWidgets.QLineEdit()
            field.textChanged.connect(self.changed)
            self.fields[name] = field
            self.body.addWidget(QtWidgets.QLabel(label))
            self.body.addWidget(field)
        self.body.addStretch()
        self.show_words(words_from(custom))

    def show_words(self, words: Words) -> None:
        for name, field in self.fields.items():
            value = getattr(words, name)
            if isinstance(field, QtWidgets.QLineEdit):
                field.setText(value)
            else:
                field.setPlainText(value)

    def words(self) -> Words:
        return Words(
            **{
                name: field.text()
                if isinstance(field, QtWidgets.QLineEdit)
                else field.toPlainText()
                for name, field in self.fields.items()
            }
        )

    def parameters(self) -> WordParameters | None:
        """The words that differ from the default ones."""
        words, default = self.words(), Words()
        changed = {
            name: getattr(words, name)
            for name in self.fields
            if getattr(words, name) != getattr(default, name)
        }
        return WordParameters(**changed) if changed else None

    def problems(self) -> list[str]:
        return check_words(self.words())

    def reset(self) -> None:
        self.show_words(Words())

    def example_html(self) -> str:
        fmt = OpenAIPromptFormat(PromptParameters(words=self.parameters()))
        # A choice and a yes-or-no question show every word
        return irc_html(
            [
                message
                for name in ("supertype", "attr_presence")
                for message in example_prompt(name, fmt).prompt_message
            ]
        )


class S1Tab(Tab):
    """The texts of one System One question."""

    reset_question = TemplateTab.reset_question

    def __init__(self, name: str, fields: dict[str, str]) -> None:
        super().__init__()
        self.name = name
        self.show_fields(fields)

    @abstractmethod
    def show_fields(self, fields: dict[str, str]) -> None:
        """Fill the editors in."""

    @abstractmethod
    def fields(self) -> Any:
        """What was edited, or ValueError if it can not be read."""

    def problems(self) -> list[str]:
        try:
            fields = self.fields()
        except ValueError as e:
            return [f"Not valid JSON: {e}"]
        return check_s1_prompt(self.name, fields)

    def reset(self) -> None:
        self.show_fields(DEFAULT_S1_PROMPTS[self.name])

    def example_html(self) -> str:
        custom = S1PromptParameters(**{self.name: self.fields()})
        request = s1_example(self.name, S1PromptFormat(custom))
        text = json.dumps(request, indent=2, ensure_ascii=False)
        return f'<pre style="white-space: pre-wrap;">{html.escape(text)}</pre>'


class S1BlocksTab(S1Tab):
    def __init__(self, *args) -> None:
        self.editors: dict[str, QtWidgets.QPlainTextEdit] = {}
        super().__init__(*args)
        self.body.addStretch()

    def show_fields(self, fields: dict[str, str]) -> None:
        for name, text in fields.items():
            if name in self.editors:
                self.editors[name].setPlainText(text)
                continue
            editor = self.editors[name] = _editor(text)
            editor.textChanged.connect(self.changed)
            self.body.addWidget(QtWidgets.QLabel(S1_FIELD_LABELS[name]))
            self.body.addWidget(editor)

    def fields(self) -> Any:
        return {
            name: editor.toPlainText() for name, editor in self.editors.items()
        }


class S1JsonTab(S1Tab):
    def __init__(self, *args) -> None:
        self.editor = None
        super().__init__(*args)

    def show_fields(self, fields: dict[str, str]) -> None:
        text = json.dumps(fields, indent=2, ensure_ascii=False)
        if self.editor is None:
            self.editor = _editor(text)
            self.editor.textChanged.connect(self.changed)
            self.body.addWidget(self.editor)
        else:
            self.editor.setPlainText(text)

    def fields(self) -> Any:
        return json.loads(self.editor.toPlainText())


## Dialogs
class PromptDialog(QtWidgets.QDialog, metaclass=_QtABCMeta):
    """\
A tab for each prompt. It edits a copy of the settings, which Save puts back.
Save is disabled while anything is wrong.
"""

    subject: str

    def __init__(self, parent: QtWidgets.QWidget | None, mode: Mode) -> None:
        super().__init__(parent)
        shown = "JSON" if mode == "json" else "blocks"
        self.setWindowTitle(f"{self.subject} as {shown}")

        self.tabs = QtWidgets.QTabWidget()
        self.titles = []
        for title, page in self.pages(mode):
            self.titles.append(title)
            self.tabs.addTab(page, title)
            page.changed.connect(self.validate)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Save
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        self.save_button = buttons.button(
            QtWidgets.QDialogButtonBox.StandardButton.Save
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self.tabs)
        layout.addWidget(buttons)
        self.resize(760, 640)
        self.validate()

    @abstractmethod
    def pages(self, mode: Mode) -> list[tuple[str, Tab]]:
        """The title and the tab of each prompt."""

    @abstractmethod
    def save(self) -> None:
        """Put what was edited into PARAMS."""

    def validate(self) -> None:
        valid = True
        for index, title in enumerate(self.titles):
            good = self.tabs.widget(index).check()
            self.tabs.setTabText(index, title if good else f"{title} (!)")
            valid &= good
        self.save_button.setEnabled(valid)

    def accept(self) -> None:
        self.save()
        super().accept()


class LLMPromptDialog(PromptDialog):
    subject = "LLM prompts"

    def pages(self, mode: Mode) -> list[tuple[str, Tab]]:
        custom = PARAMS.llm.prompts
        self.words_tab = WordsTab(custom.words)
        tab_type = JsonTab if mode == "json" else BlocksTab
        self.templates: dict[str, TemplateTab] = {}
        for name in DEFAULT_TEMPLATES:
            template = getattr(custom, name)
            if template is None:
                template = list(DEFAULT_TEMPLATES[name])
            self.templates[name] = tab_type(name, template, self.words_tab)
        return [
            *((LABELS[name], tab) for name, tab in self.templates.items()),
            (WORDS_LABEL, self.words_tab),
        ]

    def parameters(self) -> PromptParameters:
        """What was edited, without what is as by default."""
        changed = {
            name: tab.template()
            for name, tab in self.templates.items()
            if tab.template() != list(DEFAULT_TEMPLATES[name])
        }
        return PromptParameters(**changed, words=self.words_tab.parameters())

    def save(self) -> None:
        PARAMS.llm.prompts = self.parameters()


class S1PromptDialog(PromptDialog):
    subject = "System One prompts"

    def pages(self, mode: Mode) -> list[tuple[str, Tab]]:
        tab_type = S1JsonTab if mode == "json" else S1BlocksTab
        current = S1PromptFormat(PARAMS.s1.prompts).templates
        self.templates: dict[str, S1Tab] = {
            name: tab_type(name, fields) for name, fields in current.items()
        }
        return [(S1_LABELS[name], tab) for name, tab in self.templates.items()]

    def parameters(self) -> S1PromptParameters:
        """What was edited, without what is as by default."""
        changed = {}
        for name, tab in self.templates.items():
            default = DEFAULT_S1_PROMPTS[name]
            fields = {
                key: text
                for key, text in tab.fields().items()
                if text != default[key]
            }
            if fields:
                changed[name] = fields
        return S1PromptParameters(**changed)

    def save(self) -> None:
        PARAMS.s1.prompts = self.parameters()
