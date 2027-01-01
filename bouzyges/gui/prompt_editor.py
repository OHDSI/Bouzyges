"""\
The dialogs that edit the custom prompts of the LLM and of System One, as
blocks or as JSON, and show what they look like when sent.
"""

import html
import json
from abc import ABCMeta, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from PyQt6 import QtCore, QtGui, QtWidgets

from bouzyges.parameters import (
    CompressionPromptParameters,
    PARAMS,
    PromptParameters,
    S1PromptParameters,
    StructuredPromptParameters,
    WordParameters,
)
from bouzyges.prompt import (
    OpenAIPromptFormat,
    Prompt,
    StructuredPromptFormat,
)
from bouzyges.prompt.base import StructuredWords, Words
from bouzyges.prompt.systemone import (
    DEFAULT_S1_PROMPTS,
    DEFAULT_S1_STATE,
    EG_BACKGROUND,
    SAMPLE_ATTRIBUTE,
    SAMPLE_ATTRIBUTE_CONTEXT,
    SAMPLE_OPTIONS,
    SAMPLE_TERM,
    SAMPLE_TERM_CONTEXT,
    S1PromptFormat,
    example,
)
from bouzyges.prompt.templates import (
    DEFAULT_TEMPLATES,
    ONLY_IF_FILLED,
    PLACEHOLDER,
    STRUCTURED_TEMPLATES,
    Template,
)
from bouzyges.prompt.validation import (
    LABELS,
    ROLES,
    S1_LABELS,
    STATE_LABEL,
    WORDS_LABEL,
    check_message,
    check_s1_prompt,
    check_s1_state,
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


# Every field has to be filled in, `instructions` included, though the API does
# not require them and Jev answers without any: they are what tells the model the
# term, the attribute and what is being decided
S1_FIELD_NOTES = {
    "instructions": "What is asked.",
    "when_true": 'What a "yes" means.',
    "when_false": 'What a "no" means.',
    EG_BACKGROUND: (
        "Added to the instructions when the Editorial Guide defines the "
        "attribute."
    ),
}
STATE_NOT_BLOCKS = (
    "This state holds something that cells can not show: an object, a list or "
    "a value that is not a text. Edit it as JSON. It is kept as it is, unless "
    "you reset it."
)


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
                SAMPLE_TERM,
                ["Appendectomy", "Laparoscopic procedure"],
                term_context=SAMPLE_TERM_CONTEXT,
                options_context={"Appendectomy": "Excision of the appendix."},
            )
        case "attr_presence":
            return fmt.form_attr_presence(
                SAMPLE_TERM,
                SAMPLE_ATTRIBUTE,
                SAMPLE_TERM_CONTEXT,
                SAMPLE_ATTRIBUTE_CONTEXT,
            )
        case "attr_value":
            return fmt.form_attr_value(
                SAMPLE_TERM,
                SAMPLE_ATTRIBUTE,
                SAMPLE_OPTIONS,
                SAMPLE_TERM_CONTEXT,
                SAMPLE_ATTRIBUTE_CONTEXT,
            )
        case "subsumption":
            return fmt.form_subsumption(
                SAMPLE_TERM,
                "Excision of appendix",
                SAMPLE_TERM_CONTEXT,
                "Surgical removal of the appendix or a part of it.",
                "Procedure",
            )
        case _:
            return fmt.form_note_compression(
                f"{SAMPLE_ATTRIBUTE}\n{SAMPLE_ATTRIBUTE_CONTEXT} Use it for procedures "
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


class _QtABCMeta(ABCMeta, type(QtWidgets.QWidget)):
    """Lets a Qt widget be an abstract base class."""


## Sets of LLM prompts
@dataclass(frozen=True)
class PromptSet:
    """What differs between the prompts of the two kinds of reply."""

    defaults: Mapping[str, Template]
    words: type[Words]
    parameters: type[PromptParameters] | type[StructuredPromptParameters]
    format: Callable[[Any], OpenAIPromptFormat]
    words_note: str


TEXT_PROMPTS = PromptSet(
    # The questions, as structured output has them: not the compression
    {name: DEFAULT_TEMPLATES[name] for name in STRUCTURED_TEMPLATES},
    Words,
    PromptParameters,
    OpenAIPromptFormat,
    "Answers are written and read in square brackets.",
)
STRUCTURED_OUTPUT_PROMPTS = PromptSet(
    STRUCTURED_TEMPLATES,
    StructuredWords,
    StructuredPromptParameters,
    StructuredPromptFormat,
    "Answers are the values that the reply schema allows, without brackets.",
)


COMPRESSION_PROMPTS = PromptSet(
    {"note_compression": DEFAULT_TEMPLATES["note_compression"]},
    Words,
    CompressionPromptParameters,
    lambda custom: OpenAIPromptFormat(note_compression=custom.note_compression),
    "",
)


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
        self.prompt_set = words_tab.prompt_set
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
        self.show_template(list(self.prompt_set.defaults[self.name]))

    def example_html(self) -> str:
        # With the words as they are being edited, if they can be used
        words = self.words_tab.words()
        custom = self.prompt_set.parameters(**{self.name: self.template()})
        if "words" in type(custom).model_fields and not check_words(words):
            custom.words = self.words_tab.parameters()
        fmt = self.prompt_set.format(custom)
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
    """A framed text, with a row of what is said about it above."""

    changed = QtCore.pyqtSignal()
    removed = QtCore.pyqtSignal()

    def __init__(self, text: str) -> None:
        super().__init__()
        self.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)
        self.content = _editor(text)
        self.content.setMinimumHeight(90)
        self.content.textChanged.connect(self.changed)
        self.top = QtWidgets.QHBoxLayout()
        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(self.top)
        layout.addWidget(self.content)

    def add_remove_button(self) -> None:
        self.remove_button = QtWidgets.QPushButton("Remove")
        set_icon(self.remove_button, QtGui.QIcon.ThemeIcon.ListRemove)
        self.remove_button.clicked.connect(self.removed)
        self.top.addWidget(self.remove_button)


class CellList(QtWidgets.QScrollArea):
    """Cells one below another."""

    def __init__(self) -> None:
        super().__init__()
        self.cells: list[Cell] = []
        holder = QtWidgets.QWidget()
        self.rows = QtWidgets.QVBoxLayout(holder)
        self.rows.addStretch()
        self.setWidgetResizable(True)
        self.setWidget(holder)

    def append(self, cell: Cell) -> None:
        self.rows.insertWidget(len(self.cells), cell)
        self.cells.append(cell)

    def drop(self, cell: Cell) -> None:
        self.cells.remove(cell)
        self.rows.removeWidget(cell)
        cell.hide()
        cell.deleteLater()

    def clear(self) -> None:
        for cell in list(self.cells):
            self.drop(cell)


def _add_button() -> QtWidgets.QPushButton:
    button = QtWidgets.QPushButton("Add cell")
    set_icon(button, QtGui.QIcon.ThemeIcon.ListAdd)
    return button


class MessageCell(Cell):
    """A message: its role, its text and whether it is optional."""

    def __init__(self, message: dict, first: bool) -> None:
        super().__init__(message["content"])
        self.role = QtWidgets.QComboBox()
        self.role.addItems(BLOCK_ROLES)
        self.role.setCurrentText(message["role"])
        self.role.setEnabled(not first)
        self.optional = QtWidgets.QCheckBox("Only if filled")
        self.optional.setToolTip(
            "Send this message only when every placeholder in it has a value."
        )
        self.optional.setChecked(message.get(ONLY_IF_FILLED, False))
        self.first = first
        self.mark = QtWidgets.QLabel()
        self.mark.setStyleSheet("font-weight: bold; padding: 0 6px;")

        self.top.addWidget(self.role)
        self.top.addWidget(self.optional)
        self.top.addWidget(self.mark)
        self.top.addStretch()
        self.add_remove_button()
        self.remove_button.setEnabled(not first)
        # Shown after it has a parent, or it would be a window
        self.show_mark()

        self.content.textChanged.connect(self.show_mark)
        self.role.currentIndexChanged.connect(self.changed)
        self.optional.toggled.connect(self.changed)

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
        self.list = CellList()
        self.kept: Any = None  # A template that cells can not show
        self.notice = hint(NOT_BLOCKS)
        self.add_button = _add_button()
        super().__init__(*args)
        self.body.addWidget(self.notice)
        self.body.addWidget(self.list, 1)
        self.body.addWidget(
            self.add_button, 0, QtCore.Qt.AlignmentFlag.AlignLeft
        )
        self.body.addStretch()
        self.add_button.clicked.connect(self.add)

    @property
    def cells(self) -> list[MessageCell]:
        return self.list.cells

    def show_template(self, template: Any) -> None:
        self.list.clear()
        fits = fits_cells(template)
        self.kept = None if fits else template
        self.notice.setHidden(fits)
        self.list.setHidden(not fits)
        self.add_button.setHidden(not fits)
        if fits:
            for message in template:
                self._append(message)

    def _append(self, message: dict) -> None:
        cell = MessageCell(message, first=not self.cells)
        cell.changed.connect(self.changed)
        cell.removed.connect(lambda: self.remove(cell))
        self.list.append(cell)

    def add(self) -> None:
        self._append({"role": "user", "content": ""})
        self.changed.emit()

    def remove(self, cell: MessageCell) -> None:
        self.list.drop(cell)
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

    def __init__(
        self, custom: WordParameters | None, prompt_set: PromptSet
    ) -> None:
        super().__init__()
        self.prompt_set = prompt_set
        self.fields: dict[str, QtWidgets.QWidget] = {}
        self.body.addWidget(hint(prompt_set.words_note))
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
        self.show_words(words_from(custom, prompt_set.words))

    def show_words(self, words: Words) -> None:
        for name, field in self.fields.items():
            value = getattr(words, name)
            if isinstance(field, QtWidgets.QLineEdit):
                field.setText(value)
            else:
                field.setPlainText(value)

    def words(self) -> Words:
        return self.prompt_set.words(
            **{
                name: field.text()
                if isinstance(field, QtWidgets.QLineEdit)
                else field.toPlainText()
                for name, field in self.fields.items()
            }
        )

    def parameters(self) -> WordParameters | None:
        """The words that differ from the default ones."""
        words, default = self.words(), self.prompt_set.words()
        changed = {
            name: getattr(words, name)
            for name in self.fields
            if getattr(words, name) != getattr(default, name)
        }
        return WordParameters(**changed) if changed else None

    def problems(self) -> list[str]:
        return check_words(self.words())

    def reset(self) -> None:
        self.show_words(self.prompt_set.words())

    def example_html(self) -> str:
        fmt = self.prompt_set.format(
            self.prompt_set.parameters(words=self.parameters())
        )
        # A choice and a yes-or-no question show every word
        return irc_html(
            [
                message
                for name in ("supertype", "attr_presence")
                for message in example_prompt(name, fmt).prompt_message
            ]
        )


def request_html(request: dict) -> str:
    text = json.dumps(request, indent=2, ensure_ascii=False)
    return f'<pre style="white-space: pre-wrap;">{html.escape(text)}</pre>'


class S1StateTab(Tab):
    """What is sent about the term with every System One request."""

    reset_question = (
        "Replace the request state with the default one? Your text is lost."
    )

    def __init__(self) -> None:
        super().__init__()
        self.body.addWidget(
            hint(
                "Sent with every question. {term} and {term_context} are "
                "filled in; a text with an empty one is left out with its key."
            )
        )

    @abstractmethod
    def show_template(self, template: dict) -> None:
        """Fill the editors in."""

    @abstractmethod
    def template(self) -> Any:
        """What was edited, or ValueError saying why it can not be read."""

    def problems(self) -> list[str]:
        try:
            template = self.template()
        except ValueError as e:
            return [str(e)]
        return check_s1_state(template)

    def reset(self) -> None:
        self.show_template(DEFAULT_S1_STATE)

    def example_html(self) -> str:
        fmt = S1PromptFormat(S1PromptParameters(state=self.template()))
        return request_html(example("supertype", fmt))


class KeyCell(Cell):
    """A key of the state and its text."""

    def __init__(self, key: str, text: str) -> None:
        super().__init__(text)
        self.key = QtWidgets.QLineEdit(key)
        self.key.setPlaceholderText("Key name")
        self.key.textChanged.connect(self.changed)
        self.top.addWidget(self.key, 1)
        self.add_remove_button()


class S1StateBlocksTab(S1StateTab):
    def __init__(self, template: dict) -> None:
        super().__init__()
        self.list = CellList()
        self.kept: dict | None = None  # A state that cells can not show
        self.notice = hint(STATE_NOT_BLOCKS)
        self.add_button = _add_button()
        self.body.addWidget(self.notice)
        self.body.addWidget(self.list, 1)
        self.body.addWidget(
            self.add_button, 0, QtCore.Qt.AlignmentFlag.AlignLeft
        )
        self.body.addStretch()
        self.show_template(template)
        self.add_button.clicked.connect(self.add)

    @property
    def cells(self) -> list[KeyCell]:
        return self.list.cells

    def show_template(self, template: dict) -> None:
        self.list.clear()
        fits = all(isinstance(text, str) for text in template.values())
        self.kept = None if fits else template
        self.notice.setHidden(fits)
        self.list.setHidden(not fits)
        self.add_button.setHidden(not fits)
        if fits:
            for key, text in template.items():
                self._append(key, text)

    def _append(self, key: str, text: str) -> None:
        cell = KeyCell(key, text)
        cell.changed.connect(self.changed)
        cell.removed.connect(lambda: self.remove(cell))
        self.list.append(cell)

    def add(self) -> None:
        self._append("", "")
        self.changed.emit()

    def remove(self, cell: KeyCell) -> None:
        self.list.drop(cell)
        self.changed.emit()

    def template(self) -> Any:
        if self.kept is not None:
            return self.kept
        keys = [cell.key.text() for cell in self.cells]
        if not all(key.strip() for key in keys):
            raise ValueError("Every cell needs a key name.")
        if len(set(keys)) < len(keys):
            raise ValueError("Two cells have the same key name.")
        return {
            key: cell.content.toPlainText()
            for key, cell in zip(keys, self.cells)
        }


class S1StateJsonTab(S1StateTab):
    def __init__(self, template: dict) -> None:
        super().__init__()
        self.editor = _editor()
        self.body.addWidget(self.editor)
        self.show_template(template)
        self.editor.textChanged.connect(self.changed)

    def show_template(self, template: dict) -> None:
        self.editor.setPlainText(
            json.dumps(template, indent=2, ensure_ascii=False)
        )

    def template(self) -> Any:
        try:
            return json.loads(self.editor.toPlainText())
        except ValueError as e:
            raise ValueError(f"Not valid JSON: {e}") from e


class S1Tab(Tab):
    """The texts of one System One question."""

    reset_question = TemplateTab.reset_question

    def __init__(
        self, name: str, fields: dict[str, str], state_tab: S1StateTab
    ) -> None:
        super().__init__()
        self.name = name
        self.state_tab = state_tab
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
        # With the state as it is being edited, if it can be used
        if not self.state_tab.problems():
            custom.state = self.state_tab.template()
        return request_html(example(self.name, S1PromptFormat(custom)))


class FieldCell(Cell):
    """One field of a question; its name is fixed."""

    def __init__(self, name: str, text: str) -> None:
        super().__init__(text)
        label = QtWidgets.QLabel(name)
        label.setStyleSheet("font-weight: bold;")
        label.setToolTip(S1_FIELD_NOTES[name])
        self.top.addWidget(label)
        if name == EG_BACKGROUND:
            self.optional = QtWidgets.QCheckBox("Only if filled")
            self.optional.setChecked(True)
            self.optional.setEnabled(False)
            self.optional.setToolTip(S1_FIELD_NOTES[name])
            self.top.addWidget(self.optional)
        self.top.addStretch()


class S1BlocksTab(S1Tab):
    def __init__(self, *args) -> None:
        self.list = CellList()
        self.editors: dict[str, QtWidgets.QPlainTextEdit] = {}
        super().__init__(*args)
        self.body.addWidget(self.list)

    def show_fields(self, fields: dict[str, str]) -> None:
        for name, text in fields.items():
            if name in self.editors:
                self.editors[name].setPlainText(text)
                continue
            cell = FieldCell(name, text)
            cell.changed.connect(self.changed)
            self.editors[name] = cell.content
            self.list.append(cell)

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
    subject = "Plain text prompts"
    prompt_set = TEXT_PROMPTS
    setting = "prompts"  # Of `PARAMS.llm`

    def pages(self, mode: Mode) -> list[tuple[str, Tab]]:
        custom = getattr(PARAMS.llm, self.setting)
        self.words_tab = WordsTab(custom.words, self.prompt_set)
        tab_type = JsonTab if mode == "json" else BlocksTab
        self.templates: dict[str, TemplateTab] = {}
        for name, default in self.prompt_set.defaults.items():
            template = getattr(custom, name)
            if template is None:
                template = list(default)
            self.templates[name] = tab_type(name, template, self.words_tab)
        return [
            *((LABELS[name], tab) for name, tab in self.templates.items()),
            (WORDS_LABEL, self.words_tab),
        ]

    def parameters(self) -> PromptParameters | StructuredPromptParameters:
        """What was edited, without what is as by default."""
        changed = {
            name: tab.template()
            for name, tab in self.templates.items()
            if tab.template() != list(self.prompt_set.defaults[name])
        }
        return self.prompt_set.parameters(
            **changed, words=self.words_tab.parameters()
        )

    def save(self) -> None:
        setattr(PARAMS.llm, self.setting, self.parameters())


class StructuredPromptDialog(LLMPromptDialog):
    subject = "Structured output prompts"
    prompt_set = STRUCTURED_OUTPUT_PROMPTS
    setting = "structured_prompts"


class CompressionPromptDialog(LLMPromptDialog):
    """One free text prompt, which has no special words."""

    subject = "Guide compression prompt"
    prompt_set = COMPRESSION_PROMPTS
    setting = "compression_prompts"

    def pages(self, mode: Mode) -> list[tuple[str, Tab]]:
        # The tabs ask it for the words, but it is not shown
        self.words_tab = WordsTab(None, self.prompt_set)
        tab_type = JsonTab if mode == "json" else BlocksTab
        name = "note_compression"
        template = PARAMS.llm.compression_prompts.note_compression
        if template is None:
            template = list(self.prompt_set.defaults[name])
        self.templates = {name: tab_type(name, template, self.words_tab)}
        return [(LABELS[name], self.templates[name])]

    def parameters(self) -> CompressionPromptParameters:
        template = self.templates["note_compression"].template()
        if template == list(self.prompt_set.defaults["note_compression"]):
            return CompressionPromptParameters()
        return CompressionPromptParameters(note_compression=template)


class S1PromptDialog(PromptDialog):
    subject = "System One prompts"

    def pages(self, mode: Mode) -> list[tuple[str, Tab]]:
        tab_type = S1JsonTab if mode == "json" else S1BlocksTab
        current = S1PromptFormat(PARAMS.s1.prompts)
        state_type = S1StateJsonTab if mode == "json" else S1StateBlocksTab
        self.state_tab: S1StateTab = state_type(current.state_template)
        self.templates: dict[str, S1Tab] = {
            name: tab_type(name, fields, self.state_tab)
            for name, fields in current.templates.items()
        }
        return [
            *((S1_LABELS[name], tab) for name, tab in self.templates.items()),
            (STATE_LABEL, self.state_tab),
        ]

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
        state = self.state_tab.template()
        # As text, so that a new order of the keys is kept too
        if json.dumps(state) != json.dumps(DEFAULT_S1_STATE):
            changed["state"] = state
        return S1PromptParameters(**changed)

    def save(self) -> None:
        PARAMS.s1.prompts = self.parameters()
