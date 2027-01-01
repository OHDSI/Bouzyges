"""Step: settings that rarely need changing."""

import json
import logging
import os

import pydantic
from PyQt6 import QtCore, QtGui, QtWidgets

from bouzyges.parameters import (
    PARAMS,
    LLMParameters,
    SystemOneParameters,
)
from bouzyges.parameters.defaults import DEFAULT_REPEAT_PROMPTS
from bouzyges.prompt.validation import (
    compression_prompt_problems,
    prompt_problems,
    s1_prompt_problems,
)

from ..prompt_editor import (
    CompressionPromptDialog,
    LLMPromptDialog,
    Mode,
    PromptDialog,
    S1PromptDialog,
    StructuredPromptDialog,
)
from ..widgets import PathEdit, hint, set_icon
from .base import Problem, StepPage

LOG_LEVELS = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
}
_NO_LIMIT = 2**31 - 1


# Setting and label of the thresholds of each kind of question
NOUL_THRESHOLDS = (
    ("noul_reject", 'Treat as "No" at or below'),
    ("noul_accept", 'Treat as "Yes" at or above'),
)
CHOICE_THRESHOLDS = (
    ("choice_band", "Minimum runner-up clearance"),
    ("choice_min_probability", "Minimum confidence of leader"),
)


class NoulScale(QtWidgets.QWidget):
    """\
Who settles a yes-or-no question, by the probability of "yes" that System One
gives: it does at both ends, and the language model in between.
"""

    def __init__(self) -> None:
        super().__init__()
        self.setFixedHeight(28)

    def paintEvent(self, event: QtGui.QPaintEvent | None) -> None:
        reject, accept = PARAMS.s1.noul_reject, PARAMS.s1.noul_accept
        painter = QtGui.QPainter(self)
        if not self.isEnabled():
            painter.setOpacity(0.4)
        for start, end, color, text in (
            (0.0, reject, "#a04444", "no"),
            (reject, accept, "#c08a2e", "defer to language model"),
            (accept, 1.0, "#3f7f4f", "yes"),
        ):
            left = round(start * self.width())
            part = QtCore.QRect(
                left, 0, round(end * self.width()) - left, self.height()
            )
            # Thresholds out of order leave nothing in between
            if part.width() <= 0:
                continue
            painter.fillRect(part, QtGui.QColor(color))
            painter.setPen(QtGui.QColor("white"))
            if painter.fontMetrics().horizontalAdvance(text) < part.width():
                painter.drawText(
                    part, QtCore.Qt.AlignmentFlag.AlignCenter, text
                )


class AdvancedPage(StepPage):
    resets = (
        "run",
        "llm.repeat_prompts",
        "llm.request_timeout",
        "llm.api_options",
        "llm.prompts",
        "llm.structured_prompts",
        "llm.compression_prompts",
        "s1.prompts",
        "s1.noul_reject",
        "s1.noul_accept",
        "s1.choice_band",
        "s1.choice_min_probability",
        "log",
        "history",
    )
    title = "Advanced"
    intro = "The defaults suit most runs."

    def __init__(self) -> None:
        super().__init__()
        self.tabs = QtWidgets.QTabWidget()
        self.body.addWidget(self.tabs)
        outer = self.body

        self._add_tab("Run")
        self.workers = QtWidgets.QSpinBox()
        self.workers.setRange(1, _NO_LIMIT)
        self.add_field(
            "Max concurrent workers",
            self.workers,
            "Terms processed at the same time.",
        )

        self.cache_row = PathEdit(self._choose_cache, "No cache")
        self.cache_input = self.cache_row.edit
        self.cache_box = self.add_field(
            "Prompt cache",
            self.cache_row,
            "SQLite file that keeps LLM answers. Empty disables the cache.",
        )

        self.level_options = QtWidgets.QComboBox()
        self.level_options.addItems(LOG_LEVELS)
        self.add_field("Logging level", self.level_options)
        self.log_to_file = QtWidgets.QCheckBox("Log to file")
        self.add_field(
            "",
            self.log_to_file,
            "Writes a bouzyges-<time>.log to the directory of each run.",
        )
        self.history_rules = QtWidgets.QCheckBox("Include rule decisions")
        self.add_field(
            "",
            self.history_rules,
            "Also records what is decided without asking the model.",
        )
        self.history_llm = QtWidgets.QCheckBox("Include LLM detail")
        self.add_field(
            "",
            self.history_llm,
            "Also records the messages and raw answers. Takes much more space.",
        )

        self._add_tab("Language model")
        # 0 stands for "not set"
        self.repeats = QtWidgets.QSpinBox()
        self.repeats.setRange(0, _NO_LIMIT)
        self.repeats.setSpecialValueText(f"Default ({DEFAULT_REPEAT_PROMPTS})")
        self.add_field(
            "Repeat each prompt",
            self.repeats,
            "Number of times to ask each question; the most frequent answer "
            "wins. With 5, asking stops after 3 equal answers.",
        )

        self.timeout = QtWidgets.QDoubleSpinBox()
        self.timeout.setRange(0, _NO_LIMIT)
        self.timeout.setSpecialValueText("No limit")
        self.timeout.setSuffix(" s")
        self.add_field(
            "LLM request timeout", self.timeout, "0 waits indefinitely."
        )

        self.options_error: str | None = None
        self.options = QtWidgets.QPlainTextEdit()
        self.options.setTabChangesFocus(True)
        self.options.setFixedHeight(100)
        self.options_box = self.add_field(
            "Additional LLM request parameters", self.options
        )

        self._add_tab("System One")
        self.s1_off = hint("System One is off: these have no effect.")
        self.body.addWidget(self.s1_off)
        self.thresholds: dict[str, QtWidgets.QDoubleSpinBox] = {}
        self.threshold_boxes: dict[str, QtWidgets.QWidget] = {}
        self.noul_scale = NoulScale()
        self._add_thresholds(
            "Noul to boolean threshold",
            NOUL_THRESHOLDS,
            picture=self.noul_scale,
        )
        self._add_thresholds(
            "Multiple-choice threshold",
            CHOICE_THRESHOLDS,
            explanation="Choices with weak leader or close runner-ups will "
            "be deferred to the language model.",
        )

        self._add_tab("Prompts")
        rows = QtWidgets.QWidget()
        self.prompt_sections = QtWidgets.QVBoxLayout(rows)
        self.prompt_sections.setContentsMargins(0, 0, 0, 0)
        self.prompt_sections.setSpacing(4)
        self.structured_blocks_button, self.structured_json_button = (
            self._add_prompts(
                "Structured output",
                StructuredPromptDialog,
                "Ask LLM to answer with JSON output format",
            )
        )
        self.blocks_button, self.json_button = self._add_prompts(
            "Plain text",
            LLMPromptDialog,
            "Ask LLM to answer with keywords",
        )
        self.compression_blocks_button, self.compression_json_button = (
            self._add_prompts(
                "Guide compression",
                CompressionPromptDialog,
                "Ask LLM to compress excerpts from the Editorial Guide",
            )
        )
        self.s1_blocks_button, self.s1_json_button = self._add_prompts(
            "System One", S1PromptDialog, "Ask System One model"
        )
        self.prompts_box = self.add_field(
            "", rows, "Kept by File > Save configuration."
        )
        for index in range(self.tabs.count()):
            self.tabs.widget(index).layout().addStretch()
        self.body = outer

        self.load()
        self.on(self.workers.valueChanged, self.workers_changed)
        self.on(self.repeats.valueChanged, self.repeats_changed)
        self.on(self.timeout.valueChanged, self.timeout_changed)
        self.on(self.options.textChanged, self.options_changed)
        self.on(self.cache_input.textChanged, self.cache_changed)
        self.on(self.level_options.currentIndexChanged, self.level_changed)
        self.on(self.log_to_file.toggled, self.log_to_file_changed)
        self.on(self.history_rules.toggled, self.history_rules_changed)
        self.on(self.history_llm.toggled, self.history_llm_changed)
        for setting, spin in self.thresholds.items():
            self.on(
                spin.valueChanged,
                lambda value, setting=setting: self.threshold_changed(
                    setting, value
                ),
            )

    def _add_tab(self, title: str) -> None:
        """Start a tab: what is added next goes on it."""
        tab = QtWidgets.QWidget()
        self.body = QtWidgets.QVBoxLayout(tab)
        self.body.setSpacing(14)
        self.tabs.addTab(tab, title)
        tab.setProperty("title", title)

    def _add_thresholds(
        self,
        title: str,
        thresholds: tuple[tuple[str, str], ...],
        explanation: str = "",
        picture: QtWidgets.QWidget | None = None,
    ) -> None:
        """Thresholds of one kind of question, one to a row."""
        fields = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(fields)
        column.setContentsMargins(0, 0, 0, 0)
        rows = QtWidgets.QGridLayout()
        rows.setColumnStretch(2, 1)
        if explanation:
            column.addWidget(hint(explanation))
        if picture is not None:
            column.addWidget(picture)
        column.addLayout(rows)
        for row, (setting, label) in enumerate(thresholds):
            spin = QtWidgets.QDoubleSpinBox()
            spin.setRange(0, 1)
            spin.setSingleStep(0.05)
            spin.setDecimals(2)
            name = QtWidgets.QLabel(label)
            name.setBuddy(spin)
            rows.addWidget(name, row, 0)
            rows.addWidget(spin, row, 1)
            self.thresholds[setting] = spin
        box = self.add_field(title, fields)
        for setting, _ in thresholds:
            self.threshold_boxes[setting] = box

    def restore_defaults(self) -> None:
        # Custom prompts are the one thing here that takes work to type again
        buttons = QtWidgets.QMessageBox.StandardButton
        if self._custom_prompts() and buttons.Yes != (
            QtWidgets.QMessageBox.question(
                self,
                "Reset to defaults",
                "This also discards your custom prompts. Continue?",
                buttons.Yes | buttons.No,
                buttons.No,
            )
        ):
            return
        super().restore_defaults()
        PARAMS.log.update(PARAMS.log.logging_level)

    def _custom_prompts(self) -> bool:
        return any(
            prompts.model_dump()
            for prompts in (
                PARAMS.llm.prompts,
                PARAMS.llm.structured_prompts,
                PARAMS.llm.compression_prompts,
                PARAMS.s1.prompts,
            )
        )

    def _add_prompts(
        self, label: str, dialog: type[PromptDialog], note: str
    ) -> list[QtWidgets.QPushButton]:
        """\
A section: what the prompts are, then the buttons that open their editor.
"""
        title = QtWidgets.QLabel(label)
        title.setStyleSheet("font-weight: bold;")
        row = QtWidgets.QHBoxLayout()
        buttons = []
        for text, mode in (
            ("Edit as blocks", "blocks"),
            ("Edit as JSON", "json"),
        ):
            button = QtWidgets.QPushButton(text)
            set_icon(button, QtGui.QIcon.ThemeIcon.DocumentProperties)
            button.setAccessibleName(f"{label}: {text}")
            button.clicked.connect(
                lambda _, mode=mode: self.edit_prompts(dialog, mode)
            )
            row.addWidget(button)
            buttons.append(button)
        row.addStretch()
        if self.prompt_sections.count():
            self.prompt_sections.addSpacing(10)
        self.prompt_sections.addWidget(title)
        self.prompt_sections.addWidget(hint(note))
        self.prompt_sections.addLayout(row)
        return buttons

    def edit_prompts(self, dialog: type[PromptDialog], mode: Mode) -> None:
        if dialog(self, mode).exec():
            self.logger.info("Prompts changed")
            self.changed.emit()

    def _choose_cache(self) -> str:
        return QtWidgets.QFileDialog.getOpenFileName(
            self, "Select cache database file"
        )[0]

    def _load(self) -> None:
        self.workers.setValue(PARAMS.run.max_concurrent_workers)
        self.repeats.setValue(PARAMS.llm.repeat_prompts or 0)
        self.timeout.setValue(PARAMS.llm.request_timeout)
        self.cache_input.setText(PARAMS.run.cache_db or "")
        self.options.setPlainText(json.dumps(PARAMS.llm.api_options, indent=2))
        self.options_error = None
        self.level_options.setCurrentIndex(
            list(LOG_LEVELS.values()).index(PARAMS.log.logging_level)
        )
        self.log_to_file.setChecked(PARAMS.log.log_to_file)
        self.history_rules.setChecked(PARAMS.history.rules)
        self.history_llm.setChecked(PARAMS.history.llm_detail)
        for setting, spin in self.thresholds.items():
            spin.setValue(getattr(PARAMS.s1, setting))
        self.noul_scale.update()

    def workers_changed(self, value: int) -> None:
        PARAMS.run.max_concurrent_workers = value
        self.logger.debug(f"Max concurrent workers set to: {value}")

    def repeats_changed(self, value: int) -> None:
        PARAMS.llm.repeat_prompts = value or None
        self.logger.debug(f"Prompt repetition set to: {value or 'default'}")

    def timeout_changed(self, value: float) -> None:
        PARAMS.llm.request_timeout = value
        self.logger.debug(f"LLM request timeout set to: {value}")

    def options_changed(self) -> None:
        text = self.options.toPlainText().strip()
        try:
            # Assignment is not validated: check as a config file would be
            options = pydantic.TypeAdapter(dict).validate_json(text or "{}")
            checked = LLMParameters(api_options=options)
            PARAMS.llm.api_options = checked.api_options
            self.options_error = None
        except pydantic.ValidationError as e:
            message = e.errors()[0]["msg"]
            self.options_error = message.removeprefix("Value error, ")

    def cache_changed(self, text: str) -> None:
        PARAMS.run.cache_db = text or None
        self.logger.debug(f"Cache database path changed to: {text or None}")

    def level_changed(self, index: int) -> None:
        level = list(LOG_LEVELS.values())[index]
        self.logger.debug(f"Logging level changed to: {level}")
        PARAMS.log.update(level)

    def log_to_file_changed(self, checked: bool) -> None:
        PARAMS.log.log_to_file = checked
        self.logger.debug(f"Logging to file changed to: {checked}")

    def history_rules_changed(self, checked: bool) -> None:
        PARAMS.history.rules = checked

    def history_llm_changed(self, checked: bool) -> None:
        PARAMS.history.llm_detail = checked

    def threshold_changed(self, setting: str, value: float) -> None:
        setattr(PARAMS.s1, setting, round(value, 2))
        self.noul_scale.update()
        self.logger.debug(f"{setting} set to: {value:.2f}")

    def show_problems(self, problems: list[Problem]) -> None:
        super().show_problems(problems)
        self.s1_off.setVisible(not PARAMS.s1.enabled)
        # A problem on a tab that is not open must still be found
        wrong = [box for box, _ in problems if box is not None]
        for index in range(self.tabs.count()):
            tab = self.tabs.widget(index)
            mark = " (!)" if any(map(tab.isAncestorOf, wrong)) else ""
            self.tabs.setTabText(index, tab.property("title") + mark)

    def check(self) -> list[Problem]:
        prompts = [
            (self.prompts_box, p)
            for p in (
                prompt_problems(PARAMS.llm.structured_prompts)
                + prompt_problems(PARAMS.llm.prompts)
                + compression_prompt_problems(PARAMS.llm.compression_prompts)
                + s1_prompt_problems(PARAMS.s1.prompts)
            )
        ]
        options = []
        if self.options_error:
            message = (
                f"Additional LLM request parameters: {self.options_error}."
            )
            options = [(self.options_box, message)]
        thresholds = []
        if PARAMS.s1.enabled and PARAMS.s1.noul_reject > PARAMS.s1.noul_accept:
            box = self.threshold_boxes["noul_accept"]
            message = 'The "yes" threshold is below the "no" threshold.'
            thresholds = [(box, message)]
        return self._check_cache() + options + thresholds + prompts

    def _check_cache(self) -> list[Problem]:
        cache = PARAMS.run.cache_db
        if cache is None or not os.path.isdir(os.path.expanduser(cache)):
            return []
        message = f"The prompt cache {cache} is a directory."
        return [(self.cache_box, message)]

    def summary(self) -> str:
        cache = PARAMS.run.cache_db or "no cache"
        log = ", log file" if PARAMS.log.log_to_file else ""
        prompts = ", custom prompts" if self._custom_prompts() else ""
        workers = PARAMS.run.max_concurrent_workers
        defaults = SystemOneParameters()
        tuned = any(
            getattr(PARAMS.s1, name) != getattr(defaults, name)
            for name in self.thresholds
        )
        thresholds = ", custom System One thresholds" if tuned else ""
        return f"{workers} workers, {cache}{log}{prompts}{thresholds}"
