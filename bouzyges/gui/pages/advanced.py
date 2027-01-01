"""Step: settings that rarely need changing."""

import json
import logging
import os

import pydantic
from PyQt6 import QtGui, QtWidgets

from bouzyges.parameters import PARAMS, LLMParameters
from bouzyges.parameters.defaults import DEFAULT_REPEAT_PROMPTS
from bouzyges.prompt.validation import prompt_problems, s1_prompt_problems

from ..prompt_editor import (
    LLMPromptDialog,
    Mode,
    PromptDialog,
    S1PromptDialog,
    StructuredPromptDialog,
)
from ..widgets import PathEdit, set_icon
from .base import Problem, StepPage

LOG_LEVELS = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
}
_NO_LIMIT = 2**31 - 1


class AdvancedPage(StepPage):
    title = "Advanced"
    intro = "The defaults suit most runs."

    def __init__(self) -> None:
        super().__init__()

        self.workers = QtWidgets.QSpinBox()
        self.workers.setRange(1, _NO_LIMIT)
        self.add_field(
            "Max concurrent workers",
            self.workers,
            "Terms processed at the same time.",
        )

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
        self.options.setPlaceholderText('{"temperature": 0}')
        self.options.setTabChangesFocus(True)
        self.options.setFixedHeight(100)
        self.options_box = self.add_field(
            "LLM request parameters",
            self.options,
            "A JSON object added to every request, as the server names its "
            "parameters. presence_penalty is -0.25 unless set here; null "
            "leaves it out.",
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

        (
            self.llm_prompts_box,
            self.blocks_button,
            self.json_button,
        ) = self._add_prompts(
            "LLM prompts",
            LLMPromptDialog,
            "What the OpenAI and Azure models are asked, and the words their "
            "answers are recognised by. Kept by File > Save configuration.",
        )
        (
            self.structured_prompts_box,
            self.structured_blocks_button,
            self.structured_json_button,
        ) = self._add_prompts(
            "LLM structured prompts",
            StructuredPromptDialog,
            "What they are asked instead with structured output, which is "
            "chosen on the Language model step. Note compression is under LLM "
            "prompts. Kept by File > Save configuration.",
        )
        (
            self.s1_prompts_box,
            self.s1_blocks_button,
            self.s1_json_button,
        ) = self._add_prompts(
            "System One prompts",
            S1PromptDialog,
            "What System One is asked, if it is used. Kept by File > Save "
            "configuration.",
        )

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

    def _add_prompts(
        self, label: str, dialog: type[PromptDialog], note: str
    ) -> tuple[QtWidgets.QWidget, QtWidgets.QPushButton, ...]:
        """A field with the two buttons that open the editor of prompts."""
        row_widget = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(row_widget)
        row.setContentsMargins(0, 0, 0, 0)
        buttons = []
        for text, mode in (
            ("Edit as blocks", "blocks"),
            ("Edit as JSON", "json"),
        ):
            button = QtWidgets.QPushButton(text)
            set_icon(button, QtGui.QIcon.ThemeIcon.DocumentProperties)
            button.clicked.connect(
                lambda _, mode=mode: self.edit_prompts(dialog, mode)
            )
            row.addWidget(button)
            buttons.append(button)
        row.addStretch()
        return (self.add_field(label, row_widget, note), *buttons)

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
        options = PARAMS.llm.api_options
        self.options.setPlainText(
            json.dumps(options, indent=2) if options else ""
        )
        self.options_error = None
        self.level_options.setCurrentIndex(
            list(LOG_LEVELS.values()).index(PARAMS.log.logging_level)
        )
        self.log_to_file.setChecked(PARAMS.log.log_to_file)
        self.history_rules.setChecked(PARAMS.history.rules)
        self.history_llm.setChecked(PARAMS.history.llm_detail)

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
            checked = LLMParameters(api_options=options or None)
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

    def check(self) -> list[Problem]:
        prompts = (
            [
                (self.llm_prompts_box, p)
                for p in prompt_problems(PARAMS.llm.prompts)
            ]
            + [
                (self.structured_prompts_box, p)
                for p in prompt_problems(PARAMS.llm.structured_prompts)
            ]
            + [
                (self.s1_prompts_box, p)
                for p in s1_prompt_problems(PARAMS.s1.prompts)
            ]
        )
        options = []
        if self.options_error:
            message = f"LLM request parameters: {self.options_error}."
            options = [(self.options_box, message)]
        return self._check_cache() + options + prompts

    def _check_cache(self) -> list[Problem]:
        cache = PARAMS.run.cache_db
        if cache is None:
            return []
        if os.path.isdir(cache):
            message = f"The prompt cache {cache} is a directory."
        elif not os.path.isdir(os.path.dirname(cache) or "."):
            message = (
                f"The directory of the prompt cache {cache} does not exist."
            )
        else:
            return []
        return [(self.cache_box, message)]

    def summary(self) -> str:
        cache = PARAMS.run.cache_db or "no cache"
        log = ", log file" if PARAMS.log.log_to_file else ""
        custom = (
            PARAMS.llm.prompts.model_dump()
            or PARAMS.llm.structured_prompts.model_dump()
            or PARAMS.s1.prompts.model_dump()
        )
        prompts = ", custom prompts" if custom else ""
        workers = PARAMS.run.max_concurrent_workers
        return f"{workers} workers, {cache}{log}{prompts}"
