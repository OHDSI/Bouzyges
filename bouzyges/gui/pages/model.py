"""Step: the language model and its credentials."""

import os

from PyQt6 import QtCore, QtGui, QtWidgets

from bouzyges.parameters import PARAMS
from bouzyges.parameters.defaults import (
    DEFAULT_MODEL,
    DEFAULT_REPEAT_PROMPTS,
)
from bouzyges.utils.constants import AVAILABLE_PROMPTERS

from ..connection import LLM_TIMEOUT, ConnectionTest, ping_model
from ..widgets import hint, set_icon
from .base import Problem, StepPage

# The secret each prompter needs
CREDENTIALS = {"openai": "OPENAI_API_KEY", "azure": "AZURE_API_KEY"}
# The setting that holds the endpoint of each, and the variable it defaults to
ENDPOINTS = {
    "openai": ("openai_endpoint", "OPENAI_BASE_URL"),
    "azure": ("azure_endpoint", "AZURE_API_ENDPOINT"),
}
# Also read by the Azure client, if ours is not set
AZURE_FALLBACKS = {
    "AZURE_API_KEY": "AZURE_OPENAI_API_KEY",
    "AZURE_API_ENDPOINT": "AZURE_OPENAI_ENDPOINT",
}


class ModelPage(StepPage):
    title = "Language model"
    intro = "The model that answers the questions, and how to reach it."

    environment_requested = QtCore.pyqtSignal()

    def __init__(self) -> None:
        super().__init__()

        self.prompter_options = QtWidgets.QComboBox()
        self.prompter_options.addItems(AVAILABLE_PROMPTERS.values())
        self.add_field("Prompter", self.prompter_options)

        self.model_input = QtWidgets.QLineEdit()
        self.model_input.setPlaceholderText(DEFAULT_MODEL)
        self.model_box = self.add_field("Model ID", self.model_input)
        self.model_note = hint(
            "The name you gave the deployment in Azure, not the model it runs."
        )
        self.model_box.layout().addWidget(self.model_note)

        # One field for each prompter, all built alike
        self.endpoints: dict[str, QtWidgets.QLineEdit] = {}
        self.endpoint_boxes: dict[str, QtWidgets.QWidget] = {}
        for prompter, (_, variable) in ENDPOINTS.items():
            edit = QtWidgets.QLineEdit()
            edit.setPlaceholderText(f"From {variable}")
            fallback = ", else the OpenAI API" if prompter == "openai" else ""
            self.endpoints[prompter] = edit
            self.endpoint_boxes[prompter] = self.add_field(
                f"{AVAILABLE_PROMPTERS[prompter]} endpoint",
                edit,
                f"Overrides {variable}. Leave empty to read it from the "
                f"environment or a .env file{fallback}.",
            )

        self.environment_button = QtWidgets.QPushButton("Environment variables")
        set_icon(
            self.environment_button, QtGui.QIcon.ThemeIcon.DocumentProperties
        )
        self.environment_button.clicked.connect(self.environment_requested)
        self.credential_status = QtWidgets.QLabel()
        credentials = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(credentials)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.environment_button)
        row.addWidget(self.credential_status, 1)
        self.credential_box = self.add_field(
            "Credentials",
            credentials,
            "Keys come from environment variables or a .env file, never from "
            "the configuration file.",
        )

        self.structured = QtWidgets.QCheckBox("Structured output")
        self.add_field(
            "",
            self.structured,
            "Asks for a JSON reply limited to the offered answers. The server "
            "and the model have to support it. Its prompts are on the "
            "Advanced step.",
        )

        self.connection = ConnectionTest(ping_model, lambda: LLM_TIMEOUT)
        self.body.addWidget(self.connection)
        self.changed.connect(self.connection.reset)

        self.load()
        self.on(
            self.prompter_options.currentIndexChanged, self.prompter_changed
        )
        self.on(self.model_input.textChanged, self.model_id_changed)
        self.on(self.structured.toggled, self.structured_changed)
        for prompter, edit in self.endpoints.items():
            self.on(
                edit.textChanged,
                lambda text, prompter=prompter: self.endpoint_changed(
                    prompter, text
                ),
            )

    def _load(self) -> None:
        self.prompter_options.setCurrentIndex(
            list(AVAILABLE_PROMPTERS).index(PARAMS.llm.prompter)
        )
        self.model_input.setText(PARAMS.llm.model_id)
        self.structured.setChecked(PARAMS.llm.structured_output)
        for prompter, edit in self.endpoints.items():
            setting, _ = ENDPOINTS[prompter]
            edit.setText(getattr(PARAMS.llm, setting) or "")
        self._show_relevant()

    def _show_relevant(self) -> None:
        prompter = PARAMS.llm.prompter
        for name, box in self.endpoint_boxes.items():
            box.setVisible(name == prompter)
        azure = prompter == "azure"
        self.model_box.label.setText("Deployment name" if azure else "Model ID")
        self.model_input.setPlaceholderText(
            "Name of your deployment" if azure else DEFAULT_MODEL
        )
        self.model_note.setVisible(azure)

    def _variable(self, name: str) -> str | None:
        """What the client that is going to need it will find."""
        if name in AZURE_FALLBACKS:
            return getattr(PARAMS.env, name) or os.getenv(AZURE_FALLBACKS[name])
        return os.getenv(name)

    def show_problems(self, problems: list[Problem]) -> None:
        super().show_problems(problems)
        # Whether it is set, never what it is
        if name := CREDENTIALS.get(PARAMS.llm.prompter):
            state = "set" if self._variable(name) else "not set"
            self.credential_status.setText(f"{name}: {state}")

    def prompter_changed(self, index: int) -> None:
        PARAMS.llm.prompter = list(AVAILABLE_PROMPTERS)[index]
        self._show_relevant()
        self.logger.debug(f"Prompter changed to: {PARAMS.llm.prompter}")

    def model_id_changed(self, text: str) -> None:
        PARAMS.llm.model_id = text or DEFAULT_MODEL
        self.logger.debug(f"LLM model_id set to: {PARAMS.llm.model_id}")

    def structured_changed(self, checked: bool) -> None:
        PARAMS.llm.structured_output = checked
        self.logger.debug(f"Structured output changed to: {checked}")

    def endpoint_changed(self, prompter: str, text: str) -> None:
        setting, _ = ENDPOINTS[prompter]
        setattr(PARAMS.llm, setting, text.strip() or None)
        self.logger.debug(f"{setting} set to: {text}")

    def check(self) -> list[Problem]:
        prompter = PARAMS.llm.prompter
        problems: list[Problem] = []
        setting, variable = ENDPOINTS[prompter]
        # The OpenAI API has an address of its own, Azure resources do not
        if (
            prompter == "azure"
            and not getattr(PARAMS.llm, setting)
            and not self._variable(variable)
        ):
            message = f"Set the endpoint here or in {variable}."
            problems.append((self.endpoint_boxes[prompter], message))
        name = CREDENTIALS[prompter]
        if not self._variable(name):
            message = f"{name} is not set."
            if prompter == "openai" and PARAMS.llm.openai_endpoint:
                message += (
                    " It is required with your own endpoint too: enter any "
                    "value if the server does not check it."
                )
            problems.append((self.credential_box, message))
        return problems

    def reset(self) -> None:
        self.connection.reset()

    def summary(self) -> str:
        repeats = PARAMS.llm.repeat_prompts or DEFAULT_REPEAT_PROMPTS
        kind = "deployment" if PARAMS.llm.prompter == "azure" else "model"
        parts = [
            f"{AVAILABLE_PROMPTERS[PARAMS.llm.prompter]}: {kind} "
            f"{PARAMS.llm.model_id}"
        ]
        if PARAMS.llm.prompter in ENDPOINTS:
            setting, variable = ENDPOINTS[PARAMS.llm.prompter]
            if endpoint := getattr(PARAMS.llm, setting):
                parts.append(endpoint)
            elif self._variable(variable):
                parts.append(f"endpoint from {variable}")
            else:
                parts.append("default endpoint")
        parts.append(f"each prompt asked up to {repeats} times")
        if PARAMS.llm.structured_output:
            parts.append("structured output")
        return ", ".join(parts)
