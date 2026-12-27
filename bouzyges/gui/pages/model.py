"""Step: the language model and its credentials."""

import os

from PyQt6 import QtCore, QtWidgets

from bouzyges.parameters import PARAMS
from bouzyges.parameters.defaults import (
    DEFAULT_MODEL,
    DEFAULT_REPEAT_PROMPTS,
)
from bouzyges.utils.constants import AVAILABLE_PROMPTERS

from ..connection import LLM_TIMEOUT, ConnectionTest, ping_model
from .base import Problem, StepPage

# The "human" prompter asks on the command line: headless runs only
GUI_PROMPTERS = {
    key: name for key, name in AVAILABLE_PROMPTERS.items() if key != "human"
}
HUMAN_MESSAGE = (
    'The configuration names the "human" prompter, which asks its questions '
    "on the command line and works only with --headless. Choose another "
    "prompter here, or run this configuration headless."
)
CREDENTIALS = {
    "openai": ("OPENAI_API_KEY",),
    "azure": ("AZURE_API_KEY", "AZURE_API_ENDPOINT"),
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

        self.warning = QtWidgets.QLabel(HUMAN_MESSAGE)
        self.warning.setWordWrap(True)
        self.warning.setStyleSheet("color: #c0392b; font-weight: bold;")
        self.body.addWidget(self.warning)

        self.prompter_options = QtWidgets.QComboBox()
        self.prompter_options.addItems(GUI_PROMPTERS.values())
        self.prompter_options.setPlaceholderText("Choose a prompter")
        self.add_field("Prompter", self.prompter_options)

        self.model_input = QtWidgets.QLineEdit()
        self.model_input.setPlaceholderText(DEFAULT_MODEL)
        self.model_box = self.add_field("Model ID", self.model_input)

        self.endpoint_input = QtWidgets.QLineEdit()
        self.endpoint_input.setPlaceholderText("Default: OpenAI API")
        self.endpoint_box = self.add_field(
            "OpenAI endpoint",
            self.endpoint_input,
            "URL of an OpenAI-compatible server, e.g. a local llama.cpp. "
            "Leave empty for OPENAI_BASE_URL or the OpenAI API.",
        )

        self.environment_button = QtWidgets.QPushButton(
            "Environment variables..."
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
            "Keys and Azure endpoints come from environment variables or a "
            ".env file, never from the configuration file.",
        )

        self.connection = ConnectionTest(ping_model, lambda: LLM_TIMEOUT)
        self.body.addWidget(self.connection)
        self.changed.connect(self.connection.reset)

        self.load()
        self.on(
            self.prompter_options.currentIndexChanged, self.prompter_changed
        )
        self.on(self.model_input.textChanged, self.model_id_changed)
        self.on(self.endpoint_input.textChanged, self.endpoint_changed)

    def _load(self) -> None:
        keys = list(GUI_PROMPTERS)
        prompter = PARAMS.api.prompter
        self.prompter_options.setCurrentIndex(
            keys.index(prompter) if prompter in keys else -1
        )
        self.model_input.setText(PARAMS.api.llm_model_id)
        self.endpoint_input.setText(PARAMS.api.openai_endpoint or "")
        self._show_relevant()

    def _show_relevant(self) -> None:
        prompter = PARAMS.api.prompter
        self.warning.setVisible(prompter == "human")
        self.connection.setVisible(prompter != "human")
        self.endpoint_box.setVisible(prompter == "openai")
        self.credential_box.setVisible(prompter in CREDENTIALS)
        self.model_box.label.setText(
            "Deployment name" if prompter == "azure" else "Model ID"
        )

    def _is_set(self, name: str) -> bool:
        """Is the variable known to the client that is going to need it?"""
        if name not in AZURE_FALLBACKS:
            return bool(os.getenv(name))
        return bool(
            getattr(PARAMS.env, name) or os.getenv(AZURE_FALLBACKS[name])
        )

    def show_problems(self, problems: list[Problem]) -> None:
        super().show_problems(problems)
        # Whether they are set, never what they are
        self.credential_status.setText(
            ", ".join(
                f"{name}: {'set' if self._is_set(name) else 'not set'}"
                for name in CREDENTIALS.get(PARAMS.api.prompter, ())
            )
        )

    def prompter_changed(self, index: int) -> None:
        PARAMS.api.prompter = list(GUI_PROMPTERS)[index]
        self._show_relevant()
        self.logger.debug(f"Prompter changed to: {PARAMS.api.prompter}")

    def model_id_changed(self, text: str) -> None:
        PARAMS.api.llm_model_id = text or DEFAULT_MODEL
        self.logger.debug(f"LLM model_id set to: {PARAMS.api.llm_model_id}")

    def endpoint_changed(self, text: str) -> None:
        PARAMS.api.openai_endpoint = text.strip() or None
        self.logger.debug(f"OpenAI endpoint set to: {text}")

    def check(self) -> list[Problem]:
        prompter = PARAMS.api.prompter
        if prompter == "human":
            # The banner at the top says it
            return [(None, HUMAN_MESSAGE)]
        problems: list[Problem] = []
        for name in CREDENTIALS[prompter]:
            if not self._is_set(name):
                message = f"{name} is not set."
                if prompter == "openai" and PARAMS.api.openai_endpoint:
                    message += (
                        " It is required with your own endpoint too: enter "
                        "any value if the server does not check it."
                    )
                problems.append((self.credential_box, message))
        return problems

    def reset(self) -> None:
        self.connection.reset()

    def summary(self) -> str:
        repeats = PARAMS.api.repeat_prompts or DEFAULT_REPEAT_PROMPTS
        parts = [
            f"{AVAILABLE_PROMPTERS[PARAMS.api.prompter]}: "
            f"{PARAMS.api.llm_model_id}"
        ]
        if PARAMS.api.prompter == "openai":
            parts.append(PARAMS.api.openai_endpoint or "default endpoint")
        parts.append(f"each prompt asked up to {repeats} times")
        return ", ".join(parts)
