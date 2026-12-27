"""Step: the language model and its credentials."""

import os

from PyQt6 import QtWidgets

from bouzyges.parameters import PARAMS
from bouzyges.parameters.defaults import (
    DEFAULT_MODEL,
    DEFAULT_REPEAT_PROMPTS,
)
from bouzyges.utils.constants import AVAILABLE_PROMPTERS

from ..connection import LLM_TIMEOUT, ConnectionTest, ping_model
from ..widgets import hint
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

        self.credentials: dict[str, QtWidgets.QLineEdit] = {}
        self.credential_boxes: dict[str, QtWidgets.QWidget] = {}
        for name in (n for names in CREDENTIALS.values() for n in names):
            edit = QtWidgets.QLineEdit()
            edit.setPlaceholderText("Unset")
            edit.setEchoMode(QtWidgets.QLineEdit.EchoMode.PasswordEchoOnEdit)
            self.credentials[name] = edit
            self.credential_boxes[name] = self.add_field(name, edit)
        self.credential_note = hint()
        self.body.addWidget(self.credential_note)

        self.connection = ConnectionTest(ping_model, lambda: LLM_TIMEOUT)
        self.body.addWidget(self.connection)
        self.changed.connect(self.connection.reset)

        self.load()
        self.on(
            self.prompter_options.currentIndexChanged, self.prompter_changed
        )
        self.on(self.model_input.textChanged, self.model_id_changed)
        self.on(self.endpoint_input.textChanged, self.endpoint_changed)
        for name, edit in self.credentials.items():
            self.on(
                edit.textChanged,
                lambda text, name=name: self.credential_changed(name, text),
            )

    def _load(self) -> None:
        keys = list(GUI_PROMPTERS)
        prompter = PARAMS.api.prompter
        self.prompter_options.setCurrentIndex(
            keys.index(prompter) if prompter in keys else -1
        )
        self.model_input.setText(PARAMS.api.llm_model_id)
        self.endpoint_input.setText(PARAMS.api.openai_endpoint or "")
        for name, edit in self.credentials.items():
            edit.setText(getattr(PARAMS.env, name) or "")
        self._show_relevant()

    def _show_relevant(self) -> None:
        prompter = PARAMS.api.prompter
        self.warning.setVisible(prompter == "human")
        self.connection.setVisible(prompter != "human")
        self.endpoint_box.setVisible(prompter == "openai")
        for name, box in self.credential_boxes.items():
            box.setVisible(name in CREDENTIALS.get(prompter, ()))
        self.credential_note.setVisible(prompter in CREDENTIALS)
        azure = prompter == "azure"
        self.model_box.label.setText("Deployment name" if azure else "Model ID")
        what = "Key and endpoint are" if azure else "The key is"
        self.credential_note.setText(
            f"{what} not saved or logged, and forgotten when Bouzyges closes. "
            "A .env file keeps environment variables."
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

    def credential_changed(self, name: str, value: str) -> None:
        # The value is a secret: never log it
        setattr(PARAMS.env, name, value or None)
        # The client libraries read the environment
        if value:
            os.environ[name] = value
        else:
            os.environ.pop(name, None)

    def check(self) -> list[Problem]:
        boxes = self.credential_boxes
        match PARAMS.api.prompter:
            case "human":
                # The banner at the top says it
                return [(None, HUMAN_MESSAGE)]
            case "openai":
                if not os.getenv("OPENAI_API_KEY"):
                    message = "OPENAI_API_KEY is not set."
                    if PARAMS.api.openai_endpoint:
                        message += (
                            " It is required with your own endpoint too: enter "
                            "any value if the server does not check it."
                        )
                    return [(boxes["OPENAI_API_KEY"], message)]
            case "azure":
                return [
                    (boxes[name], f"{name} is not set.")
                    for name, fallback in AZURE_FALLBACKS.items()
                    if not (getattr(PARAMS.env, name) or os.getenv(fallback))
                ]
        return []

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
