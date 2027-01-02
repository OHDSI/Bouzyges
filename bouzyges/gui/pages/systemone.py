"""Step: the System One model that may answer before the language model."""

import os

from PyQt6 import QtCore, QtWidgets

from bouzyges.parameters import PARAMS
from bouzyges.parameters.defaults import (
    DEFAULT_S1_MODEL,
)
from bouzyges.parameters.endpoints import ENDPOINTS

from ..connection import LLM_TIMEOUT, ConnectionTest, ping_systemone
from .base import Problem, StepPage
from ..widgets import CredentialsField, EndpointField, hint, url_problem

# Few have heard of such models: their maker's introduction to them
ABOUT_URL = "https://typesafe.ai/blog/introducing-system-one-models-and-jev"


class SystemOnePage(StepPage):
    resets = (
        "s1.enabled",
        "s1.endpoint",
        "s1.model",
    )
    title = "System One"
    intro = """\
A System One model is a decision model: instead of writing text, it answers a \
closed question, such as yes or no or a choice from a list, with a probability \
for each answer. It costs much less than a large language model.<br><br>\
This is how Bouzyges is meant to run: System One answers the questions, and \
the language model takes only those it is not sure about. The term, its context and the Editorial Guide definitions \
are sent to the endpoint below, by default that of TypeSafe.
"""
    environment_requested = QtCore.pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.intro_label.setText(
            f'{self.intro}<br><a href="{ABOUT_URL}">What is System One?</a>'
        )
        # Qt guesses by the first line only, which has no tags
        self.intro_label.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.intro_label.setOpenExternalLinks(True)

        self.enabled = QtWidgets.QCheckBox(
            "Ask a System One model first (recommended)"
        )
        self.add_field("", self.enabled)

        # Everything below, greyed out unless it is used
        self.settings = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(self.settings)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(14)
        self.body.addWidget(self.settings)
        outer, self.body = self.body, column

        self.endpoint_field = EndpointField(ENDPOINTS["systemone"])
        self.endpoint = self.endpoint_field.edit
        self.endpoint_box = self.add_field("Endpoint", self.endpoint_field)
        self.model_input = QtWidgets.QLineEdit()
        self.model_input.setPlaceholderText(DEFAULT_S1_MODEL)
        self.add_field("Model ID", self.model_input)

        credentials = CredentialsField()
        self.environment_button = credentials.button
        self.environment_button.clicked.connect(self.environment_requested)
        self.credentials = credentials
        self.credential_status = credentials.status
        self.credential_box = self.add_field(
            "Credentials", credentials, CredentialsField.NOTE
        )

        self.body.addWidget(hint("The thresholds are on the Advanced step."))

        self.connection = ConnectionTest(ping_systemone, lambda: LLM_TIMEOUT)
        self.body.addWidget(self.connection)
        self.changed.connect(self.connection.reset)
        self.body = outer

        self.load()
        self.on(self.enabled.toggled, self.enabled_changed)
        self.on(self.endpoint.textChanged, self.endpoint_changed)
        self.on(self.model_input.textChanged, self.model_changed)

    def variables(self) -> tuple[str, ...]:
        """The environment variables of System One."""
        return ("S1_API_KEY", *ENDPOINTS["systemone"].variables)

    def _load(self) -> None:
        self.enabled.setChecked(PARAMS.s1.enabled)
        self.endpoint.setText(PARAMS.s1.endpoint or "")
        self.model_input.setText(PARAMS.s1.model)
        self.settings.setEnabled(PARAMS.s1.enabled)

    def enabled_changed(self, checked: bool) -> None:
        PARAMS.s1.enabled = checked
        self.settings.setEnabled(checked)
        self.logger.debug(f"System One enabled: {checked}")

    def endpoint_changed(self, text: str) -> None:
        PARAMS.s1.endpoint = text.strip() or None
        self.logger.debug(f"System One endpoint set to: {text}")

    def model_changed(self, text: str) -> None:
        PARAMS.s1.model = text.strip() or DEFAULT_S1_MODEL
        self.logger.debug(f"System One model set to: {PARAMS.s1.model}")

    def show_problems(self, problems: list[Problem]) -> None:
        super().show_problems(problems)
        self.endpoint_field.refresh()
        keys = {"S1_API_KEY": bool(os.getenv("S1_API_KEY"))}
        self.credentials.show_status(keys, ENDPOINTS["systemone"])

    def check(self) -> list[Problem]:
        if not PARAMS.s1.enabled:
            return []
        problems: list[Problem] = []
        if not os.getenv("S1_API_KEY"):
            problems.append((self.credential_box, "S1_API_KEY is not set."))
        url = PARAMS.s1.endpoint
        if url and (message := url_problem(url)):
            problems.append((self.endpoint_box, message))
        return problems

    def reset(self) -> None:
        self.connection.reset()

    def summary(self) -> str:
        if not PARAMS.s1.enabled:
            return "Not used: the language model answers all questions"
        endpoint = ENDPOINTS["systemone"].describe(PARAMS.s1.endpoint)
        return f"Model {PARAMS.s1.model}, {endpoint}"
