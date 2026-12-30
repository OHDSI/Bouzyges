"""Step: the System One model that may answer before the language model."""

import os

from PyQt6 import QtCore, QtGui, QtWidgets

from bouzyges.parameters import PARAMS
from bouzyges.parameters.defaults import (
    DEFAULT_S1_ENDPOINT,
    DEFAULT_S1_MODEL,
)

from ..connection import LLM_TIMEOUT, ConnectionTest, ping_systemone
from ..widgets import set_icon
from .base import Problem, StepPage

# Setting, label and explanation of every threshold
THRESHOLDS = (
    (
        "noul_reject",
        'Answer "no" at or below',
        'Probability of "yes" at which a yes-or-no question is settled.',
    ),
    (
        "noul_accept",
        'Answer "yes" at or above',
        "Questions between the two go to the language model.",
    ),
    (
        "choice_band",
        "Choice: band below the leading option",
        "With another option within it, the choice goes to the language model.",
    ),
    (
        "choice_min_probability",
        "Choice: least probability of the leading option",
        "A less probable leader goes to the language model too.",
    ),
)


class SystemOnePage(StepPage):
    title = "System One"
    intro = (
        "Optional: a decision model that answers the questions first, so that "
        "the language model is only asked what it is not sure about."
    )

    environment_requested = QtCore.pyqtSignal()

    def __init__(self) -> None:
        super().__init__()

        self.enabled = QtWidgets.QCheckBox("Ask a System One model first")
        self.add_field(
            "",
            self.enabled,
            "The run stops if it can not be reached.",
        )

        # Everything below, shown only when it is used
        self.settings = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(self.settings)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(14)
        self.body.addWidget(self.settings)
        outer, self.body = self.body, column

        self.endpoint = QtWidgets.QLineEdit()
        self.endpoint.setPlaceholderText("From S1_ENDPOINT, else the default")
        self.endpoint_box = self.add_field(
            "System One endpoint",
            self.endpoint,
            "The URL that questions are posted to. The default is "
            f"{DEFAULT_S1_ENDPOINT}.",
        )
        self.model_input = QtWidgets.QLineEdit()
        self.model_input.setPlaceholderText(DEFAULT_S1_MODEL)
        self.add_field("Model ID", self.model_input)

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
            "S1_API_KEY comes from the environment or a .env file, never from "
            "the configuration file.",
        )

        self.thresholds: dict[str, QtWidgets.QDoubleSpinBox] = {}
        self.threshold_boxes: dict[str, QtWidgets.QWidget] = {}
        for setting, label, explanation in THRESHOLDS:
            spin = QtWidgets.QDoubleSpinBox()
            spin.setRange(0, 1)
            spin.setSingleStep(0.05)
            spin.setDecimals(2)
            self.thresholds[setting] = spin
            self.threshold_boxes[setting] = self.add_field(
                label, spin, explanation
            )

        self.connection = ConnectionTest(ping_systemone, lambda: LLM_TIMEOUT)
        self.body.addWidget(self.connection)
        self.changed.connect(self.connection.reset)
        self.body = outer

        self.load()
        self.on(self.enabled.toggled, self.enabled_changed)
        self.on(self.endpoint.textChanged, self.endpoint_changed)
        self.on(self.model_input.textChanged, self.model_changed)
        for setting, spin in self.thresholds.items():
            self.on(
                spin.valueChanged,
                lambda value, setting=setting: self.threshold_changed(
                    setting, value
                ),
            )

    def _load(self) -> None:
        self.enabled.setChecked(PARAMS.s1.enabled)
        self.endpoint.setText(PARAMS.s1.endpoint or "")
        self.model_input.setText(PARAMS.s1.model)
        for setting, spin in self.thresholds.items():
            spin.setValue(getattr(PARAMS.s1, setting))
        self.settings.setVisible(PARAMS.s1.enabled)

    def enabled_changed(self, checked: bool) -> None:
        PARAMS.s1.enabled = checked
        self.settings.setVisible(checked)
        self.logger.debug(f"System One enabled: {checked}")

    def endpoint_changed(self, text: str) -> None:
        PARAMS.s1.endpoint = text.strip() or None
        self.logger.debug(f"System One endpoint set to: {text}")

    def model_changed(self, text: str) -> None:
        PARAMS.s1.model = text.strip() or DEFAULT_S1_MODEL
        self.logger.debug(f"System One model set to: {PARAMS.s1.model}")

    def threshold_changed(self, setting: str, value: float) -> None:
        setattr(PARAMS.s1, setting, round(value, 2))
        self.logger.debug(f"{setting} set to: {value:.2f}")

    def show_problems(self, problems: list[Problem]) -> None:
        super().show_problems(problems)
        # Whether it is set, never what it is
        state = "set" if os.getenv("S1_API_KEY") else "not set"
        self.credential_status.setText(f"S1_API_KEY: {state}")

    def check(self) -> list[Problem]:
        if not PARAMS.s1.enabled:
            return []
        problems: list[Problem] = []
        if not os.getenv("S1_API_KEY"):
            problems.append((self.credential_box, "S1_API_KEY is not set."))
        if PARAMS.s1.noul_reject > PARAMS.s1.noul_accept:
            box = self.threshold_boxes["noul_accept"]
            message = 'The "yes" threshold is below the "no" threshold.'
            problems.append((box, message))
        return problems

    def reset(self) -> None:
        self.connection.reset()

    def summary(self) -> str:
        if not PARAMS.s1.enabled:
            return "Not used: the language model answers all questions"
        endpoint = (
            PARAMS.s1.endpoint or os.getenv("S1_ENDPOINT") or "default endpoint"
        )
        return (
            f"Model {PARAMS.s1.model}, {endpoint}, yes-or-no band "
            f"{PARAMS.s1.noul_reject:g}-{PARAMS.s1.noul_accept:g}, choice "
            f"band {PARAMS.s1.choice_band:g}, least probability "
            f"{PARAMS.s1.choice_min_probability:g}"
        )
