"""Step: the System One model that may answer before the language model."""

import os

from PyQt6 import QtCore, QtGui, QtWidgets

from bouzyges.parameters import PARAMS
from bouzyges.parameters.defaults import (
    DEFAULT_S1_ENDPOINT,
    DEFAULT_S1_MODEL,
)

from ..connection import LLM_TIMEOUT, ConnectionTest, ping_systemone
from .base import Problem, StepPage
from ..widgets import hint, set_icon

# Setting and label of the thresholds of each kind of question
NOUL_THRESHOLDS = (
    ("noul_reject", '"No" at or below'),
    ("noul_accept", '"Yes" at or above'),
)
CHOICE_THRESHOLDS = (
    ("choice_band", "Band below the leader"),
    ("choice_min_probability", "Least for the leader"),
)


# Few have heard of such models: their maker's introduction to them
ABOUT_URL = "https://typesafe.ai/blog/introducing-system-one-models-and-jev"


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
            (0.0, reject, "#a04444", '"no"'),
            (reject, accept, "#c08a2e", "language model"),
            (accept, 1.0, "#3f7f4f", '"yes"'),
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


class SystemOnePage(StepPage):
    title = "System One"
    intro = """\
Modifies the traversal loop to prompt System One class model instead of an \
LLM. When low confidence is reported by former, question will be retried with \
the latter.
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

        self.enabled = QtWidgets.QCheckBox("Ask a System One model first")
        self.add_field("", self.enabled)

        # Everything below, greyed out unless it is used
        self.settings = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(self.settings)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(14)
        self.body.addWidget(self.settings)
        outer, self.body = self.body, column

        self.endpoint = QtWidgets.QLineEdit()
        self.endpoint.setPlaceholderText(
            f"S1_ENDPOINT, else {DEFAULT_S1_ENDPOINT}"
        )
        self.endpoint_box = self.add_field("Endpoint", self.endpoint)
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
        self.credential_box = self.add_field("Credentials", credentials)

        self.thresholds: dict[str, QtWidgets.QDoubleSpinBox] = {}
        self.threshold_boxes: dict[str, QtWidgets.QWidget] = {}
        self.noul_scale = NoulScale()
        self._add_thresholds(
            "Yes-or-no questions",
            NOUL_THRESHOLDS,
            picture=self.noul_scale,
        )
        self._add_thresholds(
            "Choices",
            CHOICE_THRESHOLDS,
            explanation="Close or weak choices go to the language model.",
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

    def _add_thresholds(
        self,
        title: str,
        thresholds: tuple[tuple[str, str], ...],
        explanation: str = "",
        picture: QtWidgets.QWidget | None = None,
    ) -> None:
        """Thresholds of one kind of question, side by side."""
        fields = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(fields)
        column.setContentsMargins(0, 0, 0, 0)
        row = QtWidgets.QHBoxLayout()
        if explanation:
            column.addWidget(hint(explanation))
        if picture is not None:
            column.addWidget(picture)
        column.addLayout(row)
        for setting, label in thresholds:
            spin = QtWidgets.QDoubleSpinBox()
            spin.setRange(0, 1)
            spin.setSingleStep(0.05)
            spin.setDecimals(2)
            row.addWidget(QtWidgets.QLabel(label))
            row.addWidget(spin)
            row.addSpacing(24)
            self.thresholds[setting] = spin
        row.addStretch()
        box = self.add_field(title, fields)
        for setting, _ in thresholds:
            self.threshold_boxes[setting] = box

    def _load(self) -> None:
        self.enabled.setChecked(PARAMS.s1.enabled)
        self.endpoint.setText(PARAMS.s1.endpoint or "")
        self.model_input.setText(PARAMS.s1.model)
        for setting, spin in self.thresholds.items():
            spin.setValue(getattr(PARAMS.s1, setting))
        self.settings.setEnabled(PARAMS.s1.enabled)
        self.noul_scale.update()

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

    def threshold_changed(self, setting: str, value: float) -> None:
        setattr(PARAMS.s1, setting, round(value, 2))
        self.noul_scale.update()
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
