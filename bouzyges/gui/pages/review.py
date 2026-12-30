"""Step: check the settings and run."""

import html
from collections.abc import Sequence

from PyQt6 import QtCore, QtGui, QtWidgets

from .base import ERROR_STYLE, StepPage
from ..widgets import set_icon


class ReviewPage(StepPage):
    title = "Review and run"
    intro = (
        "Check the settings, then run. Choose a step on the left to change it."
    )
    fill = True

    run_requested = QtCore.pyqtSignal()
    step_requested = QtCore.pyqtSignal(int)

    def __init__(self, steps: Sequence[StepPage]) -> None:
        super().__init__()
        self.steps = steps
        self.outcome: str | None = None
        """Why the last run did not begin, until a setting changes"""

        self.overview = QtWidgets.QLabel()
        self.overview.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.overview.setWordWrap(True)
        self.overview.linkActivated.connect(
            lambda link: self.step_requested.emit(int(link))
        )
        self.body.addWidget(self.overview)

        self.run_button = QtWidgets.QPushButton("Run")
        set_icon(self.run_button, QtGui.QIcon.ThemeIcon.MediaPlaybackStart)
        self.run_button.setMinimumWidth(120)
        self.run_button.clicked.connect(lambda: self.run_requested.emit())
        self.run_status = QtWidgets.QLabel()
        self.run_status.linkActivated.connect(
            lambda link: self.step_requested.emit(int(link))
        )
        self.run_status.setStyleSheet("font-weight: bold;")
        run_layout = QtWidgets.QHBoxLayout()
        run_layout.addWidget(self.run_button)
        self.run_status.setWordWrap(True)
        run_layout.addWidget(self.run_status, 1)
        self.body.addLayout(run_layout)

        self.body.addStretch()

    def _load(self) -> None:
        self.outcome = None

    def show_state(self) -> None:
        """List the settings and what is wrong with them, and gate Run."""
        rows = []
        invalid = []
        for index, step in enumerate(self.steps):
            problems = step.problems()
            link = f'<a href="{index}">{index + 1}. {step.title}</a>'
            if problems:
                invalid.append(link)
            lines = [html.escape(step.summary())]
            lines += [
                f'<span style="{ERROR_STYLE}">{html.escape(p)}</span>'
                for p in problems
            ]
            rows.append(
                f"<tr><td>{link}&nbsp;&nbsp;</td>"
                f"<td>{'<br>'.join(lines)}</td></tr>"
            )
        self.overview.setText(f'<table cellpadding="2">{"".join(rows)}</table>')
        self.run_button.setEnabled(not invalid)
        if invalid:
            status = f"Not ready, fix {', '.join(invalid)}"
        else:
            status = self.outcome or "Ready"
        self.run_status.setText(f"Status: {status}")
