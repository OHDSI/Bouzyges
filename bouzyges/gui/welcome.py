"""The start screen: set up a new run, or resume an earlier one."""

from PyQt6 import QtCore, QtWidgets

from .animation import AsciiAnimation
from .widgets import heading, hint


class _Choice(QtWidgets.QFrame):
    """One way to go on: what it is, what it does, and the button for it."""

    def __init__(self, title: str, explanation: str, action: str) -> None:
        super().__init__()
        # The frame of the style is all but invisible in some dark themes
        self.setObjectName("choice")
        self.setStyleSheet(
            "#choice { background: palette(base); border-radius: 8px;"
            " border: 1px solid palette(mid); }"
        )
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(6)
        layout.addWidget(heading(title, 1.15))
        layout.addWidget(hint(explanation))
        layout.addStretch()
        self.button = QtWidgets.QPushButton(action)
        row = QtWidgets.QHBoxLayout()
        row.addStretch()
        row.addWidget(self.button)
        layout.addLayout(row)


class WelcomeScreen(QtWidgets.QScrollArea):
    """Scrolls rather than clips, with a large font or in a small window."""

    new_requested = QtCore.pyqtSignal()
    resume_requested = QtCore.pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.setWidgetResizable(True)
        self.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)

        self.animation = AsciiAnimation()

        new = _Choice(
            "New run",
            "Choose the source, model, input and output, then run.",
            "Set up a new run",
        )
        self.new_button = new.button
        self.new_button.clicked.connect(lambda: self.new_requested.emit())
        resume = _Choice(
            "Resume a run",
            "Continue a failed or stopped run: pick the directory with its "
            "history.jsonl.",
            "Choose directory...",
        )
        self.resume_button = resume.button
        self.resume_button.clicked.connect(lambda: self.resume_requested.emit())

        # Side by side, to leave the height to the ox
        choices = QtWidgets.QHBoxLayout()
        choices.setSpacing(12)
        choices.addWidget(new, 1)
        choices.addWidget(resume, 1)

        column = QtWidgets.QWidget()
        column.setMaximumWidth(self.animation.natural_size().width())
        layout = QtWidgets.QVBoxLayout(column)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        # What the ox does not take centres the rest
        layout.addStretch(1)
        layout.addWidget(heading("Bouzyges", 1.8))
        layout.addWidget(hint("Find the SNOMED CT ancestors of your terms."))
        layout.addSpacing(6)
        layout.addWidget(self.animation, 1000)
        layout.addSpacing(6)
        layout.addLayout(choices)
        layout.addStretch(1)

        # Centred by stretches: an alignment would cut wrapped text short
        row = QtWidgets.QHBoxLayout()
        row.addStretch(1)
        row.addWidget(column, 100)
        row.addStretch(1)
        page = QtWidgets.QWidget()
        page.setLayout(row)
        self.setWidget(page)
