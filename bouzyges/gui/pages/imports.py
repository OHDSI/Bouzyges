"""Step: take the settings from a configuration file, if there is one."""

from PyQt6 import QtCore, QtGui, QtWidgets

from .base import StepPage
from ..widgets import set_icon


class ImportPage(StepPage):
    title = "Import configuration"
    intro = (
        "Load a saved configuration to fill in the steps, or skip to fill "
        "them in yourself."
    )

    load_requested = QtCore.pyqtSignal()
    skip_requested = QtCore.pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.path: str | None = None
        """The file the settings were taken from"""
        self.load_button = QtWidgets.QPushButton("Load configuration")
        set_icon(self.load_button, QtGui.QIcon.ThemeIcon.DocumentOpen)
        self.load_button.clicked.connect(lambda: self.load_requested.emit())
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.load_button)
        self.skip_button = QtWidgets.QPushButton("Skip")
        set_icon(self.skip_button, QtGui.QIcon.ThemeIcon.MediaSkipForward)
        self.skip_button.clicked.connect(lambda: self.skip_requested.emit())
        row.addWidget(self.skip_button)
        row.addStretch()
        self.body.addLayout(row)
        self.loaded = QtWidgets.QLabel()
        self.loaded.setWordWrap(True)
        self.body.addWidget(self.loaded)
        self.load()

    def _load(self) -> None:
        self.loaded.setText(f"Loaded {self.path}" if self.path else "")

    def summary(self) -> str:
        return self.path or "Not imported"
