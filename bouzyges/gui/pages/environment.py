"""Step: the `.env` files with the keys and endpoints."""

from PyQt6 import QtCore, QtGui, QtWidgets

from bouzyges.parameters import PARAMS
from bouzyges.utils import env

from ..settings import remember_env_files
from ..widgets import choose_env_file, set_icon, hint
from .base import Problem, StepPage


class EnvironmentPage(StepPage):
    resets = ("env_files",)
    title = "Environment"
    intro = (
        "API keys and endpoints can be specified from environment variables. "
        "You can add any amount of .env files to load in order: values from "
        "later files override earlier ones."
    )

    environment_requested = QtCore.pyqtSignal()
    environment_changed = QtCore.pyqtSignal()
    """The user has changed which files are read"""

    def __init__(self) -> None:
        super().__init__()
        self.files = QtWidgets.QListWidget()
        self.files_box = self.add_field("Environment files", self.files)

        row = QtWidgets.QHBoxLayout()
        icons = QtGui.QIcon.ThemeIcon
        for name, text, icon, slot in (
            ("add_button", "Add…", icons.ListAdd, self.add_file),
            ("remove_button", "Remove", icons.ListRemove, self.remove_file),
            ("up_button", "Up", icons.GoUp, lambda: self.move_file(-1)),
            ("down_button", "Down", icons.GoDown, lambda: self.move_file(1)),
        ):
            button = QtWidgets.QPushButton(text)
            set_icon(button, icon)
            button.clicked.connect(slot)
            setattr(self, name, button)
            row.addWidget(button)
        row.addStretch()
        self.body.addLayout(row)

        self.body.addWidget(
            hint(
                "You can also set environment variables for this session"
                " or create new permanent variables using button below."
            )
        )

        self.variables_button = QtWidgets.QPushButton(
            "Edit environment variables"
        )
        set_icon(self.variables_button, icons.DocumentProperties)
        self.variables_button.clicked.connect(
            lambda: self.environment_requested.emit()
        )
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.variables_button)
        row.addStretch()
        self.body.addLayout(row)
        self.load()

    def _load(self) -> None:
        self.files.clear()
        self.files.addItems(PARAMS.env_files)

    def restore_defaults(self) -> None:
        # As removing every file would: remembered, and the environment reread
        self._set_files([], 0)

    def add_file(self) -> None:
        path = choose_env_file(self)
        if not path:  # the dialog was cancelled
            return
        # Last, where it wins over the others
        files = [f for f in PARAMS.env_files if f != path]
        self._set_files([*files, path], len(files))

    def remove_file(self) -> None:
        row = self.files.currentRow()
        if row >= 0:
            files = list(PARAMS.env_files)
            del files[row]
            self._set_files(files, min(row, len(files) - 1))

    def move_file(self, step: int) -> None:
        row = self.files.currentRow()
        files = list(PARAMS.env_files)
        if row < 0 or not 0 <= row + step < len(files):
            return
        files.insert(row + step, files.pop(row))
        self._set_files(files, row + step)

    def _set_files(self, files: list[str], row: int) -> None:
        PARAMS.env_files = files
        for problem in PARAMS.load_environment():
            self.logger.warning(problem)
        remember_env_files(files)
        self.load()
        self.files.setCurrentRow(row)
        self.environment_changed.emit()

    def check(self) -> list[Problem]:
        return [
            (self.files_box, message)
            for message in env.missing_files(PARAMS.env_files)
        ]

    def summary(self) -> str:
        return ", ".join(PARAMS.env_files) or "No environment files"
