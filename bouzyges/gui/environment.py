"""The dialog for the environment variables, typed or read from a .env file."""

import os

from dotenv import dotenv_values
from PyQt6 import QtCore, QtGui, QtWidgets

from bouzyges.parameters import PARAMS, EnvironmentParameters
from bouzyges.utils.logger import LOGGER

from .widgets import hint, set_icon


class EnvironmentDialog(QtWidgets.QDialog):
    """\
Secrets and other environment variables of this session. Nothing is changed
until the dialog is saved.
"""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.logger = LOGGER.getChild("GUI").getChild(type(self).__name__)
        self.setWindowTitle("Environment variables")
        self.setMinimumWidth(620)
        # Variables of a .env file that have no field here
        self.extra: dict[str, str] = {}

        layout = QtWidgets.QVBoxLayout(self)
        warning = QtWidgets.QLabel(
            "<b>Warning</b>: what you set here does not persist between "
            "sessions. For security reasons it is neither logged nor saved in "
            "the configuration file. Keep it in a <code>.env</code> file."
        )
        warning.setWordWrap(True)
        layout.addWidget(warning)

        form = QtWidgets.QFormLayout()
        form.setFieldGrowthPolicy(
            QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
        )
        self.fields: dict[str, QtWidgets.QLineEdit] = {}
        for name in EnvironmentParameters.model_fields:
            edit = QtWidgets.QLineEdit()
            edit.setText(getattr(PARAMS.env, name) or "")
            edit.setPlaceholderText("Not set")
            edit.setEchoMode(QtWidgets.QLineEdit.EchoMode.PasswordEchoOnEdit)
            self.fields[name] = edit
            form.addRow(name, edit)
        layout.addLayout(form)

        self.load_button = QtWidgets.QPushButton("Load .env file")
        set_icon(self.load_button, QtGui.QIcon.ThemeIcon.DocumentOpen)
        self.load_button.clicked.connect(self.load_file)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.load_button)
        row.addStretch()
        layout.addLayout(row)
        self.loaded = hint()
        self.loaded.hide()
        layout.addWidget(self.loaded)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Save
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _choose_file(self) -> str:
        dialog = QtWidgets.QFileDialog(self, "Select a .env file")
        dialog.setFileMode(QtWidgets.QFileDialog.FileMode.ExistingFile)
        # The native dialogs hide dot files
        dialog.setOption(QtWidgets.QFileDialog.Option.DontUseNativeDialog)
        dialog.setFilter(
            QtCore.QDir.Filter.AllEntries
            | QtCore.QDir.Filter.AllDirs
            | QtCore.QDir.Filter.Hidden
            | QtCore.QDir.Filter.NoDotAndDotDot
        )
        if not dialog.exec():
            return ""
        return dialog.selectedFiles()[0]

    def load_file(self) -> None:
        """Fill in the fields from a file; its values win over current ones."""
        path = self._choose_file()
        if not path:  # the dialog was cancelled
            return
        try:
            with open(path, encoding="utf-8") as stream:
                values = dotenv_values(stream=stream)
        except (OSError, UnicodeError) as e:
            self.loaded.setText(f"Could not read {path}: {e}")
            self.loaded.show()
            return

        values = {k: v for k, v in values.items() if v}
        for name, value in values.items():
            if name in self.fields:
                self.fields[name].setText(value)
        self.extra = {k: v for k, v in values.items() if k not in self.fields}
        # Names only, never values
        found = ", ".join(values) or "no variables"
        self.loaded.setText(f"From {path}: {found}. Save to apply.")
        self.loaded.show()

    def save(self) -> None:
        values = {name: edit.text() for name, edit in self.fields.items()}
        for name, value in values.items():
            setattr(PARAMS.env, name, value or None)
        # The client libraries read the environment
        for name, value in (self.extra | values).items():
            if value:
                self.logger.debug(f"Setting {name}")
                os.environ[name] = value
            else:
                self.logger.debug(f"Unsetting {name}")
                os.environ.pop(name, None)
        self.accept()
