"""\
The dialog for the environment variables: values for this session, and values
saved to a new `.env` file.
"""

import os

from PyQt6 import QtWidgets

from bouzyges.parameters import PARAMS, EnvironmentParameters
from bouzyges.utils import env, paths
from bouzyges.utils.logger import LOGGER

from .settings import remember_env_files
from .widgets import hint

VARIABLES = tuple(EnvironmentParameters.model_fields)
# Read by the Azure client if ours are not set, shown when they are
FALLBACKS = ("AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT")


def _fields(form: QtWidgets.QFormLayout) -> dict[str, QtWidgets.QLineEdit]:
    fields = {}
    form.setFieldGrowthPolicy(
        QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
    )
    for name in VARIABLES:
        edit = QtWidgets.QLineEdit()
        edit.setEchoMode(QtWidgets.QLineEdit.EchoMode.Password)
        fields[name] = edit
        form.addRow(name, edit)
    return fields


def _typed(fields: dict[str, QtWidgets.QLineEdit]) -> dict[str, str]:
    return {n: e.text() for n, e in fields.items() if e.text()}


class EnvironmentDialog(QtWidgets.QDialog):
    """Nothing is changed until the button of a tab is pressed."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.logger = LOGGER.getChild("GUI").getChild(type(self).__name__)
        self.setWindowTitle("Environment variables")
        self.setMinimumWidth(620)

        layout = QtWidgets.QVBoxLayout(self)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self._session_tab(), "This session")
        self.tabs.addTab(self._file_tab(), "New .env file")
        layout.addWidget(self.tabs)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Close
        )
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._update_buttons()

    def _session_tab(self) -> QtWidgets.QWidget:
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        layout.addWidget(
            hint(
                "The variables in use. What you change here wins over every "
                "file, and is forgotten when Bouzyges closes."
            )
        )
        form = QtWidgets.QFormLayout()
        self.fields = _fields(form)
        for name, edit in self.fields.items():
            edit.setText(os.getenv(name, ""))
            edit.setPlaceholderText("Not set")
            edit.textChanged.connect(self._update_buttons)
        for name in FALLBACKS:
            if value := os.getenv(name):
                edit = QtWidgets.QLineEdit(value)
                edit.setEchoMode(QtWidgets.QLineEdit.EchoMode.Password)
                edit.setReadOnly(True)
                form.addRow(name, edit)
        layout.addLayout(form)

        row = QtWidgets.QHBoxLayout()
        self.forget_button = QtWidgets.QPushButton("Forget typed values")
        self.forget_button.clicked.connect(self.forget)
        self.apply_button = QtWidgets.QPushButton("Apply")
        self.apply_button.clicked.connect(self.apply)
        row.addStretch()
        row.addWidget(self.forget_button)
        row.addWidget(self.apply_button)
        layout.addLayout(row)
        layout.addStretch()
        return tab

    def _file_tab(self) -> QtWidgets.QWidget:
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        layout.addWidget(
            hint(
                "The fields you fill in are saved to a file that only you can "
                "read, which is added to the end of the environment files of "
                "the run."
            )
        )
        form = QtWidgets.QFormLayout()
        self.file_fields = _fields(form)
        for edit in self.file_fields.values():
            edit.textChanged.connect(self._update_buttons)
        layout.addLayout(form)
        self.failure = hint()
        self.failure.hide()
        layout.addWidget(self.failure)

        row = QtWidgets.QHBoxLayout()
        self.save_button = QtWidgets.QPushButton("Save and add…")
        self.save_button.clicked.connect(self.save_and_add)
        row.addStretch()
        row.addWidget(self.save_button)
        layout.addLayout(row)
        layout.addStretch()
        return tab

    def _update_buttons(self) -> None:
        # The fields of one tab are made before the button of the other
        if hasattr(self, "save_button"):
            self.apply_button.setEnabled(bool(self._changed()))
            self.forget_button.setEnabled(bool(env.session()))
            self.save_button.setEnabled(bool(_typed(self.file_fields)))

    def _changed(self) -> dict[str, str]:
        """The fields that differ from the variables, "" for a cleared one."""
        return {
            name: edit.text()
            for name, edit in self.fields.items()
            if edit.text() != os.getenv(name, "")
        }

    def apply(self) -> None:
        if values := self._changed():
            env.set_session(env.session() | values)
            self._commit()

    def forget(self) -> None:
        env.set_session({})
        self._commit()

    def _choose_target(self) -> str:
        directory = paths.documents_dir()
        directory.mkdir(parents=True, exist_ok=True)
        return QtWidgets.QFileDialog.getSaveFileName(
            self, "Save environment file", str(directory / "bouzyges.env")
        )[0]

    def save_and_add(self) -> None:
        values = _typed(self.file_fields)
        if not values:
            return
        try:
            path = self._choose_target()
            if not path:  # the dialog was cancelled
                return
            env.write_file(path, values)
        except OSError as e:
            self.logger.error(f"Could not save the environment file: {e}")
            self.failure.setText(f"Could not save the file: {e}")
            self.failure.show()
            return
        PARAMS.env_files = [f for f in PARAMS.env_files if f != path] + [path]
        remember_env_files(PARAMS.env_files)
        self._commit()

    def _commit(self) -> None:
        for problem in PARAMS.load_environment():
            self.logger.error(problem)
        self.accept()
