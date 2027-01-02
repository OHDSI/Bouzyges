"""\
The dialog for the environment variables: values for this session, and values
saved to a new `.env` file.
"""

import os
import re
from collections.abc import Iterable

from PyQt6 import QtCore, QtGui, QtWidgets

from bouzyges.parameters import PARAMS, EnvironmentParameters
from bouzyges.utils import env, paths
from bouzyges.utils.logger import LOGGER

from .settings import remember_env_files
from .widgets import WARNING_STYLE, hint, set_icon

VARIABLES = tuple(EnvironmentParameters.model_fields)
# Read by the Azure client if ours is not set: shown, with ours, when it is set
FALLBACKS = {"AZURE_OPENAI_API_KEY": "AZURE_API_KEY"}
# What a variable added by the user may be called
NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _secret(value: str = "") -> QtWidgets.QLineEdit:
    edit = QtWidgets.QLineEdit(value)
    edit.setEchoMode(QtWidgets.QLineEdit.EchoMode.Password)
    return edit


def _fields(
    form: QtWidgets.QFormLayout, names: tuple[str, ...]
) -> dict[str, QtWidgets.QLineEdit]:
    fields = {}
    form.setFieldGrowthPolicy(
        QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
    )
    for name in names:
        edit = _secret()
        fields[name] = edit
        form.addRow(name, edit)
    return fields


def _typed(fields: dict[str, QtWidgets.QLineEdit]) -> dict[str, str]:
    return {n: e.text() for n, e in fields.items() if e.text()}


class _NewVariable(QtWidgets.QWidget):
    """A row for a variable that the user names."""

    def __init__(self) -> None:
        super().__init__()
        self.name = QtWidgets.QLineEdit()
        self.name.setPlaceholderText("Name")
        self.value = _secret()
        self.value.setPlaceholderText("Value")
        self.remove_button = QtWidgets.QPushButton("Remove")
        set_icon(self.remove_button, QtGui.QIcon.ThemeIcon.ListRemove)
        # Enter in a field must not remove a row
        self.remove_button.setAutoDefault(False)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.name, 2)
        layout.addWidget(self.value, 3)
        layout.addWidget(self.remove_button)


class EnvironmentDialog(QtWidgets.QDialog):
    """\
Nothing is changed until the button of a tab is pressed.

`names` limits both tabs to those variables of Bouzyges; the others are left as
they are.
"""

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        names: Iterable[str] | None = None,
    ) -> None:
        super().__init__(parent)
        wanted = set(VARIABLES if names is None else names)
        if unknown := wanted - set(VARIABLES):
            raise ValueError(f"Not variables of Bouzyges: {sorted(unknown)}")
        self.names = tuple(n for n in VARIABLES if n in wanted)
        self.new_variables: list[_NewVariable] = []
        self.logger = LOGGER.getChild("GUI").getChild(type(self).__name__)
        self.setWindowTitle("Environment variables")
        self.setMinimumWidth(620)

        layout = QtWidgets.QVBoxLayout(self)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self._session_tab(), "This session")
        self.tabs.addTab(self._file_tab(), "New .env file")
        layout.addWidget(self.tabs)
        if self.names != VARIABLES:
            layout.addWidget(
                hint(
                    "Only the variables needed here are shown, and the others "
                    'are left as they are. "Edit environment variables" on the '
                    '"Environment" step shows all of them.'
                )
            )

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Close
        )
        buttons.rejected.connect(self.reject)
        set_icon(
            buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Close),
            QtGui.QIcon.ThemeIcon.WindowClose,
        )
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
        self.fields = _fields(form, self.names)
        for name, edit in self.fields.items():
            edit.setText(os.getenv(name, ""))
            edit.setPlaceholderText("Not set")
            edit.textChanged.connect(self._update_buttons)
        for name, ours in FALLBACKS.items():
            if ours in self.names and (value := os.getenv(name)):
                edit = _secret(value)
                edit.setReadOnly(True)
                form.addRow(name, edit)
        layout.addLayout(form)

        row = QtWidgets.QHBoxLayout()
        self.forget_button = QtWidgets.QPushButton("Forget typed values")
        set_icon(self.forget_button, QtGui.QIcon.ThemeIcon.EditClear)
        self.forget_button.clicked.connect(self.forget)
        self.apply_button = QtWidgets.QPushButton("Apply")
        set_icon(self.apply_button, QtGui.QIcon.ThemeIcon.ViewRefresh)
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
                "the run. You can add variables of your own."
            )
        )
        form = QtWidgets.QFormLayout()
        self.file_fields = _fields(form, self.names)
        for edit in self.file_fields.values():
            edit.textChanged.connect(self._update_buttons)
        layout.addLayout(form)

        added = QtWidgets.QWidget()
        self.added_layout = QtWidgets.QVBoxLayout(added)
        self.added_layout.setContentsMargins(0, 0, 0, 0)
        self.added_layout.addStretch()
        # Scrolls, so that many rows do not push the buttons off the screen
        self.added_area = QtWidgets.QScrollArea()
        self.added_area.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.added_area.setWidgetResizable(True)
        self.added_area.setWidget(added)
        # `setWidget` gives it a background of its own, unlike the tab's
        added.setAutoFillBackground(False)
        self.added_area.viewport().setAutoFillBackground(False)
        self.added_area.hide()
        layout.addWidget(self.added_area)
        self.add_button = QtWidgets.QPushButton("Add variable")
        set_icon(self.add_button, QtGui.QIcon.ThemeIcon.ListAdd)
        self.add_button.setAutoDefault(False)
        self.add_button.clicked.connect(self.add_variable)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.add_button)
        row.addStretch()
        layout.addLayout(row)

        # Why the button is disabled
        self.problem = QtWidgets.QLabel()
        self.problem.setWordWrap(True)
        self.problem.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.problem.setStyleSheet(WARNING_STYLE)
        self.problem.hide()
        layout.addWidget(self.problem)
        self.failure = hint()
        self.failure.hide()
        layout.addWidget(self.failure)

        row = QtWidgets.QHBoxLayout()
        self.save_button = QtWidgets.QPushButton("Save and add…")
        set_icon(self.save_button, QtGui.QIcon.ThemeIcon.DocumentSaveAs)
        self.save_button.clicked.connect(self.save_and_add)
        row.addStretch()
        row.addWidget(self.save_button)
        layout.addLayout(row)
        layout.addStretch()
        return tab

    def add_variable(self) -> None:
        row = _NewVariable()
        row.name.textChanged.connect(self._update_buttons)
        row.value.textChanged.connect(self._update_buttons)
        row.remove_button.clicked.connect(lambda: self.remove_variable(row))
        # Before the stretch
        self.added_layout.insertWidget(len(self.new_variables), row)
        self.new_variables.append(row)
        self._fit_added()
        row.name.setFocus()
        self._update_buttons()

    def remove_variable(self, row: _NewVariable) -> None:
        self.new_variables.remove(row)
        self.added_layout.removeWidget(row)
        row.hide()
        row.deleteLater()
        self._fit_added()
        self._update_buttons()

    def _fit_added(self) -> None:
        """Room for up to four of the added rows."""
        rows = self.new_variables[:4]
        self.added_area.setVisible(bool(rows))
        if rows:
            spacing = self.added_layout.spacing()
            self.added_area.setFixedHeight(
                sum(r.sizeHint().height() + spacing for r in rows)
            )

    def _file_problem(self) -> str | None:
        """Why the added rows cannot be saved; empty rows are left out."""
        # Windows does not tell the case of a name apart
        own = {name.upper() for name in VARIABLES}
        shown = {name.upper() for name in self.names}
        seen: set[str] = set()
        for row in self.new_variables:
            name, value = row.name.text().strip(), row.value.text()
            if not name:
                if value:
                    return "Cannot save: a value has no variable name."
                continue
            if not NAME.fullmatch(name):
                return (
                    f'Cannot save: "{name}" is not a variable name. Use the '
                    "letters A to Z, digits and _, and do not start with a "
                    "digit."
                )
            key = name.upper()
            if key in shown:
                return f"Cannot save: {name} already has a field above."
            if key in own:
                return (
                    f"Cannot save: {name} is a variable of Bouzyges that is "
                    'not shown here. Set it from the "Environment" step.'
                )
            if key in seen:
                return f"Cannot save: {name} is added twice."
            seen.add(key)
            if not value:
                return f"Cannot save: {name} has no value."
        return None

    def _file_values(self) -> dict[str, str]:
        """What the second tab saves, if there is no problem with it."""
        added = {
            row.name.text().strip(): row.value.text()
            for row in self.new_variables
            if row.name.text().strip()
        }
        return _typed(self.file_fields) | added

    def _update_buttons(self) -> None:
        # The fields of one tab are made before the button of the other
        if hasattr(self, "save_button"):
            self.apply_button.setEnabled(bool(self._changed()))
            self.forget_button.setEnabled(
                any(name in env.session() for name in self.names)
            )
            problem = self._file_problem()
            self.problem.setText(problem or "")
            self.problem.setVisible(bool(problem))
            self.save_button.setEnabled(
                not problem and bool(self._file_values())
            )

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
        """Forget what was typed for the variables that are shown."""
        env.set_session(
            {n: v for n, v in env.session().items() if n not in self.names}
        )
        self._commit()

    def _choose_target(self) -> str:
        directory = paths.documents_dir()
        directory.mkdir(parents=True, exist_ok=True)
        return QtWidgets.QFileDialog.getSaveFileName(
            self, "Save environment file", str(directory / "bouzyges.env")
        )[0]

    def save_and_add(self) -> None:
        values = self._file_values()
        if self._file_problem() or not values:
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
