"""Widgets shared by the steps."""

import csv
import os
from collections.abc import Callable

from PyQt6 import QtCore, QtGui, QtWidgets

from bouzyges.parameters import IOParameters
from bouzyges.parameters.endpoints import Endpoint
from bouzyges.utils.constants import CSV_SEPARATORS, QUOTING_POLICY
from bouzyges.utils.logger import LOGGER


WARNING_STYLE = (
    "background: #fdf0d5; color: #7a4b00; border: 1px solid #d99a1b;"
    "border-radius: 4px; padding: 6px; font-weight: bold;"
)


def hint(text: str = "") -> QtWidgets.QLabel:
    """A wrapped, muted explanation."""
    label = QtWidgets.QLabel(text)
    label.setWordWrap(True)
    label.setForegroundRole(QtGui.QPalette.ColorRole.PlaceholderText)
    return label


def heading(text: str, scale: float = 1.5) -> QtWidgets.QLabel:
    """A bold title, `scale` times the size of the text."""
    label = QtWidgets.QLabel(text)
    font = label.font()
    font.setPointSizeF(font.pointSizeF() * scale)
    font.setBold(True)
    label.setFont(font)
    return label


def set_icon(
    button: QtWidgets.QAbstractButton, icon: QtGui.QIcon.ThemeIcon
) -> None:
    """The icon of the OS; the text stands alone where it has none."""
    button.setIcon(QtGui.QIcon.fromTheme(icon))


class PathEdit(QtWidgets.QWidget):
    """A path that can be typed or selected in a dialog."""

    def __init__(
        self, choose: Callable[[], str], placeholder: str = ""
    ) -> None:
        super().__init__()
        self.choose = choose
        self.edit = QtWidgets.QLineEdit()
        self.edit.setPlaceholderText(placeholder)
        self.button = QtWidgets.QPushButton("Browse")
        set_icon(self.button, QtGui.QIcon.ThemeIcon.FolderOpen)
        self.button.clicked.connect(self.select)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.edit)
        layout.addWidget(self.button)

    def select(self) -> None:
        if path := self.choose():  # empty if the dialog was cancelled
            self.edit.setText(path)


class EndpointField(QtWidgets.QWidget):
    """\
The address of a server: the field for the config file, the variables that win
over it, and a warning when one of them does.
"""

    def __init__(
        self,
        endpoint: Endpoint | None = None,
        choose: Callable[[], str] = lambda: "",
    ) -> None:
        super().__init__()
        # The "Browse" button is for a source that reads files instead
        self.row = PathEdit(choose)
        self.edit = self.row.edit
        self.row.button.hide()
        self.warning = QtWidgets.QLabel()
        self.warning.setWordWrap(True)
        self.warning.setStyleSheet(WARNING_STYLE)
        self.note = hint()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(self.row)
        layout.addWidget(self.warning)
        layout.addWidget(self.note)
        self.set_endpoint(endpoint)

    def set_endpoint(self, endpoint: Endpoint | None) -> None:
        self.endpoint = endpoint
        if endpoint is not None:
            self.edit.setPlaceholderText(endpoint.default or "Required")
            names = ", then ".join(endpoint.variables)
            self.note.setText(f"Overridable by {names}.")
        self.refresh()

    def refresh(self) -> None:
        """The environment may have changed."""
        variable = self.endpoint and self.endpoint.override()
        # Names the variable, never its value
        self.warning.setText(f"\u26a0 Overridden by {variable}")
        self.warning.setVisible(bool(variable))
        # The warning names the variable already
        self.note.setVisible(self.endpoint is not None and not variable)


class CredentialsField(QtWidgets.QWidget):
    """\
Where the keys of an API come from: the button for the variables, and which of
the keys and endpoint variables are set. Never shows a value.
"""

    NOTE = "Keys are never saved to the configuration."

    def __init__(self) -> None:
        super().__init__()
        self.button = QtWidgets.QPushButton("Edit environment variables")
        set_icon(self.button, QtGui.QIcon.ThemeIcon.DocumentProperties)
        self.status = hint()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.button, 0, QtCore.Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.status)

    def show_status(self, keys: dict[str, bool], endpoint: Endpoint) -> None:
        """`keys` tells whether each key that may be used is set."""
        variables = {v: bool(os.environ.get(v)) for v in endpoint.variables}
        self.status.setText(
            "\n".join(
                f"{name}: {'set' if is_set else 'not set'}"
                for name, is_set in (keys | variables).items()
            )
        )


def url_problem(url: str) -> str | None:
    """What is wrong with an address that was typed for a server."""
    if url.startswith(("http://", "https://")):
        return None
    return "The endpoint URL must start with http:// or https://."


class CsvOptionsWidget(QtWidgets.QWidget):
    """\
CSV dialect of the input or the output file.

`parameters` is a function, as loading a configuration replaces the objects
inside PARAMS.
"""

    changed = QtCore.pyqtSignal()

    def __init__(
        self, parameters: Callable[[], IOParameters], name: str
    ) -> None:
        super().__init__()
        self.logger = LOGGER.getChild(name)
        self.parameters = parameters

        self.sep_cb = QtWidgets.QComboBox()
        self.sep_cb.addItems(CSV_SEPARATORS)
        self.quoting_cb = QtWidgets.QComboBox()
        self.quoting_cb.addItems(QUOTING_POLICY.values())
        self.qc_edit = QtWidgets.QLineEdit()
        self.qc_edit.setPlaceholderText('"')
        self.qc_edit.setMaximumWidth(50)

        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        for text, widget in (
            ("Separator", self.sep_cb),
            ("Quoting", self.quoting_cb),
            ("Quote character", self.qc_edit),
        ):
            layout.addWidget(QtWidgets.QLabel(text))
            layout.addWidget(widget)
            layout.addSpacing(12)
        layout.addStretch()

        self.load()
        self.sep_cb.currentIndexChanged.connect(self.separator_changed)
        self.quoting_cb.currentIndexChanged.connect(self.quoting_policy_changed)
        self.qc_edit.textChanged.connect(self.quote_char_changed)

    def load(self) -> None:
        """Show the parameters without writing them."""
        parameters = self.parameters()
        for widget in (self.sep_cb, self.quoting_cb, self.qc_edit):
            widget.blockSignals(True)
        self.sep_cb.setCurrentIndex(list(CSV_SEPARATORS).index(parameters.sep))
        self.quoting_cb.setCurrentIndex(
            list(QUOTING_POLICY).index(parameters.quoting)
        )
        self.qc_edit.setText(parameters.quotechar)
        self.qc_edit.setEnabled(parameters.quoting != csv.QUOTE_NONE)
        for widget in (self.sep_cb, self.quoting_cb, self.qc_edit):
            widget.blockSignals(False)

    def separator_changed(self, index: int) -> None:
        self.parameters().sep = list(CSV_SEPARATORS)[index]
        self.logger.debug(f"Separator changed to: {self.parameters().sep}")
        self.changed.emit()

    def quoting_policy_changed(self, index: int) -> None:
        quoting = list(QUOTING_POLICY)[index]
        self.parameters().quoting = quoting
        self.logger.debug(
            f"Quoting policy changed to: {quoting}:{QUOTING_POLICY[quoting]}"
        )
        self.qc_edit.setEnabled(quoting != csv.QUOTE_NONE)
        self.changed.emit()

    def quote_char_changed(self, text: str) -> None:
        self.parameters().quotechar = text
        self.logger.debug(f"Quote character changed to: {text!r}")
        self.changed.emit()


def choose_env_file(parent: QtWidgets.QWidget) -> str:
    """Ask for a .env file, "" if the dialog is cancelled."""
    dialog = QtWidgets.QFileDialog(parent, "Select a .env file")
    dialog.setFileMode(QtWidgets.QFileDialog.FileMode.ExistingFile)
    # The others only if asked for
    dialog.setNameFilters(
        ["Environment files (.env .env.* *.env)", "All files (*)"]
    )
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
