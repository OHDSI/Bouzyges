"""The concepts that terms start from: one SCTID to a row."""

from collections.abc import Awaitable, Callable

from PyQt6 import QtCore, QtGui, QtWidgets

from bouzyges.models import Concept
from bouzyges.utils.exceptions import BouzygesError

from .connection import ConnectionTest
from .widgets import hint, set_icon

# What the server says about the SCTIDs: the concepts, what is wrong with the
# others, and warnings about the concepts
Verdict = tuple[dict[int, Concept], dict[int, str], list[str]]
# No leading zero, and no longer than an SCTID gets
SCTID_PATTERN = "[1-9][0-9]{0,17}"


class _Row(QtWidgets.QWidget):
    def __init__(self, sctid: str) -> None:
        super().__init__()
        self.edit = QtWidgets.QLineEdit(sctid)
        self.edit.setPlaceholderText("SCTID")
        self.edit.setFixedWidth(220)
        self.edit.setValidator(
            QtGui.QRegularExpressionValidator(
                QtCore.QRegularExpression(SCTID_PATTERN)
            )
        )
        self.term = hint()
        self.remove = QtWidgets.QPushButton("Remove")
        set_icon(self.remove, QtGui.QIcon.ThemeIcon.ListRemove)

        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.edit)
        layout.addWidget(self.term, 1)
        layout.addWidget(self.remove)


class EntryDomains(QtWidgets.QWidget):
    """A list of SCTIDs, with "Verify" to show what the server calls them."""

    edited = QtCore.pyqtSignal()
    """The user changed the list"""

    def __init__(
        self,
        look_up: Callable[[list[int]], Awaitable[Verdict]],
        timeout: Callable[[], float],
    ) -> None:
        super().__init__()
        self.look_up = look_up
        self.rows: list[_Row] = []

        self._rows_layout = QtWidgets.QVBoxLayout()
        self.add_button = QtWidgets.QPushButton("Add")
        set_icon(self.add_button, QtGui.QIcon.ThemeIcon.ListAdd)
        self.add_button.clicked.connect(self._add_clicked)
        self.verification = ConnectionTest(
            self._verify, timeout, "Verify", "Verification failed"
        )

        add = QtWidgets.QHBoxLayout()
        add.addWidget(self.add_button)
        add.addStretch()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(self._rows_layout)
        layout.addLayout(add)
        layout.addWidget(self.verification)

    def values(self) -> list[int]:
        return [int(t) for row in self.rows if (t := row.edit.text())]

    def has_blank(self) -> bool:
        return not all(row.edit.text() for row in self.rows)

    def set_values(self, sctids: list[int]) -> None:
        while self.rows:
            self._drop(self.rows[0])
        for sctid in sctids:
            self._append(str(sctid))

    def reset(self) -> None:
        """Forget what the server said: the settings changed."""
        self.verification.reset()
        for row in self.rows:
            row.term.clear()

    def _append(self, sctid: str) -> _Row:
        row = _Row(sctid)
        row.edit.textChanged.connect(lambda _: self.edited.emit())
        row.remove.clicked.connect(lambda: self._remove_clicked(row))
        self.rows.append(row)
        self._rows_layout.addWidget(row)
        self._allow_removal()
        return row

    def _drop(self, row: _Row) -> None:
        self.rows.remove(row)
        self._rows_layout.removeWidget(row)
        row.setParent(None)
        row.deleteLater()
        self._allow_removal()

    def _allow_removal(self) -> None:
        # A run needs at least one
        for row in self.rows:
            row.remove.setEnabled(len(self.rows) > 1)

    def _add_clicked(self) -> None:
        self._append("").edit.setFocus()
        self.edited.emit()

    def _remove_clicked(self, row: _Row) -> None:
        self._drop(row)
        self.edited.emit()

    async def _verify(self) -> str:
        sctids = self.values()
        if not sctids:
            raise BouzygesError("Enter an SCTID first.")
        found, problems, warnings = await self.look_up(sctids)
        for row in self.rows:
            sctid = int(row.edit.text() or 0)
            if concept := found.get(sctid):
                row.term.setText(concept.pt)
            else:
                row.term.setText(problems.get(sctid, ""))
        if problems:
            raise BouzygesError(
                f"{len(problems)} of the SCTIDs can not be used."
            )
        return "\n".join(
            ["All SCTIDs can be used."]
            + [f"Warning: {warning}." for warning in warnings]
        )
