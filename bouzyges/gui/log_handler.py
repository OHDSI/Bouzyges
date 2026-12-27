import logging

from PyQt6 import QtCore, QtWidgets

from bouzyges.utils.logger import FORMATTER


class _LogModel(QtCore.QStringListModel):
    """\
The lines of the log. Records may come from other threads: a signal brings
them to the thread of the interface.
"""

    message = QtCore.pyqtSignal(str)
    max_records = 2000

    def __init__(self) -> None:
        super().__init__()
        self.message.connect(self.append)

    @QtCore.pyqtSlot(str)
    def append(self, text: str) -> None:
        row = self.rowCount()
        self.insertRow(row)
        self.setData(self.index(row), text)

        # Limit the number of records
        if self.rowCount() > self.max_records:
            self.removeRow(0)


class BouzygesLoggingSpace(logging.Handler):
    """\
A logging handler that outputs log records to a QListView widget.
"""

    def __init__(self) -> None:
        super().__init__()
        self.widget = QtWidgets.QListView()
        # Owned here: the logger may outlive the window
        self.model = _LogModel()
        self.widget.setModel(self.model)
        self.model.rowsInserted.connect(self.widget.scrollToBottom)
        self.widget.setWordWrap(True)
        self.widget.setAlternatingRowColors(True)
        self.widget.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers
        )

        self.setFormatter(FORMATTER)

    def emit(self, record):
        self.model.message.emit(self.format(record))
