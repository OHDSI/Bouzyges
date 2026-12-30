import collections
import logging

from PyQt6 import QtCore, QtWidgets

from bouzyges.utils.logger import FORMATTER


class BouzygesLoggingSpace(logging.Handler):
    """\
A logging handler that shows the latest records in a text widget.

Logging a record only stores it; a timer of the widget draws the stored ones.
Records may come from other threads, and logging stays cheap however many there
are. The log file and the console still get every record in full.
"""

    max_records = 50
    max_chars = 1000
    interval_ms = 250

    def __init__(self) -> None:
        super().__init__()
        self.widget = QtWidgets.QPlainTextEdit()
        self.widget.setReadOnly(True)

        self._records: collections.deque[str] = collections.deque(
            maxlen=self.max_records
        )
        self._stale = False
        timer = QtCore.QTimer(self.widget)
        timer.timeout.connect(self.refresh)
        timer.start(self.interval_ms)

        self.setFormatter(FORMATTER)

    def emit(self, record):
        text = self.format(record)
        if len(text) > self.max_chars:
            text = text[: self.max_chars] + " [...]"
        self._records.append(text)
        self._stale = True

    def refresh(self) -> None:
        """Draw the records logged since the last call."""
        if not self._stale:
            return
        assert self.lock is not None  # held by `handle` around `emit`
        with self.lock:
            lines = list(self._records)
            self._stale = False
        self.widget.setPlainText("\n".join(lines))
        bar = self.widget.verticalScrollBar()
        assert bar is not None
        bar.setValue(bar.maximum())
