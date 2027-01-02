"""\
Asking what OHDSI Athena has, for every place that does: the button, what it says
while it asks and once it knows, and the request on a thread of its own.
"""

import logging
import threading
from collections.abc import Callable

from PyQt6 import QtCore, QtWidgets

from bouzyges.releases import ReleaseError, iso_date
from bouzyges.releases.athena import AthenaVersion, snomed_version
from bouzyges.releases.providers import redact

from .widgets import hint


def describe(error: Exception, logger: logging.Logger) -> str:
    """What to show of an error, which is logged too."""
    message = redact(str(error))
    if not isinstance(error, ReleaseError):
        message = f"{type(error).__name__}: {message}"
    logger.error(message)
    return message


class Background(QtCore.QObject):
    """Runs work on threads of their own, and brings the results back."""

    returned = QtCore.pyqtSignal(object, object, object)
    """What to call with the result, the result, and the error"""

    def __init__(self, parent: QtCore.QObject) -> None:
        super().__init__(parent)
        self.returned.connect(lambda then, result, error: then(result, error))

    def run(
        self, work: Callable[[], object], then: Callable
    ) -> threading.Thread:
        """Call `then` with what `work` returns or raises, on this thread."""

        def run() -> None:
            result, error = None, None
            try:
                result = work()
            except Exception as e:
                error = e
            self.post(then, result, error)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return thread

    def post(
        self, then: Callable, result: object = None, error: object = None
    ) -> None:
        """Call `then` on the thread of this object, from any thread."""
        try:
            self.returned.emit(then, result, error)
        except RuntimeError:
            pass  # The window is gone


class AthenaLookup(QtWidgets.QWidget):
    """A button that asks, and under it the answer. Nothing asks by itself."""

    asked = QtCore.pyqtSignal()
    """The button was pressed, and the answer before is forgotten"""
    found = QtCore.pyqtSignal()
    """`version` is there"""

    def __init__(self, caption: str, logger: logging.Logger) -> None:
        super().__init__()
        self.logger = logger
        self.version: AthenaVersion | None = None
        self._asking = 0
        """Which of the requests is the awaited one"""
        self._background = Background(self)

        self.button = QtWidgets.QPushButton(caption)
        self.button.setToolTip(
            "Ask athena.ohdsi.org for its vocabulary release, and GitHub for "
            "the SNOMED CT date in the notes of that release"
        )
        self.button.setAutoDefault(False)
        self.button.clicked.connect(self.ask)
        self.text = hint()
        self.text.hide()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.button, 0, QtCore.Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.text)

    def clear(self) -> None:
        """Forget the answer, and one still on its way."""
        self._asking += 1
        self.version = None
        self.text.hide()
        self.button.setEnabled(True)

    def ask(self) -> None:
        self.clear()
        number = self._asking
        self.button.setEnabled(False)
        self._show("Asking OHDSI Athena...")
        self.asked.emit()

        def asking_github(vocabulary_release: str) -> None:
            def show(*_) -> None:
                if number == self._asking:
                    self._show(
                        "OHDSI Athena has vocabulary release "
                        f"{vocabulary_release}. Asking GitHub for the SNOMED "
                        "CT date in its release notes..."
                    )

            # From the thread that asks, and queued ahead of the answer
            self._background.post(show)

        def answered(result, error) -> None:
            if number != self._asking:
                return
            self.button.setEnabled(True)
            if error is not None:
                self._show(
                    "SNOMED CT International version unknown. "
                    + describe(error, self.logger)
                )
                return
            self.version = result
            self.say()
            self.found.emit()

        self._background.run(
            lambda: snomed_version(asking_github=asking_github), answered
        )

    def say(self, remark: str = "") -> None:
        """Say what Athena has, and what that means here."""
        athena = self.version
        if athena is None:
            return
        earlier = (
            ""
            if athena.noted_in == athena.vocabulary_release
            else f" for {athena.noted_in}, the last to change SNOMED CT"
        )
        self._show(
            f"OHDSI Athena has vocabulary release {athena.vocabulary_release}, "
            "with SNOMED CT International "
            f"{iso_date(athena.release)}. The date is from the OHDSI release "
            f"notes on GitHub{earlier}.{remark}"
        )

    def _show(self, text: str) -> None:
        self.text.setText(text)
        self.text.show()
