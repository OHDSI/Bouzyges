"""\
Asking what OHDSI Athena has, for every place that does: the button, and what it
says while it asks and once it knows.
"""

import asyncio
import logging

import qasync
from PyQt6 import QtCore, QtWidgets

from bouzyges.snomedctl import iso_date
from bouzyges.snomedctl.athena import AthenaVersion, snomed_version
from bouzyges.snomedctl.providers import error_message

from .widgets import hint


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
        self._job: asyncio.Task | None = None
        """The request under way, or the last one"""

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
        self.cancel()
        self._job = None
        self.version = None
        self.text.hide()
        self.button.setEnabled(True)

    def cancel(self) -> asyncio.Task | None:
        """Abandon the request under way, and return it to be waited for."""
        if self._job is None or self._job.done():
            return None
        self._job.cancel()
        return self._job

    @qasync.asyncSlot()
    async def ask(self) -> None:
        self.clear()

        def asking_github(vocabulary_release: str) -> None:
            self._show(
                f"OHDSI Athena has vocabulary release {vocabulary_release}. "
                "Asking GitHub for the SNOMED CT date in its release notes..."
            )

        job = self._job = asyncio.ensure_future(
            snomed_version(asking_github=asking_github)
        )
        self.button.setEnabled(False)
        self._show("Asking OHDSI Athena...")
        self.asked.emit()
        try:
            version = await job
        except asyncio.CancelledError:
            # Not ours to swallow if the whole program is stopping
            if asyncio.current_task().cancelling():
                raise
            return
        except Exception as e:
            if job is self._job:
                message = error_message(e)
                self.logger.error(message)
                self.button.setEnabled(True)
                self._show(
                    f"SNOMED CT International version unknown. {message}"
                )
            return
        if job is not self._job:
            return
        self.button.setEnabled(True)
        self.version = version
        self.say()
        self.found.emit()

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
