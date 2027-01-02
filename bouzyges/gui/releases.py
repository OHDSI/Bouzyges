"""\
The window that lists, downloads and deletes SNOMED CT releases. Nothing else
in the window downloads one.
"""

import threading
from collections.abc import Callable

from PyQt6 import QtCore, QtGui, QtWidgets

from bouzyges import releases
from bouzyges.parameters import PARAMS
from bouzyges.releases import (
    ReleaseError,
    ReleaseNotAvailable,
    format_size,
    iso_date,
)
from bouzyges.releases.athena import AthenaVersion, snomed_version
from bouzyges.releases.providers import (
    PROVIDERS,
    AvailableRelease,
    Provider,
    download,
    provider_for,
    redact,
)
from bouzyges.utils.logger import LOGGER

from .environment import EnvironmentDialog
from .widgets import heading, hint, set_icon

COLUMNS = ("Release", "Downloaded")
# Behind the row of the release that Athena has, in light and dark themes
ATHENA_COLOR = "#ffe08a"
# How long closing waits for a download to stop
STOP_TIMEOUT = 10.0


def missing_release() -> ReleaseNotAvailable | None:
    """Why a run with these settings can not start: no release is there."""
    snomed = PARAMS.snomed
    if snomed.api_schema == "rf2" and snomed.rf2.filepath is None:
        try:
            snomed.rf2.snapshot()
        except ReleaseNotAvailable as e:
            return e
    return None


class _Cancelled(Exception):
    """The user has stopped the download."""


class ReleaseManager(QtWidgets.QDialog):
    """\
The releases kept on this computer and those that can be downloaded. Requests
are made on a thread of their own, which reports through the signals.
"""

    releases_changed = QtCore.pyqtSignal()
    """A release was downloaded or deleted"""
    environment_changed = QtCore.pyqtSignal()
    """The environment variables were edited from here"""

    _progressed = QtCore.pyqtSignal(str, object, object)
    _returned = QtCore.pyqtSignal(object, object, object)
    """What to call with the result, the result, and the error"""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.logger = LOGGER.getChild("GUI").getChild(type(self).__name__)
        self.setWindowTitle("SNOMED CT releases")
        self.setWindowModality(QtCore.Qt.WindowModality.WindowModal)
        self.resize(620, 480)

        self.available: list[AvailableRelease] = []
        self.provider: Provider | None = None
        self._listing = 0
        """Which of the requests for a list is the awaited one"""
        self._download: threading.Thread | None = None
        self._cancel = threading.Event()
        # Selected once it is listed
        self._wanted: str | None = None
        # What OHDSI Athena has, once asked
        self._athena: AthenaVersion | None = None

        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(heading("SNOMED CT releases", 1.15))
        layout.addWidget(
            hint(
                "International Edition releases that Bouzyges downloads and "
                "keeps. Downloading needs UMLS_API_KEY for NLM, or "
                "MLDS_USERNAME and MLDS_PASSWORD for MLDS."
            )
        )

        self.source = QtWidgets.QComboBox()
        # NLM first, and so chosen at the start
        for name in ("nlm", "mlds"):
            self.source.addItem(PROVIDERS[name].title, name)
        self.source.currentIndexChanged.connect(lambda: self.refresh())
        self.refresh_button = QtWidgets.QPushButton("Refresh")
        set_icon(self.refresh_button, QtGui.QIcon.ThemeIcon.ViewRefresh)
        self.refresh_button.clicked.connect(lambda: self.refresh())
        self.environment_button = QtWidgets.QPushButton("Credentials")
        self.environment_button.setToolTip("Edit environment variables")
        self.environment_button.clicked.connect(self.edit_environment)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Source"))
        row.addWidget(self.source)
        row.addWidget(self.refresh_button)
        row.addStretch()
        row.addWidget(self.environment_button)
        layout.addLayout(row)

        self.table = QtWidgets.QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.table.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.SingleSelection
        )
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.ResizeMode.Stretch
        )
        self.table.itemSelectionChanged.connect(self._update_buttons)
        layout.addWidget(self.table, 1)

        self.athena_button = QtWidgets.QPushButton(
            "What OHDSI Athena has today?"
        )
        self.athena_button.setToolTip(
            "Ask athena.ohdsi.org for its vocabulary release, and GitHub for "
            "the SNOMED CT date in the notes of that release"
        )
        self.athena_button.setAutoDefault(False)
        self.athena_button.clicked.connect(self.ask_athena)
        self.athena_text = hint()
        self.athena_text.hide()
        layout.addWidget(
            self.athena_button, 0, QtCore.Qt.AlignmentFlag.AlignLeft
        )
        layout.addWidget(self.athena_text)

        self.status = hint()
        layout.addWidget(self.status)
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.hide()
        layout.addWidget(self.progress_bar)

        self.download_button = QtWidgets.QPushButton("Download")
        set_icon(self.download_button, QtGui.QIcon.ThemeIcon.DocumentSave)
        self.download_button.clicked.connect(self.download_selected)
        self.cancel_button = QtWidgets.QPushButton("Cancel download")
        self.cancel_button.clicked.connect(self.cancel)
        self.delete_button = QtWidgets.QPushButton("Delete")
        set_icon(self.delete_button, QtGui.QIcon.ThemeIcon.EditDelete)
        self.delete_button.clicked.connect(self.delete_selected)
        self.close_button = QtWidgets.QPushButton("Close")
        self.close_button.clicked.connect(self.reject)
        buttons = QtWidgets.QHBoxLayout()
        buttons.addWidget(self.download_button)
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.delete_button)
        buttons.addStretch()
        buttons.addWidget(self.close_button)
        layout.addLayout(buttons)

        self._progressed.connect(self._show_progress)
        self._returned.connect(lambda then, result, error: then(result, error))
        self._fill()

    @property
    def downloading(self) -> bool:
        return self._download is not None

    def show_releases(self, wanted: str | None = None) -> None:
        """Open the window, on the release `wanted` if given."""
        self._wanted = wanted
        self.open()
        if self.downloading:
            self._fill()
        else:
            self.status.clear()
            self.refresh()

    def _in_background(
        self, work: Callable[[], object], then: Callable
    ) -> threading.Thread:
        """Call `then` with what `work` returns or raises, on this thread."""

        def run() -> None:
            result, error = None, None
            try:
                result = work()
            except Exception as e:
                error = e
            try:
                self._returned.emit(then, result, error)
            except RuntimeError:
                pass  # The window is gone

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return thread

    def _describe(self, error: Exception) -> str:
        message = redact(str(error))
        if not isinstance(error, ReleaseError):
            message = f"{type(error).__name__}: {message}"
        self.logger.error(message)
        return message

    ## Listing
    def refresh(self) -> None:
        """Read the cache, and ask the source what it has."""
        self._listing += 1
        number = self._listing
        provider = self.provider = provider_for(self.source.currentData())
        self.available = []
        self._fill()
        self.status.setText(f"Asking {provider.title} for its releases...")

        def listed(result, error) -> None:
            if number != self._listing or self.downloading:
                return
            if error is None:
                self.available = result
                self.status.clear()
            else:
                self.status.setText(self._describe(error))
            self._fill()

        self._in_background(provider.list_releases, listed)

    def _fill(self) -> None:
        """A row for every release that is downloaded or can be."""
        selected = self._wanted or self.selected()
        downloaded = {r.release: r for r in releases.cached()}
        available = {a.release for a in self.available}
        listed = sorted(downloaded.keys() | available, reverse=True)
        self.table.setRowCount(len(listed))
        for row, release in enumerate(listed):
            entry = downloaded.get(release)
            texts = (
                iso_date(release),
                format_size(entry.size) if entry else "",
            )
            for column, text in enumerate(texts):
                item = QtWidgets.QTableWidgetItem(text)
                item.setData(QtCore.Qt.ItemDataRole.UserRole, release)
                self.table.setItem(row, column, item)
        self._show_athena(listed)
        if selected in listed:
            self.table.selectRow(listed.index(selected))
            if selected == self._wanted:
                self._wanted = None
        elif listed and not self._wanted:
            self.table.selectRow(0)
        self._update_buttons()

    def selected(self) -> str | None:
        items = self.table.selectedItems()
        return items[0].data(QtCore.Qt.ItemDataRole.UserRole) if items else None

    def _update_buttons(self) -> None:
        release = self.selected()
        downloaded = release in {r.release for r in releases.cached()}
        idle = not self.downloading
        offered = release in {a.release for a in self.available}
        self.download_button.setEnabled(idle and offered and not downloaded)
        self.delete_button.setEnabled(idle and downloaded)
        self.cancel_button.setVisible(not idle)
        for widget in (
            self.source,
            self.refresh_button,
            self.environment_button,
        ):
            widget.setEnabled(idle)

    ## Athena
    def ask_athena(self) -> None:
        self._athena = None
        self._fill()
        self.athena_button.setEnabled(False)
        self.athena_text.setText("Asking OHDSI Athena...")
        self.athena_text.show()

        def answered(result, error) -> None:
            self.athena_button.setEnabled(True)
            if error is not None:
                self.athena_text.setText(
                    "SNOMED CT International version unknown. "
                    + self._describe(error)
                )
                return
            self._athena = result
            self._fill()
            if item := self._athena_item():
                # Selected too, for "Download" not to act on a row out of sight
                self.table.selectRow(item.row())
                self.table.scrollToItem(
                    item,
                    QtWidgets.QAbstractItemView.ScrollHint.PositionAtCenter,
                )

        def asking_github(vocabulary_release: str) -> None:
            text = (
                f"OHDSI Athena has vocabulary release {vocabulary_release}. "
                "Asking GitHub for the SNOMED CT date in its release notes..."
            )
            # From the thread that asks, and queued ahead of the answer
            self._returned.emit(
                lambda *_: self.athena_text.setText(text), None, None
            )

        self._in_background(
            lambda: snomed_version(asking_github=asking_github), answered
        )

    def _athena_item(self) -> QtWidgets.QTableWidgetItem | None:
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            release = item.data(QtCore.Qt.ItemDataRole.UserRole)
            if self._athena and release == self._athena.release:
                return item
        return None

    def _show_athena(self, listed: list[str]) -> None:
        """Mark the release of Athena in the table, and say what it is."""
        athena = self._athena
        if athena is None:
            return
        absent = (
            "" if athena.release in listed else " That date is not in the list."
        )
        earlier = (
            ""
            if athena.noted_in == athena.vocabulary_release
            else f" for {athena.noted_in}, the last to change SNOMED CT"
        )
        self.athena_text.setText(
            f"OHDSI Athena has vocabulary release {athena.vocabulary_release}, "
            "with SNOMED CT International "
            f"{iso_date(athena.release)}. The date is from the OHDSI release "
            f"notes on GitHub{earlier}.{absent}"
        )
        if athena.release not in listed:
            return
        row = listed.index(athena.release)
        for column in range(self.table.columnCount()):
            item = self.table.item(row, column)
            item.setBackground(QtGui.QColor(ATHENA_COLOR))
            item.setForeground(QtGui.QColor("black"))

    ## Downloading
    def download_selected(self) -> None:
        release = self.selected()
        if release is None or self.downloading:
            return
        provider = self.provider
        try:
            provider.require_credentials()
        except ReleaseError as e:
            self.status.setText(str(e))
            return

        self._cancel = cancel = threading.Event()
        shown: list = [None]

        def report(stage: str, done: int, total: int) -> None:
            if cancel.is_set():
                raise _Cancelled
            percent = done * 100 // total if total else done // 1024**2
            if shown[0] != (stage, percent):
                shown[0] = (stage, percent)
                self._progressed.emit(stage, done, total)

        def finished(result, error) -> None:
            self._download = None
            self.progress_bar.hide()
            date = iso_date(release)
            if error is None:
                self.status.setText(f"Release {date} is downloaded.")
            elif isinstance(error, _Cancelled):
                self.status.setText(
                    f"Download of {date} stopped. Nothing was kept."
                )
            else:
                self.status.setText(self._describe(error))
            self._fill()
            if error is None:
                self.releases_changed.emit()

        self.status.setText(f"Downloading release {iso_date(release)}...")
        self.progress_bar.setRange(0, 0)
        self.progress_bar.show()
        self._download = self._in_background(
            lambda: download(provider, release, report), finished
        )
        self._update_buttons()

    def _show_progress(self, stage: str, done: int, total: int) -> None:
        if not self.downloading:
            return
        # Per mille: a bar counts in 32 bits, and a release is near that
        self.progress_bar.setRange(0, 1000 if total else 0)
        self.progress_bar.setValue(
            min(done * 1000 // total, 1000) if total else 0
        )
        of = f" of {format_size(total)}" if total else ""
        self.status.setText(f"{stage}: {format_size(done)}{of}")

    def cancel(self) -> None:
        self._cancel.set()

    def stop(self) -> None:
        """Stop a download and wait for it to remove what it has written."""
        self.cancel()
        if self._download is not None:
            self._download.join(STOP_TIMEOUT)

    ## Deleting
    def delete_selected(self) -> None:
        release = self.selected()
        if release is None:
            return
        buttons = QtWidgets.QMessageBox.StandardButton
        answer = QtWidgets.QMessageBox.question(
            self,
            "Delete release?",
            f"Delete SNOMED CT release {iso_date(release)} from this computer?",
            buttons.Yes | buttons.No,
            buttons.No,
        )
        if answer != buttons.Yes:
            return
        try:
            releases.delete(release)
        except ReleaseError as e:
            self.status.setText(self._describe(e))
        else:
            self.status.setText(f"Release {iso_date(release)} is deleted.")
        self._fill()
        self.releases_changed.emit()

    def edit_environment(self) -> None:
        if EnvironmentDialog(self).exec():
            self.environment_changed.emit()
            self.refresh()

    def reject(self) -> None:
        if self.downloading:
            buttons = QtWidgets.QMessageBox.StandardButton
            answer = QtWidgets.QMessageBox.question(
                self,
                "Stop the download?",
                "Closing stops the download, and nothing of it is kept.",
                buttons.Yes | buttons.No,
                buttons.No,
            )
            if answer != buttons.Yes:
                return
            self.stop()
        super().reject()
