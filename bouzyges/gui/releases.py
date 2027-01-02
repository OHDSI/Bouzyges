"""\
The window that lists, downloads and deletes SNOMED CT releases. Nothing else
in the window downloads one.
"""

import asyncio

import qasync
from PyQt6 import QtCore, QtGui, QtWidgets

from bouzyges import snomedctl
from bouzyges.parameters import PARAMS
from bouzyges.snomedctl import (
    ReleaseError,
    ReleaseNotAvailable,
    format_size,
    iso_date,
)
from bouzyges.snomedctl.providers import (
    PROVIDERS,
    AvailableRelease,
    Provider,
    download,
    error_message,
    provider_for,
)
from bouzyges.utils.logger import LOGGER

from .athena import AthenaLookup
from .environment import EnvironmentDialog
from .widgets import heading, hint, set_icon

COLUMNS = ("Release", "Downloaded")
# Behind the row of the release that Athena has, in light and dark themes
ATHENA_COLOR = "#ffe08a"
# How long closing waits for a download to stop
STOP_TIMEOUT = 10.0
# What downloading needs, and all that "Credentials" edits
CREDENTIAL_VARIABLES = ("MLDS_USERNAME", "MLDS_PASSWORD", "UMLS_API_KEY")


def missing_release() -> ReleaseNotAvailable | None:
    """Why a run with these settings can not start: no release is there."""
    snomed = PARAMS.snomed
    if snomed.api_schema == "rf2" and snomed.rf2.filepath is None:
        try:
            snomed.rf2.snapshot()
        except ReleaseNotAvailable as e:
            return e
    return None


class ReleaseManager(QtWidgets.QDialog):
    """\
The releases kept on this computer and those that can be downloaded. The work is
done by `bouzyges.snomedctl`, on the event loop of the window.
"""

    releases_changed = QtCore.pyqtSignal()
    """A release was downloaded or deleted"""
    environment_changed = QtCore.pyqtSignal()
    """The environment variables were edited from here"""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.logger = LOGGER.getChild("GUI").getChild(type(self).__name__)
        self.setWindowTitle("SNOMED CT releases")
        self.setWindowModality(QtCore.Qt.WindowModality.WindowModal)
        self.resize(620, 480)

        self.available: list[AvailableRelease] = []
        self.provider: Provider | None = None
        self._listing: asyncio.Task | None = None
        """The request for a list that is awaited"""
        self._download: asyncio.Task | None = None
        # Selected once it is listed
        self._wanted: str | None = None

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

        self.athena = AthenaLookup("What OHDSI Athena has today?", self.logger)
        self.athena.asked.connect(self._fill)
        self.athena.found.connect(self._select_athena)
        layout.addWidget(self.athena)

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

    ## Listing
    @qasync.asyncSlot()
    async def refresh(self) -> None:
        """Read the cache, and ask the source what it has."""
        if self._listing is not None:
            self._listing.cancel()
        provider = self.provider = provider_for(self.source.currentData())
        job = self._listing = asyncio.ensure_future(provider.list_releases())
        self.available = []
        self._fill()
        self.status.setText(f"Asking {provider.title} for its releases...")
        available, message = [], ""
        try:
            available = await job
        except asyncio.CancelledError:
            # Not ours to swallow if the whole program is stopping
            if asyncio.current_task().cancelling():
                raise
            return
        except Exception as e:
            message = self._log(e)
        # Superseded by a later request, or by a download
        if job is not self._listing or self.downloading:
            return
        self.available = available
        self.status.setText(message)
        self._fill()

    def _log(self, error: Exception) -> str:
        message = error_message(error)
        self.logger.error(message)
        return message

    def _fill(self) -> None:
        """A row for every release that is downloaded or can be."""
        selected = self._wanted or self.selected()
        downloaded = {r.release: r for r in snomedctl.cached()}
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
        downloaded = release in {r.release for r in snomedctl.cached()}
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
    def _athena_item(self) -> QtWidgets.QTableWidgetItem | None:
        version = self.athena.version
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            release = item.data(QtCore.Qt.ItemDataRole.UserRole)
            if version and release == version.release:
                return item
        return None

    def _select_athena(self) -> None:
        self._fill()
        if item := self._athena_item():
            # Selected too, for "Download" not to act on a row out of sight
            self.table.selectRow(item.row())
            self.table.scrollToItem(
                item, QtWidgets.QAbstractItemView.ScrollHint.PositionAtCenter
            )

    def _show_athena(self, listed: list[str]) -> None:
        """Mark the release of Athena in the table, and say what it is."""
        version = self.athena.version
        if version is None:
            return
        if version.release not in listed:
            self.athena.say(" That date is not in the list.")
            return
        self.athena.say()
        row = listed.index(version.release)
        for column in range(self.table.columnCount()):
            item = self.table.item(row, column)
            item.setBackground(QtGui.QColor(ATHENA_COLOR))
            item.setForeground(QtGui.QColor("black"))

    ## Downloading
    @qasync.asyncSlot()
    async def download_selected(self) -> None:
        release = self.selected()
        if release is None or self.downloading:
            return
        provider = self.provider
        try:
            provider.require_credentials()
        except ReleaseError as e:
            self.status.setText(str(e))
            return

        shown: list = [None]

        def report(stage: str, done: int, total: int) -> None:
            # What the thread that extracts reports may arrive late
            if job.done() or job.cancelling():
                return
            percent = done * 100 // total if total else done // 1024**2
            if shown[0] != (stage, percent):
                shown[0] = (stage, percent)
                self._show_progress(stage, done, total)

        job = self._download = asyncio.ensure_future(
            download(provider, release, report)
        )
        date = iso_date(release)
        self.status.setText(f"Downloading release {date}...")
        self.progress_bar.setRange(0, 0)
        self.progress_bar.show()
        self._update_buttons()
        downloaded = False
        try:
            await job
        except asyncio.CancelledError:
            # Not ours to swallow if the whole program is stopping
            if asyncio.current_task().cancelling():
                raise
            message = f"Download of {date} stopped. Nothing was kept."
        except Exception as e:
            message = self._log(e)
        else:
            downloaded = True
            message = f"Release {date} is downloaded."
        self._download = None
        self.progress_bar.hide()
        self.status.setText(message)
        self._fill()
        if downloaded:
            self.releases_changed.emit()

    def _show_progress(self, stage: str, done: int, total: int) -> None:
        # Per mille: a bar counts in 32 bits, and a release is near that
        self.progress_bar.setRange(0, 1000 if total else 0)
        self.progress_bar.setValue(
            min(done * 1000 // total, 1000) if total else 0
        )
        of = f" of {format_size(total)}" if total else ""
        self.status.setText(f"{stage}: {format_size(done)}{of}")

    def cancel(self) -> None:
        """Stop the download. It removes what it has written as it ends."""
        if self._download is not None:
            self._download.cancel()

    def stop(self) -> None:
        """Abandon whatever is under way, as the window is going."""
        self.cancel()
        if self._listing is not None:
            self._listing.cancel()
        self.athena.cancel()

    async def finish(self) -> None:
        """Stop, and wait until a download has removed what it has written."""
        jobs = [self._download, self._listing, self.athena.cancel()]
        self.stop()
        if jobs := [job for job in jobs if job is not None]:
            await asyncio.wait(jobs, timeout=STOP_TIMEOUT)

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
            snomedctl.delete(release)
        except ReleaseError as e:
            self.status.setText(self._log(e))
        else:
            self.status.setText(f"Release {iso_date(release)} is deleted.")
        self._fill()
        self.releases_changed.emit()

    def edit_environment(self) -> None:
        if EnvironmentDialog(self, CREDENTIAL_VARIABLES).exec():
            self.environment_changed.emit()
            self.refresh()

    def reject(self) -> None:
        # Nothing to ask about a download that is stopping already
        if self.downloading and not self._download.cancelling():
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
