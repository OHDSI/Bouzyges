"""Step: where SNOMED CT comes from."""

import os
from pathlib import Path

from PyQt6 import QtCore, QtWidgets

from bouzyges import snomedctl
from bouzyges.parameters import PARAMS, repeated_message, repeated_sctids
from bouzyges.parameters.defaults import (
    DEFAULT_ENTRY_DOMAINS,
    DEFAULT_SNOMED_URLS,
)
from bouzyges.parameters.endpoints import ENDPOINTS
from bouzyges.utils.constants import AVAILABLE_SNOMED_SCHEMAS, rf2_files
from bouzyges.utils.types import Url

from ..athena import AthenaLookup
from ..connection import (
    ConnectionTest,
    look_up_entry_domains,
    ping_snomed,
    snomed_timeout,
)
from ..entry_domains import EntryDomains
from ..widgets import EndpointField, PathEdit, hint, url_problem
from .base import Problem, StepPage


SOURCE_NAMES = {
    schema: "RF2 files (recommended)" if schema == "rf2" else f"{name} API"
    for schema, name in AVAILABLE_SNOMED_SCHEMAS.items()
}
# Where the controls of a choice start, right of its button
INDENT = 24


def snapshot_problem(path: str) -> str | None:
    """Why `path` can not be read as a Snapshot directory, by its file names."""
    if not path.strip():
        return "Select the RF2 Snapshot directory."
    folder = Path(os.path.expanduser(path.strip()))
    if not folder.is_dir():
        return f"{path} is not a directory."
    for pattern in rf2_files.ALL:
        if len(list(folder.glob(pattern))) != 1:
            return (
                f"{path} is not a complete Snapshot directory: it needs "
                f"exactly one file {pattern}"
            )
    return None


def _indented(*widgets: QtWidgets.QWidget) -> QtWidgets.QWidget:
    """The controls that belong to the choice above them."""
    box = QtWidgets.QWidget()
    layout = QtWidgets.QVBoxLayout(box)
    layout.setContentsMargins(INDENT, 0, 0, 0)
    layout.setSpacing(4)
    for widget in widgets:
        layout.addWidget(widget)
    return box


SETUP_URL = "https://ohdsi.github.io/Bouzyges/guide/snomed/"


class SnomedPage(StepPage):
    resets = ("snomed",)
    title = "SNOMED CT source"
    intro = (
        "Bouzyges reads SNOMED CT from the RF2 files of a release, which it "
        "can download for you. A terminology server works too."
    )

    releases_requested = QtCore.pyqtSignal(object)
    """The release to open the window of releases on, if any"""

    def __init__(self) -> None:
        super().__init__()
        self.intro_label.setText(
            f'{self.intro}<br><a href="{SETUP_URL}">'
            "How do I set up a SNOMED CT source?</a>"
        )
        # Qt guesses by the first line only, which has no tags
        self.intro_label.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.intro_label.setOpenExternalLinks(True)

        self.schema_options = QtWidgets.QComboBox()
        self.schema_options.addItems(SOURCE_NAMES.values())
        self.add_field("Source", self.schema_options)

        # For "rf2": one of two, each with its controls under it
        self.downloaded_radio = QtWidgets.QRadioButton("A downloaded release")
        self.downloaded_radio.setChecked(True)
        self.folder_radio = QtWidgets.QRadioButton("My own RF2 Snapshot folder")
        self.release_options = QtWidgets.QComboBox()
        self.manage_button = QtWidgets.QPushButton("Manage releases")
        self.manage_button.clicked.connect(
            lambda: self.releases_requested.emit(None)
        )
        release_row = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(release_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.release_options, 1)
        row.addWidget(self.manage_button)
        self.no_release_hint = hint(
            "None is downloaded yet. Press Manage releases to get one."
        )

        self.athena = AthenaLookup("Match OHDSI Athena", self.logger)
        self.athena.asked.connect(self._show_match)
        self.athena.found.connect(self._choose_match)
        self.download_match_button = QtWidgets.QPushButton("Download it...")
        self.download_match_button.clicked.connect(self._download_match)
        # The release to choose once the window of releases closes
        self._awaited: str | None = None
        match = QtWidgets.QWidget()
        match_column = QtWidgets.QVBoxLayout(match)
        match_column.setContentsMargins(0, 0, 0, 0)
        match_column.setSpacing(4)
        match_column.addWidget(self.athena)
        match_column.addWidget(
            self.download_match_button, 0, QtCore.Qt.AlignmentFlag.AlignLeft
        )
        self.download_match_button.hide()

        self.folder_field = PathEdit(
            self._choose_snapshot, "/path/to/SnomedCT_..._.../Snapshot"
        )
        self.folder_input = self.folder_field.edit
        folder_hint = hint(
            "Any RF2 release will do, such as a national one, but results "
            "may vary: only the International Edition is supported."
        )

        release_choice = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(release_choice)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(6)
        column.addWidget(self.downloaded_radio)
        column.addWidget(_indented(release_row, self.no_release_hint, match))
        column.addWidget(self.folder_radio)
        column.addWidget(_indented(self.folder_field, folder_hint))
        self.release_box = self.add_field("SNOMED CT release", release_choice)

        self.url_field = EndpointField()
        self.url_row = self.url_field.row
        self.url_input = self.url_field.edit
        self.url_box = self.add_field("Endpoint", self.url_field)
        self.url_label = self.url_box.label

        self.connection = ConnectionTest(ping_snomed, snomed_timeout)
        self.body.addWidget(self.connection)
        self.changed.connect(self.connection.reset)

        self.entry_domains = EntryDomains(look_up_entry_domains, snomed_timeout)
        self.entry_domains_box = self.add_field(
            "Entry domains", self.entry_domains
        )
        # Above the fields it is about, right under the label
        self.entry_domains_box.layout().insertWidget(
            1, hint("SCTID of concepts to start hierarchy exploration from.")
        )
        self.changed.connect(self.entry_domains.reset)

        self.load()
        self.on(self.schema_options.currentIndexChanged, self.schema_changed)
        self.on(self.url_input.textChanged, self.url_changed)
        self.on(self.release_options.currentIndexChanged, self.release_chosen)
        self.on(self.folder_input.textChanged, self.folder_changed)
        self.on(self.folder_radio.toggled, self.folder_chosen)
        self.on(self.entry_domains.edited, self.entry_domains_changed)

    def _choose_snapshot(self) -> str:
        return QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select the RF2 Snapshot directory"
        )

    def _load(self) -> None:
        self.athena.clear()
        self._awaited = None
        self.schema_options.setCurrentIndex(
            list(AVAILABLE_SNOMED_SCHEMAS).index(PARAMS.snomed.api_schema)
        )
        self._show_source_fields()
        self.url_input.setText(PARAMS.snomed.url)
        self.folder_input.setText(PARAMS.snomed.rf2.filepath or "")
        self.show_releases()
        self.entry_domains.set_values(PARAMS.snomed.entry_domain_sctid)

    def entry_domains_changed(self) -> None:
        PARAMS.snomed.entry_domain_sctid = self.entry_domains.values()
        self.logger.debug(
            f"Entry domains changed to: {PARAMS.snomed.entry_domain_sctid}"
        )

    def _show_source_fields(self) -> None:
        """Show the fields of the chosen source: "rf2" reads files."""
        schema = PARAMS.snomed.api_schema
        self.url_field.set_endpoint(ENDPOINTS.get(schema))
        self.url_row.button.setVisible(False)
        files = schema == "rf2"
        self.url_box.setVisible(not files)
        self.release_box.setVisible(files)
        # A server is tested by reaching it. Files are looked at as they are
        # chosen, and loaded when a run or "Verify" needs them
        self.connection.setVisible(not files)

    def _enable_release_controls(self) -> None:
        own = self.folder_radio.isChecked()
        self.release_options.setEnabled(not own)
        self.athena.setEnabled(not own)
        self.download_match_button.setEnabled(not own)
        self.folder_field.setEnabled(own)

    def show_releases(self) -> None:
        """List the downloaded releases, and the choice of PARAMS."""
        rf2 = PARAMS.snomed.rf2
        downloaded = [r.release for r in snomedctl.cached()]
        newest = snomedctl.iso_date(downloaded[0]) if downloaded else "none yet"
        choices = [(f"Newest downloaded ({newest})", None)]
        choices += [(snomedctl.iso_date(r), int(r)) for r in downloaded]
        own = rf2.filepath is not None
        # With a folder in use, the list keeps what it showed
        current = self.release_options.currentData() if own else rf2.release
        if current is not None and str(current) not in downloaded:
            if current == rf2.release:
                date = snomedctl.iso_date(str(current))
                choices.append((f"{date} (not downloaded)", current))
            else:
                current = None

        # Filled here, not chosen by the user
        blocked = self.release_options.blockSignals(True)
        self.release_options.clear()
        for name, value in choices:
            self.release_options.addItem(name, value)
        self.release_options.setCurrentIndex(
            [value for _, value in choices].index(current)
        )
        self.release_options.blockSignals(blocked)

        blocked = self.folder_radio.blockSignals(True)
        (self.folder_radio if own else self.downloaded_radio).setChecked(True)
        self.folder_radio.blockSignals(blocked)
        self.no_release_hint.setVisible(not downloaded)
        self._enable_release_controls()
        self._show_match()

    def release_chosen(self, index: int) -> None:
        rf2 = PARAMS.snomed.rf2
        rf2.release = self.release_options.itemData(index)
        rf2.filepath = None
        self.logger.debug(f"RF2 release changed to: {rf2}")
        self._show_match()

    def _show_match(self) -> None:
        """Say how the release of Athena stands with the choice made."""
        version = self.athena.version
        missing = version is not None and version.release not in {
            r.release for r in snomedctl.cached()
        }
        self.download_match_button.setVisible(missing)
        if version is None:
            return
        chosen = self.release_options.currentData()
        if missing:
            self.athena.say(" It is not downloaded.")
        elif not self.folder_radio.isChecked() and chosen == int(
            version.release
        ):
            self.athena.say(" It is downloaded, and chosen for the run.")
        else:
            self.athena.say(" It is downloaded.")

    def _choose_match(self) -> None:
        """Choose the release of Athena if it is there, else offer it."""
        version = self.athena.version
        if version is not None and not self.folder_radio.isChecked():
            index = self.release_options.findData(int(version.release))
            # Listed without being downloaded if the config names it
            if index >= 0 and version.release in {
                r.release for r in snomedctl.cached()
            }:
                self.release_options.setCurrentIndex(index)
        self._show_match()

    def _download_match(self) -> None:
        if version := self.athena.version:
            self._awaited = version.release
            self.releases_requested.emit(version.release)

    def releases_closed(self) -> None:
        """The window of releases was closed."""
        awaited, self._awaited = self._awaited, None
        version = self.athena.version
        if version is not None and version.release == awaited:
            self._choose_match()

    def folder_chosen(self, own: bool) -> None:
        rf2 = PARAMS.snomed.rf2
        if own:
            rf2.release, rf2.filepath = None, self.folder_input.text()
        else:
            rf2.release = self.release_options.currentData()
            rf2.filepath = None
        self._enable_release_controls()
        self.logger.debug(f"RF2 release changed to: {rf2}")

    def folder_changed(self, text: str) -> None:
        if PARAMS.snomed.rf2.filepath is not None:
            PARAMS.snomed.rf2.filepath = text
            self.logger.debug(f"RF2 directory changed to: {text}")

    def url_changed(self, text: str) -> None:
        if text:
            PARAMS.snomed.url = Url(text)
        else:
            PARAMS.snomed.use_default_url()
        self.logger.debug(
            f"SNOMED CT server URL changed to: {PARAMS.snomed.url}"
        )

    def schema_changed(self, index: int) -> None:
        schema = list(AVAILABLE_SNOMED_SCHEMAS)[index]
        PARAMS.snomed.api_schema = schema
        self.logger.debug(f"SNOMED CT schema changed to: {schema}")
        self._show_source_fields()
        # Files have no address. What was typed for a server stays in the
        # hidden field, for when one is chosen again
        if schema == "rf2":
            PARAMS.snomed.use_default_url()
            return
        # The field is filled with the new default only if it is empty or still
        # holds another schema's default; a user-typed URL is never overwritten.
        current = self.url_input.text()
        if not current or current in DEFAULT_SNOMED_URLS.values():
            # Filled in here, not typed by the user
            PARAMS.snomed.use_default_url()
            self._loading = True
            self.url_input.setText(PARAMS.snomed.url)
            self._loading = False
        else:
            PARAMS.snomed.url = Url(current)

    def check(self) -> list[Problem]:
        return self._check_url() + self._check_entry_domains()

    def _check_entry_domains(self) -> list[Problem]:
        if self.entry_domains.has_blank():
            message = "Fill in or remove the empty SCTID field."
            return [(self.entry_domains_box, message)]
        if repeated := repeated_sctids(self.entry_domains.values()):
            message = f"{repeated_message(repeated)}."
            return [(self.entry_domains_box, message)]
        return []

    def _check_url(self) -> list[Problem]:
        if PARAMS.snomed.api_schema == "rf2":
            path = PARAMS.snomed.rf2.filepath
            # A release that is not downloaded is offered when a run is asked
            if path is not None and (message := snapshot_problem(path)):
                return [(self.release_box, message)]
            return []
        elif message := url_problem(PARAMS.snomed.url.strip()):
            return [(self.url_box, message)]
        return []

    def show_problems(self, problems: list[Problem]) -> None:
        super().show_problems(problems)
        self.url_field.refresh()

    def reset(self) -> None:
        self.connection.reset()
        self.entry_domains.reset()

    def _describe_release(self) -> str:
        rf2 = PARAMS.snomed.rf2
        if rf2.filepath is not None:
            return rf2.filepath
        downloaded = [r.release for r in snomedctl.cached()]
        if rf2.release is None:
            if not downloaded:
                return "newest downloaded release (none yet)"
            newest = snomedctl.iso_date(downloaded[0])
            return f"newest downloaded release ({newest})"
        date = snomedctl.iso_date(str(rf2.release))
        missing = "" if str(rf2.release) in downloaded else " (not downloaded)"
        return f"release {date}{missing}"

    def summary(self) -> str:
        schema = SOURCE_NAMES[PARAMS.snomed.api_schema]
        where = PARAMS.snomed.url
        if PARAMS.snomed.api_schema == "rf2":
            where = self._describe_release()
        endpoint = ENDPOINTS.get(PARAMS.snomed.api_schema)
        if endpoint and endpoint.override():
            where = endpoint.describe(where)
        summary = f"{schema}: {where}"
        if sorted(PARAMS.snomed.entry_domain_sctid) != DEFAULT_ENTRY_DOMAINS:
            listed = ", ".join(map(str, PARAMS.snomed.entry_domain_sctid))
            summary += f", from {listed}"
        return summary
