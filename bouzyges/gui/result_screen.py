"""\
The screen of the results of a run that is over: its terms, figures about how
they were decided, and the export of the results. It shows the run that the run
screen has read.
"""

import asyncio
import concurrent.futures
import itertools
import os

from PyQt6 import QtCore, QtGui, QtWidgets

from bouzyges.export import Export, Statistics, export, statistics
from bouzyges.file_io import FileWriter
from bouzyges.history import (
    HISTORY_FILE,
    reject_terms,
)
from bouzyges.parameters import OutputParameters
from bouzyges.utils.logger import LOGGER

from .pages.output import FORMAT_NAMES
from .run_screen import ConfigDialog, RunScreen
from .widgets import CsvOptionsWidget, heading, hint, set_icon

PREVIEW_LINES = 200
USAGE_COLUMNS = (
    "Model",
    "Question",
    "Requests",
    "Cache hits",
    "Input tokens",
    "Output tokens",
)
SHARE_COLUMNS = ("Question", "Rules", "System One", "LLM")
TOKEN_WARNING = (
    "Counted over every attempt that the history still has. Re-runs add to "
    "them, and rejecting a term drops what it had taken."
)


def _table(columns: tuple) -> QtWidgets.QTableWidget:
    table = QtWidgets.QTableWidget(0, len(columns))
    table.setHorizontalHeaderLabels(columns)
    table.setEditTriggers(
        QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers
    )
    table.verticalHeader().hide()
    table.horizontalHeader().setSectionResizeMode(
        QtWidgets.QHeaderView.ResizeMode.ResizeToContents
    )
    return table


def _fill(table: QtWidgets.QTableWidget, rows: list[tuple]) -> None:
    table.setRowCount(len(rows))
    for row, values in enumerate(rows):
        for column, value in enumerate(values):
            table.setItem(row, column, QtWidgets.QTableWidgetItem(str(value)))


def _align_tabs(view: QtWidgets.QPlainTextEdit, lines: list[str]) -> None:
    """\
Put a tab stop after the widest cell of each column, so that tab-separated
columns line up. The text stays as it is saved.
"""
    metrics = QtGui.QFontMetricsF(view.font())
    widths: list[float] = []
    for line in lines:
        # What follows the last tab needs no stop
        for column, cell in enumerate(line.split("\t")[:-1]):
            if column == len(widths):
                widths.append(0)
            widths[column] = max(
                widths[column], metrics.horizontalAdvance(cell)
            )
    gap = metrics.horizontalAdvance("  ")
    document = view.document()
    option = document.defaultTextOption()
    option.setTabArray(list(itertools.accumulate(w + gap for w in widths)))
    document.setDefaultTextOption(option)


class ResultScreen(QtWidgets.QWidget):
    retry_requested = QtCore.pyqtSignal(str)
    """The failed terms of the run in this directory are to be run again"""
    start_requested = QtCore.pyqtSignal()

    def __init__(self, run: RunScreen) -> None:
        super().__init__()
        self.logger = LOGGER.getChild("GUI").getChild(type(self).__name__)
        self.run = run
        self.csv = OutputParameters()
        self._export = Export(None, None)
        self._build()
        run.table.itemSelectionChanged.connect(self._gate_reject)

    def _build(self) -> None:
        self.title = heading("Results")
        self.overview = hint()

        def button(text, icon, slot) -> QtWidgets.QPushButton:
            item = QtWidgets.QPushButton(text)
            set_icon(item, icon)
            item.clicked.connect(lambda: slot())
            return item

        icons = QtGui.QIcon.ThemeIcon
        self.retry_button = button(
            "Retry failures", icons.ViewRefresh, self.retry
        )
        self.config_button = button(
            "Review configuration",
            icons.DocumentProperties,
            self.review_configuration,
        )
        self.home_button = button(
            "Home", icons.GoHome, self.start_requested.emit
        )
        self.buttons = QtWidgets.QHBoxLayout()
        self.buttons.addWidget(self.retry_button)
        self.buttons.addWidget(self.config_button)
        self.buttons.addStretch()
        self.buttons.addWidget(self.home_button)

        self.reject_button = button(
            "Reject selected results", icons.EditDelete, self.reject
        )
        terms = QtWidgets.QWidget()
        self._terms_layout = QtWidgets.QVBoxLayout(terms)
        self._terms_layout.addWidget(
            self.reject_button, 0, QtCore.Qt.AlignmentFlag.AlignLeft
        )

        self.usage = _table(USAGE_COLUMNS)
        self.shares = _table(SHARE_COLUMNS)
        self.disagreement = QtWidgets.QLabel()
        figures = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(figures)
        column.addWidget(QtWidgets.QLabel("Requests and tokens <b>*</b>"))
        column.addWidget(self.usage)
        column.addWidget(hint(f"* {TOKEN_WARNING}"))
        column.addWidget(QtWidgets.QLabel("Who decided, by question"))
        column.addWidget(self.shares)
        column.addWidget(self.disagreement)

        self.format_options = QtWidgets.QComboBox()
        for format in FileWriter.get_formats():
            self.format_options.addItem(FORMAT_NAMES[format], format)
        self.format_options.currentIndexChanged.connect(self.show_preview)
        self.csv_options = CsvOptionsWidget(lambda: self.csv, "Export")
        self.csv_options.changed.connect(self.show_preview)
        self.preview = QtWidgets.QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setLineWrapMode(
            QtWidgets.QPlainTextEdit.LineWrapMode.NoWrap
        )
        self.preview.setFont(
            QtGui.QFontDatabase.systemFont(
                QtGui.QFontDatabase.SystemFont.FixedFont
            )
        )
        self.preview_note = hint()
        self.export_button = button(
            "Export", icons.DocumentSaveAs, self.save_export
        )
        exporting = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(exporting)
        column.addWidget(self.format_options)
        column.addWidget(self.csv_options)
        column.addWidget(self.preview_note)
        column.addWidget(self.preview, 1)
        column.addWidget(
            self.export_button, 0, QtCore.Qt.AlignmentFlag.AlignLeft
        )

        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(terms, "Terms")
        self.tabs.addTab(figures, "Statistics")
        self.tabs.addTab(exporting, "Export")

        top = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(top)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.title)
        layout.addWidget(self.overview)
        layout.addLayout(self.buttons)
        layout.addWidget(self.tabs, 1)

        # The window puts the run log below
        self.split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        self.split.addWidget(top)
        self.split.setChildrenCollapsible(False)
        outer = QtWidgets.QVBoxLayout(self)
        outer.addWidget(self.split)

    ## What is shown
    def show_run(self) -> None:
        """Show the run that the run screen has, borrowing its terms."""
        run_dir = self.run.run_dir
        self._terms_layout.insertWidget(0, self.run.terms, 1)
        self.run.hierarchy.show_open_states(False)
        self.run.table.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection
        )
        self.run.poll()

        terms = self.run.view.terms.values()
        failed = [t for t in terms if t.failed]
        rejected = sum(t.rejected for t in failed)
        self.title.setText(f"Results of {os.path.basename(run_dir)}")
        self.overview.setText(
            f"{run_dir}\nTerms: {len(terms) - len(failed)} done, "
            f"{len(failed)} failed"
            + (f", of them {rejected} rejected." if rejected else ".")
        )
        self.retry_button.setVisible(bool(failed))
        # Only a history that can be resumed from can be run again
        self.retry_button.setEnabled(self.run.resume is not None)
        self.config_button.setEnabled(self.run.config is not None)
        self._gate_reject()
        self._show_statistics(statistics(self.run.view))

        write = (self.run.config or {}).get("write")
        self.csv = OutputParameters(**write) if write else OutputParameters()
        self.csv_options.load()
        format = (self.run.config or {}).get("format")
        index = max(self.format_options.findData(format), -1)
        if index < 0:
            index = self.format_options.findData("JSON")
        self.format_options.setCurrentIndex(index)
        self.show_preview()

    def _show_statistics(self, figures: Statistics) -> None:
        _fill(self.usage, figures.usage)
        _fill(self.shares, figures.shares)
        self.disagreement.setText(
            f"The LLM disagreed with System One on {figures.disagreements} of "
            f"{figures.cascaded} questions passed on to it."
        )

    def show_preview(self) -> None:
        """Show the text that exporting would save."""
        format = self.format_options.currentData()
        self.csv_options.setEnabled(format != "JSON")
        try:
            # The GUI may be on a running loop, so on a thread with its own
            with concurrent.futures.ThreadPoolExecutor(1) as thread:
                self._export = thread.submit(
                    asyncio.run, export(self.run.view, format, self.csv)
                ).result()
        except Exception as e:  # Shown in place of the text
            self.logger.exception("Could not prepare the export")
            self._export = Export(None, None)
            self.preview.setPlainText("")
            self.preview_note.setText(f"Can not export: {e}")
            self.export_button.setEnabled(False)
            return
        parts = [self._export.main, self._export.failures]
        lines = (self._export.main or "").splitlines()
        notes = []
        if self._export.main is None:
            notes.append("There are no results in this format.")
        if len(lines) > PREVIEW_LINES:
            notes.append(f"The first {PREVIEW_LINES} of {len(lines)} lines.")
        if self._export.failures is not None:
            notes.append(
                "Failed terms are saved to a second file, ending in .failed."
            )
        self.preview.setPlainText("\n".join(lines[:PREVIEW_LINES]))
        _align_tabs(self.preview, lines[:PREVIEW_LINES])
        self.preview_note.setText(" ".join(notes))
        self.export_button.setEnabled(any(part is not None for part in parts))

    ## What can be done
    def save_export(self) -> None:
        format = self.format_options.currentData()
        name = "export.json" if format == "JSON" else "export.csv"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export results", os.path.join(self.run.run_dir, name)
        )
        if not path:
            return
        if os.path.basename(path) == HISTORY_FILE:
            self._warn("Not exported", f"{HISTORY_FILE} is the run history.")
            return
        stem, extension = os.path.splitext(path)
        failures = f"{stem}.failed{extension}"
        files = [(path, self._export.main), (failures, self._export.failures)]
        # The dialog has asked about the first of them only
        if (
            self._export.failures is not None
            and os.path.exists(failures)
            and not self._confirm("Overwrite?", f"Replace {failures}?")
        ):
            return
        try:
            for file, text in files:
                if text is not None:
                    with open(file, "w", encoding="utf-8", newline="") as f:
                        f.write(text)
                    self.logger.info(f"Exported to {file}")
        except OSError as e:
            self._warn("Could not export", str(e))

    def _rejectable(self) -> set[str]:
        """The jobs of the selected terms that have a result."""
        table, terms = self.run.table, self.run.view.terms
        jobs = (
            index.data(QtCore.Qt.ItemDataRole.UserRole)
            for index in table.selectionModel().selectedRows()
        )
        return {job for job in jobs if job in terms and terms[job].done}

    def _gate_reject(self) -> None:
        self.reject_button.setEnabled(
            self.run.resume is not None and bool(self._rejectable())
        )

    def reject(self) -> None:
        jobs = self._rejectable()
        if not jobs or not self._confirm(
            "Reject results?",
            f"The history of {len(jobs)} term(s) will be deleted, and they "
            "will count as failed until run again. This can not be undone.",
        ):
            return
        try:
            reject_terms(os.path.join(self.run.run_dir, HISTORY_FILE), jobs)
        except Exception as e:  # Reported
            self.logger.exception("Could not reject the results")
            self._warn("Could not reject", str(e))
            return
        self.run.reload()
        self.show_run()

    def retry(self) -> None:
        resume = self.run.resume
        if resume is None:
            return
        cache = (self.run.config or {}).get("run", {}).get("cache_db")
        if (
            resume.rejected
            and cache
            and not self._confirm(
                "Retry with the cache on?",
                "Rejected terms will likely get the same results again, unless "
                f"the answer cache is cleared first:\n{os.path.abspath(cache)}"
                "\n\nRetry anyway?",
            )
        ):
            return
        self.retry_requested.emit(resume.run_dir)

    def review_configuration(self) -> None:
        if self.run.config is not None:
            ConfigDialog(self.run.config, self).exec()

    def _confirm(self, title: str, text: str) -> bool:
        buttons = QtWidgets.QMessageBox.StandardButton
        answer = QtWidgets.QMessageBox.question(
            self, title, text, buttons.Yes | buttons.No, buttons.No
        )
        return answer == buttons.Yes

    def _warn(self, title: str, text: str) -> None:
        QtWidgets.QMessageBox.warning(self, title, text)
