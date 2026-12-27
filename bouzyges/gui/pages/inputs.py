"""Step: the terms to process."""

import io
import os
from typing import NamedTuple

import pandas as pd
from PyQt6 import QtWidgets

from bouzyges.file_io import FileReader
from bouzyges.parameters import PARAMS
from bouzyges.utils.constants import CSV_SEPARATORS

from ..widgets import CsvOptionsWidget, PathEdit, hint
from .base import Problem, StepPage

REQUIRED_COLUMNS = ("vocab", "code", "term")
# The window never reads more of the file than the lower of these
PREVIEW_ROWS = 50
PREVIEW_BYTES = 64 * 1024
# pandas unpacks these by the file name
COMPRESSED = (".gz", ".bz2", ".zip", ".xz", ".zst")


class Preview(NamedTuple):
    rows: pd.DataFrame
    complete: bool
    """The rows are all the file has"""


def read_preview(path: str, sep: str, quotechar: str) -> Preview:
    """The first rows of the file, read the way the run reads it."""
    options = {
        "dtype": str,
        "sep": sep,
        "quotechar": quotechar,
        # One more tells whether there are more
        "nrows": PREVIEW_ROWS + 1,
    }
    cut = False
    if path.lower().endswith(COMPRESSED):
        rows = pd.read_csv(path, **options)
    else:
        with open(path, "rb") as stream:
            data = stream.read(PREVIEW_BYTES + 1)
        if cut := len(data) > PREVIEW_BYTES:
            end = data.rfind(b"\n", 0, PREVIEW_BYTES)
            if end < 0:
                raise ValueError(
                    f"the first line is longer than {PREVIEW_BYTES} bytes"
                )
            data = data[: end + 1]
        while True:
            try:
                rows = pd.read_csv(io.BytesIO(data), **options)
                break
            except pd.errors.ParserError:
                # The cut may have split a quoted value of several lines
                end = data.rfind(b"\n", 0, -1)
                if not cut or end < 0:
                    raise
                data = data[: end + 1]
    complete = not cut and len(rows) <= PREVIEW_ROWS
    return Preview(rows.head(PREVIEW_ROWS).fillna(""), complete)


class InputPage(StepPage):
    title = "Input"
    intro = "The CSV file with the terms to process."
    fill = True

    def __init__(self) -> None:
        super().__init__()

        self.file_row = PathEdit(self._choose_file, "Select input CSV file")
        self.file_input = self.file_row.edit
        self.file_box = self.add_field("Input file", self.file_row)
        self.contents = hint()
        self.file_box.layout().addWidget(self.contents)
        # What was found in the file, by what it depends on
        self._inspected: tuple[tuple, Preview | str] | None = None

        self.csv_options = CsvOptionsWidget(lambda: PARAMS.read, "Read")
        self.csv_options.changed.connect(self.changed)
        self.csv_box = self.add_field("CSV format", self.csv_options)

        columns = QtWidgets.QLabel(FileReader.input_doctext)
        columns.setWordWrap(True)
        self.add_field("Columns", columns)

        self.table = QtWidgets.QTableWidget()
        self.table.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.table.setAlternatingRowColors(True)
        self.table.setMinimumHeight(180)
        self.preview_box = self.add_field("Preview", self.table)
        self.body.setStretchFactor(self.preview_box, 1)
        self.body.addStretch()
        self._shown: Preview | None = None

        self.load()
        self.on(self.file_input.textChanged, self.file_changed)

    def _choose_file(self) -> str:
        return QtWidgets.QFileDialog.getOpenFileName(
            self, "Select input CSV file"
        )[0]

    def _load(self) -> None:
        self.file_input.setText(PARAMS.read.file)
        self.csv_options.load()

    def file_changed(self, text: str) -> None:
        PARAMS.read.file = text
        self.logger.debug(f"Input file set to: {text}")

    def check(self) -> list[Problem]:
        read = PARAMS.read
        if not read.file:
            return [(self.file_box, "Select the input file.")]
        if not os.path.isfile(read.file):
            return [(self.file_box, f"{read.file} does not exist.")]
        if read.quoting != 3 and len(read.quotechar) != 1:
            message = "The quote character must be a single character."
            return [(self.csv_box, message)]
        found = self._inspect()
        if isinstance(found, str):
            return [(self.file_box, found)]
        missing = [c for c in REQUIRED_COLUMNS if c not in found.rows.columns]
        if missing:
            message = (
                f"The file lacks the columns {', '.join(missing)}. Is the "
                "separator right?"
            )
            return [(self.file_box, message)]
        return []

    def show_problems(self, problems: list[Problem]) -> None:
        super().show_problems(problems)
        read = PARAMS.read
        preview = None
        if os.path.isfile(read.file) and (
            read.quoting == 3 or len(read.quotechar) == 1
        ):
            preview = self._inspect()
        if not isinstance(preview, Preview):
            preview = None
        self.preview_box.setVisible(preview is not None)
        self.contents.setVisible(preview is not None and not problems)
        if preview is None:
            return
        rows = len(preview.rows)
        self.contents.setText(
            f"{rows} terms in the file."
            if preview.complete
            else f"The preview shows the first {rows} rows of the file."
        )
        if preview is not self._shown:
            self._fill_table(preview.rows)
            self._shown = preview

    def _fill_table(self, rows: pd.DataFrame) -> None:
        self.table.clear()
        self.table.setRowCount(len(rows))
        self.table.setColumnCount(len(rows.columns))
        self.table.setHorizontalHeaderLabels([str(c) for c in rows.columns])
        for y, values in enumerate(rows.itertuples(index=False)):
            for x, value in enumerate(values):
                item = QtWidgets.QTableWidgetItem(str(value))
                self.table.setItem(y, x, item)
        self.table.resizeColumnsToContents()

    def _inspect(self) -> Preview | str:
        """The first rows of the file, or why it can not be read."""
        read = PARAMS.read
        stat = os.stat(read.file)
        key = (
            os.path.abspath(read.file),
            stat.st_mtime_ns,
            stat.st_size,
            read.sep,
            read.quotechar,
        )
        if self._inspected is None or self._inspected[0] != key:
            try:
                found = read_preview(
                    read.file, CSV_SEPARATORS[read.sep], read.quotechar
                )
            except Exception as e:  # pandas raises many kinds
                found = f"{read.file} can not be read: {e}"
            self._inspected = key, found
        return self._inspected[1]

    def summary(self) -> str:
        path = os.path.abspath(PARAMS.read.file)
        if not self.problems():
            preview = self._inspect()
            if preview.complete:
                return f"{path}, {len(preview.rows)} terms"
        return path
