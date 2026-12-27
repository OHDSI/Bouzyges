"""Step: the terms to process."""

import os

import pandas as pd
from PyQt6 import QtWidgets

from bouzyges.file_io import FileReader
from bouzyges.parameters import PARAMS
from bouzyges.utils.constants import CSV_SEPARATORS

from ..widgets import CsvOptionsWidget, PathEdit, hint
from .base import Problem, StepPage

REQUIRED_COLUMNS = ("vocab", "code", "term")


class InputPage(StepPage):
    title = "Input"
    intro = "The CSV file with the terms to process."

    def __init__(self) -> None:
        super().__init__()

        self.file_row = PathEdit(self._choose_file, "Select input CSV file")
        self.file_input = self.file_row.edit
        self.file_box = self.add_field("Input file", self.file_row)
        self.contents = hint()
        self.file_box.layout().addWidget(self.contents)
        # What was found in the file, by what it depends on
        self._inspected: tuple[tuple, str | int] | None = None

        self.csv_options = CsvOptionsWidget(lambda: PARAMS.read, "Read")
        self.csv_options.changed.connect(self.changed)
        self.csv_box = self.add_field("CSV format", self.csv_options)

        columns = QtWidgets.QLabel(FileReader.input_doctext)
        columns.setWordWrap(True)
        self.add_field("Columns", columns)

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
        if isinstance(found := self._inspect(), str):
            return [(self.file_box, found)]
        return []

    def show_problems(self, problems: list[Problem]) -> None:
        super().show_problems(problems)
        rows = None if problems else self._inspect()
        self.contents.setVisible(rows is not None)
        self.contents.setText(f"{rows} terms in the file.")

    def _inspect(self) -> str | int:
        """The number of terms, or what is wrong with the file."""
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
            self._inspected = key, self._read_file()
        return self._inspected[1]

    def _read_file(self) -> str | int:
        read = PARAMS.read
        # Read the way the run reads the file
        try:
            content = pd.read_csv(
                read.file,
                dtype=str,
                sep=CSV_SEPARATORS[read.sep],
                quotechar=read.quotechar,
            )
        except Exception as e:  # pandas raises many kinds
            return f"{read.file} can not be read: {e}"
        missing = [c for c in REQUIRED_COLUMNS if c not in content.columns]
        if missing:
            return (
                f"The file lacks the columns {', '.join(missing)}. Is the "
                "separator right?"
            )
        return len(content)

    def summary(self) -> str:
        path = os.path.abspath(PARAMS.read.file)
        if self.problems():
            return path
        return f"{path}, {self._inspect()} terms"
