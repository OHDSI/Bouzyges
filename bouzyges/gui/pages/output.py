"""Step: where the results go."""

import os

from PyQt6 import QtWidgets

from bouzyges.file_io import FileWriter
from bouzyges.parameters import PARAMS

from ..widgets import CsvOptionsWidget, PathEdit, hint
from .base import Problem, StepPage


FORMAT_NAMES = {
    "SCG": "SNOMED CT Compositional Grammar (SCG)",
    "CRS": "OMOP Concept Relationship Stage (CRS)",
    "JSON": "JSON",
}


class OutputPage(StepPage):
    title = "Output"
    intro = "Where to write the results, and in which format."

    def __init__(self) -> None:
        super().__init__()

        self.dir_row = PathEdit(self._choose_dir, "Select output directory")
        self.dir_input = self.dir_row.edit
        self.dir_box = self.add_field("Output directory", self.dir_row)

        self.file_input = QtWidgets.QLineEdit()
        self.file_input.setPlaceholderText("Output file name")
        self.file_box = self.add_field("File name", self.file_input)
        self.destination = hint()
        self.file_box.layout().addWidget(self.destination)

        self.format_options = QtWidgets.QComboBox()
        self.format_options.addItems(
            FORMAT_NAMES[f] for f in FileWriter.get_formats()
        )
        self.add_field("Format", self.format_options)

        self.csv_options = CsvOptionsWidget(lambda: PARAMS.write, "Write")
        self.csv_options.changed.connect(self.changed)
        self.csv_box = self.add_field(
            "CSV format", self.csv_options, "Has no effect on JSON output."
        )

        self.load()
        self.on(self.dir_input.textChanged, self.dir_changed)
        self.on(self.file_input.textChanged, self.file_changed)
        self.on(self.format_options.currentIndexChanged, self.format_changed)

    def _choose_dir(self) -> str:
        return QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select directory for output"
        )

    def _load(self) -> None:
        self.dir_input.setText(PARAMS.out_dir)
        self.file_input.setText(PARAMS.write.file)
        self.format_options.setCurrentIndex(
            FileWriter.get_formats().index(PARAMS.format)
        )
        self.csv_options.load()
        self.csv_options.setEnabled(PARAMS.format != "JSON")

    def dir_changed(self, text: str) -> None:
        PARAMS.out_dir = text
        self.logger.debug(f"Output directory changed to {text}")

    def file_changed(self, text: str) -> None:
        PARAMS.write.file = text
        self.logger.debug(f"Output file set to: {text}")

    def format_changed(self, index: int) -> None:
        PARAMS.format = FileWriter.get_formats()[index]
        self.csv_options.setEnabled(PARAMS.format != "JSON")
        self.logger.info(f"Output format changed to {PARAMS.format}")

    def check(self) -> list[Problem]:
        problems: list[Problem] = []
        if not os.path.isdir(PARAMS.out_dir):
            message = f"The output directory {PARAMS.out_dir!r} does not exist."
            problems.append((self.dir_box, message))
        if not PARAMS.write.file.strip():
            problems.append((self.file_box, "Name the output file."))
        write = PARAMS.write
        if PARAMS.format != "JSON" and len(write.quotechar) != 1:
            message = "The quote character must be a single character."
            problems.append((self.csv_box, message))
        return problems

    def show_problems(self, problems: list[Problem]) -> None:
        super().show_problems(problems)
        self.destination.setText(f"Results go to {self._path()}")
        self.destination.setVisible(not problems)

    def _path(self) -> str:
        # As the run joins it, made absolute
        return os.path.abspath(os.path.join(PARAMS.out_dir, PARAMS.write.file))

    def summary(self) -> str:
        return f"{FORMAT_NAMES[PARAMS.format]} to {self._path()}"
