"""Step: where the results go."""

import os

from PyQt6 import QtWidgets

from bouzyges.file_io import FORMATS as FILE_FORMATS
from bouzyges.parameters import PARAMS

from ..widgets import CsvOptionsWidget, PathEdit, hint
from .base import Problem, StepPage


FORMAT_NAMES = {
    "SCG": "SNOMED CT Compositional Grammar (SCG)",
    "CRS": "OMOP Concept Relationship Stage (CRS)",
    "JSON": "JSON",
    "history_only": "Decide later (history_only)",
}

# What the step offers: the files a run can write, or none of them
FORMATS = [*FILE_FORMATS, "history_only"]


FORMAT_DESCRIPTIONS = {
    "SCG": (
        "A CSV table with one row for each term: the source vocabulary "
        "(<code>vocab</code>), code (<code>code</code>) and term; a column for "
        "each attribute, headed by its SNOMED CT identifier and holding the "
        "identifier of the value; the post-coordinated expression "
        "(<code>scg</code>); and the proximal ancestors, both as JSON "
        "(<code>ancestors_json</code>) and as an expression "
        "(<code>ancestors_scg</code>). Expressions are neither normalised nor "
        "independently validated."
    ),
    "CRS": (
        "A CSV table laid out as OMOP <code>CONCEPT_RELATIONSHIP_STAGE</code>: "
        "one <i>Is a</i> row from the source code to each proximal SNOMED "
        "ancestor, valid from today until 2099-12-31. Attributes are not "
        "included, and terms without an ancestor are left out. Standard status "
        "and vocabulary versions are not checked, so process it further before "
        "loading it."
    ),
    "JSON": (
        "Bouzyges own format. A list of <code>items</code>, one for "
        "each term: its attributes and proximal ancestors with identifiers and "
        "preferred terms, the post-coordinated expression, and the source "
        "<code>vocab</code> and <code>code</code>."
    ),
    "history_only": (
        "The run writes no output file. Export the results in any "
        "format from the result screen afterwards."
    ),
}


class OutputPage(StepPage):
    resets = (
        "write",
        "format",
        "out_dir",
    )
    title = "Output"
    intro = "Where to write the results, and in which format."

    def __init__(self) -> None:
        super().__init__()

        self.dir_row = PathEdit(self._choose_dir, "Select output directory")
        self.dir_input = self.dir_row.edit
        self.dir_box = self.add_field("Output directory", self.dir_row)

        self.destination = hint()
        self.dir_box.layout().addWidget(self.destination)

        self.format_options = QtWidgets.QComboBox()
        self.format_options.addItems(FORMAT_NAMES[f] for f in FORMATS)
        format_box = self.add_field("Format", self.format_options)
        self.format_description = hint()
        format_box.layout().addWidget(self.format_description)

        self.csv_options = CsvOptionsWidget(lambda: PARAMS.write, "Write")
        self.csv_options.changed.connect(self.changed)
        self.csv_box = self.add_field("CSV format", self.csv_options)

        self.load()
        self.on(self.dir_input.textChanged, self.dir_changed)
        self.on(self.format_options.currentIndexChanged, self.format_changed)

    def _choose_dir(self) -> str:
        return QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select directory for output"
        )

    def _load(self) -> None:
        self.dir_input.setText(PARAMS.out_dir)
        self.format_options.setCurrentIndex(FORMATS.index(PARAMS.format))
        self.csv_options.load()
        self._show_format()

    def _show_format(self) -> None:
        self.csv_options.setEnabled(PARAMS.format in ("SCG", "CRS"))
        self.format_description.setText(FORMAT_DESCRIPTIONS[PARAMS.format])

    def dir_changed(self, text: str) -> None:
        PARAMS.out_dir = text
        self.logger.debug(f"Output directory changed to {text}")

    def format_changed(self, index: int) -> None:
        PARAMS.format = FORMATS[index]
        self._show_format()
        self.logger.info(f"Output format changed to {PARAMS.format}")

    def check(self) -> list[Problem]:
        problems: list[Problem] = []
        out_dir = os.path.expanduser(PARAMS.out_dir)
        if not out_dir:
            problems.append((self.dir_box, "Select the output directory."))
        elif os.path.exists(out_dir) and not os.path.isdir(out_dir):
            message = f"{PARAMS.out_dir} is not a directory."
            problems.append((self.dir_box, message))
        write = PARAMS.write
        if PARAMS.format in ("SCG", "CRS") and len(write.quotechar) != 1:
            message = "The quote character must be a single character."
            problems.append((self.csv_box, message))
        return problems

    def show_problems(self, problems: list[Problem]) -> None:
        super().show_problems(problems)
        name = "" if PARAMS.format == "history_only" else PARAMS.output_file
        self.destination.setText(
            f"Each run makes a new directory in {self._parent()} for "
            f"{name + ' and ' if name else ''}whatever else it writes."
        )
        self.destination.setVisible(not problems)

    def _parent(self) -> str:
        return os.path.abspath(os.path.expanduser(PARAMS.out_dir))

    def summary(self) -> str:
        if PARAMS.format == "history_only":
            return f"Exported later, from a new directory of {self._parent()}"
        return (
            f"{FORMAT_NAMES[PARAMS.format]} to {PARAMS.output_file} in a new "
            f"directory of {self._parent()}"
        )
