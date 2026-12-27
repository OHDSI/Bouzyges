"""Step: attribute definitions from the SNOMED CT Editorial Guide."""

import os

from PyQt6 import QtWidgets

from bouzyges.parameters import PARAMS
from bouzyges.parameters.defaults import DEFAULT_GUIDE_CACHE_DIR

from ..widgets import PathEdit
from .base import Problem, StepPage


class GuidePage(StepPage):
    title = "Editorial Guide"
    intro = (
        "Each question about an attribute can carry the attribute's "
        "definition from the SNOMED CT Editorial Guide, which is downloaded "
        "from GitHub."
    )

    def __init__(self) -> None:
        super().__init__()

        self.enabled = QtWidgets.QCheckBox("Give attribute definitions to LLM")
        self.add_field("", self.enabled)
        self.compress = QtWidgets.QCheckBox("Compress definitions with LLM")
        compress_box = self.add_field(
            "",
            self.compress,
            "The configured LLM distils each definition from the whole section "
            "of the guide, once, instead of taking its first sentence.",
        )
        self.tag_input = QtWidgets.QLineEdit()
        self.tag_input.setPlaceholderText("Match the SNOMED release")
        tag_box = self.add_field("Guide tag", self.tag_input)
        self.dir_row = PathEdit(self._choose_dir, DEFAULT_GUIDE_CACHE_DIR)
        self.dir_input = self.dir_row.edit
        self.dir_box = self.add_field(
            "Directory for downloaded editions", self.dir_row
        )
        # Set off under the checkbox they depend on
        for box in (compress_box, tag_box, self.dir_box):
            box.layout().setContentsMargins(24, 0, 0, 0)

        self.load()
        self.on(self.enabled.toggled, self.enabled_changed)
        self.on(self.compress.toggled, self.compress_changed)
        self.on(self.tag_input.textChanged, self.tag_changed)
        self.on(self.dir_input.textChanged, self.dir_changed)

    def _choose_dir(self) -> str:
        return QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select directory for the Editorial Guide"
        )

    def _load(self) -> None:
        self.enabled.setChecked(PARAMS.api.editorial_guide)
        self.compress.setChecked(PARAMS.api.editorial_guide_compress)
        self.tag_input.setText(PARAMS.api.editorial_guide_tag or "")
        self.dir_input.setText(PARAMS.api.editorial_guide_dir or "")
        self._enable_dependents()

    def _enable_dependents(self) -> None:
        for widget in (self.compress, self.tag_input, self.dir_row):
            widget.setEnabled(PARAMS.api.editorial_guide)

    def enabled_changed(self, checked: bool) -> None:
        PARAMS.api.editorial_guide = checked
        self._enable_dependents()
        self.logger.debug(f"Editorial Guide changed to: {checked}")

    def compress_changed(self, checked: bool) -> None:
        PARAMS.api.editorial_guide_compress = checked
        self.logger.debug(f"Definition compression changed to: {checked}")

    def tag_changed(self, text: str) -> None:
        PARAMS.api.editorial_guide_tag = text.strip() or None
        self.logger.debug(f"Editorial Guide tag set to: {text}")

    def dir_changed(self, text: str) -> None:
        PARAMS.api.editorial_guide_dir = text.strip() or None
        self.logger.debug(f"Editorial Guide directory set to: {text}")

    def check(self) -> list[Problem]:
        directory = PARAMS.api.editorial_guide_dir
        if (
            PARAMS.api.editorial_guide
            and directory
            and os.path.exists(directory)
            and not os.path.isdir(directory)
        ):
            return [(self.dir_box, f"{directory} is a file, not a directory.")]
        return []

    def summary(self) -> str:
        if not PARAMS.api.editorial_guide:
            return "No definitions"
        tag = PARAMS.api.editorial_guide_tag or "matching the release"
        compressed = (
            ", compressed" if PARAMS.api.editorial_guide_compress else ""
        )
        return f"Definitions from the guide {tag}{compressed}"
