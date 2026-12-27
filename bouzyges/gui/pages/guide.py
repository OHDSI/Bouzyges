"""Step: attribute definitions from the SNOMED CT Editorial Guide."""

import os
import re

from PyQt6 import QtWidgets

from bouzyges.parameters import PARAMS
from bouzyges.parameters.defaults import (
    DEFAULT_GUIDE_CACHE_DIR,
    DEFAULT_GUIDE_REPOSITORY,
)

from ..connection import SERVER_TIMEOUT, ConnectionTest, ping_guide
from ..widgets import PathEdit
from .base import Problem, StepPage


_REPOSITORY = re.compile(r"[\w.-]+/[\w.-]+")
_GITHUB_URL = re.compile(r"\Ahttps://github\.com/(.*?)(\.git)?/?\Z")


class GuidePage(StepPage):
    title = "Editorial Guide"
    intro = (
        "Each question about an attribute can carry the attribute's "
        "definition from the SNOMED CT Editorial Guide, which is downloaded "
        "from GitHub."
    )

    def __init__(self) -> None:
        super().__init__()

        self.enabled = QtWidgets.QCheckBox(
            "Include attribute definitions with prompts"
        )
        self.add_field("", self.enabled)
        self.compress = QtWidgets.QCheckBox("Compress definitions with LLM")
        compress_box = self.add_field(
            "",
            self.compress,
            "The configured LLM condenses the guide's whole section on each "
            "attribute into its definition. Answers are kept in the prompt "
            "cache.",
        )
        self.repo_input = QtWidgets.QLineEdit()
        self.repo_input.setPlaceholderText(DEFAULT_GUIDE_REPOSITORY)
        self.repo_box = self.add_field(
            "Guide repository",
            self.repo_input,
            "GitHub repository as owner/name, or its address. Editions are "
            "its date-named tags.",
        )
        self.tag_input = QtWidgets.QLineEdit()
        self.tag_input.setPlaceholderText("Auto (matches the SNOMED release)")
        tag_box = self.add_field(
            "Guide version (Git tag)",
            self.tag_input,
            "A tagged commit of the guide repository, such as 2026-12-01.",
        )
        self.dir_row = PathEdit(self._choose_dir, DEFAULT_GUIDE_CACHE_DIR)
        self.dir_input = self.dir_row.edit
        self.dir_box = self.add_field(
            "Directory for downloaded editions",
            self.dir_row,
            "Shared between runs.",
        )
        self.connection = ConnectionTest(ping_guide, lambda: SERVER_TIMEOUT)
        self.body.addWidget(self.connection)
        self.changed.connect(self.connection.reset)

        # Set off under the checkbox they depend on
        for box in (compress_box, self.repo_box, tag_box, self.dir_box):
            box.layout().setContentsMargins(24, 0, 0, 0)
        self.connection.layout().setContentsMargins(24, 0, 0, 0)

        self.load()
        self.on(self.enabled.toggled, self.enabled_changed)
        self.on(self.compress.toggled, self.compress_changed)
        self.on(self.repo_input.textChanged, self.repo_changed)
        self.on(self.tag_input.textChanged, self.tag_changed)
        self.on(self.dir_input.textChanged, self.dir_changed)

    def _choose_dir(self) -> str:
        return QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select directory for the Editorial Guide"
        )

    def _load(self) -> None:
        self.enabled.setChecked(PARAMS.api.editorial_guide)
        self.compress.setChecked(PARAMS.api.editorial_guide_compress)
        repository = PARAMS.api.editorial_guide_repo
        self.repo_input.setText(
            "" if repository == DEFAULT_GUIDE_REPOSITORY else repository
        )
        self.tag_input.setText(PARAMS.api.editorial_guide_tag or "")
        self.dir_input.setText(PARAMS.api.editorial_guide_dir or "")
        self._enable_dependents()

    def _enable_dependents(self) -> None:
        for widget in (
            self.compress,
            self.repo_input,
            self.tag_input,
            self.dir_row,
            self.connection,
        ):
            widget.setEnabled(PARAMS.api.editorial_guide)

    def enabled_changed(self, checked: bool) -> None:
        PARAMS.api.editorial_guide = checked
        self._enable_dependents()
        self.logger.debug(f"Editorial Guide changed to: {checked}")

    def compress_changed(self, checked: bool) -> None:
        PARAMS.api.editorial_guide_compress = checked
        self.logger.debug(f"Definition compression changed to: {checked}")

    def repo_changed(self, text: str) -> None:
        repository = text.strip()
        if address := _GITHUB_URL.match(repository):
            repository = address[1]
        PARAMS.api.editorial_guide_repo = repository or DEFAULT_GUIDE_REPOSITORY
        self.logger.debug(f"Editorial Guide repository set to: {repository}")

    def tag_changed(self, text: str) -> None:
        PARAMS.api.editorial_guide_tag = text.strip() or None
        self.logger.debug(f"Editorial Guide tag set to: {text}")

    def dir_changed(self, text: str) -> None:
        PARAMS.api.editorial_guide_dir = text.strip() or None
        self.logger.debug(f"Editorial Guide directory set to: {text}")

    def check(self) -> list[Problem]:
        if not PARAMS.api.editorial_guide:
            return []
        problems: list[Problem] = []
        repository = PARAMS.api.editorial_guide_repo
        if not _REPOSITORY.fullmatch(repository):
            message = f"{repository} is not a GitHub repository (owner/name)."
            problems.append((self.repo_box, message))
        directory = PARAMS.api.editorial_guide_dir
        if (
            directory
            and os.path.exists(directory)
            and not os.path.isdir(directory)
        ):
            message = f"{directory} is a file, not a directory."
            problems.append((self.dir_box, message))
        return problems

    def reset(self) -> None:
        self.connection.reset()

    def summary(self) -> str:
        if not PARAMS.api.editorial_guide:
            return "No definitions"
        tag = PARAMS.api.editorial_guide_tag or "matching the release"
        compressed = (
            ", compressed" if PARAMS.api.editorial_guide_compress else ""
        )
        repository = PARAMS.api.editorial_guide_repo
        source = (
            ""
            if repository == DEFAULT_GUIDE_REPOSITORY
            else f" of {repository}"
        )
        return f"Definitions from the guide {tag}{source}{compressed}"
