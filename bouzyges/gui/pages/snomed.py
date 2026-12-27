"""Step: where SNOMED CT comes from."""

import os

from PyQt6 import QtWidgets

from bouzyges.parameters import PARAMS
from bouzyges.parameters.defaults import DEFAULT_SNOMED_URLS
from bouzyges.utils.constants import AVAILABLE_SNOMED_SCHEMAS
from bouzyges.utils.types import Url

from ..connection import ConnectionTest, ping_snomed, snomed_timeout
from ..widgets import PathEdit
from .base import Problem, StepPage


SOURCE_NAMES = {
    schema: "RF2 files" if schema == "rf2" else f"{name} API"
    for schema, name in AVAILABLE_SNOMED_SCHEMAS.items()
}


class SnomedPage(StepPage):
    title = "SNOMED source"
    intro = (
        "Bouzyges reads SNOMED CT from a running terminology server, or from "
        "the files of an RF2 release."
    )

    def __init__(self) -> None:
        super().__init__()

        self.schema_options = QtWidgets.QComboBox()
        self.schema_options.addItems(SOURCE_NAMES.values())
        self.add_field("Source", self.schema_options)

        self.url_row = PathEdit(self._choose_snapshot)
        self.url_input = self.url_row.edit
        self.url_box = self.add_field("Endpoint URL", self.url_row)
        self.url_label = self.url_box.label

        self.connection = ConnectionTest(ping_snomed, snomed_timeout)
        self.body.addWidget(self.connection)
        self.changed.connect(self.connection.reset)

        self.load()
        self.on(self.schema_options.currentIndexChanged, self.schema_changed)
        self.on(self.url_input.textChanged, self.url_changed)

    def _choose_snapshot(self) -> str:
        return QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select the RF2 Snapshot directory"
        )

    def _load(self) -> None:
        self.schema_options.setCurrentIndex(
            list(AVAILABLE_SNOMED_SCHEMAS).index(PARAMS.api.snomed_api_schema)
        )
        self._show_url_hints()
        self.url_input.setText(PARAMS.api.snomed_url)

    def _show_url_hints(self) -> None:
        """Label the URL field: the "rf2" schema takes a directory."""
        schema = PARAMS.api.snomed_api_schema
        if schema == "rf2":
            label = "RF2 Snapshot directory"
            placeholder = "/path/to/SnomedCT_..._.../Snapshot"
        else:
            label = "Endpoint URL"
            placeholder = DEFAULT_SNOMED_URLS[schema]
        self.url_label.setText(label)
        self.url_input.setPlaceholderText(placeholder)
        self.url_row.button.setVisible(schema == "rf2")

    def url_changed(self, text: str) -> None:
        if not text:
            text = DEFAULT_SNOMED_URLS[PARAMS.api.snomed_api_schema]
        PARAMS.api.snomed_url = Url(text)
        self.logger.debug(f"SNOMED server URL changed to: {text}")

    def schema_changed(self, index: int) -> None:
        schema = list(AVAILABLE_SNOMED_SCHEMAS)[index]
        PARAMS.api.snomed_api_schema = schema
        self.logger.debug(f"SNOMED schema changed to: {schema}")
        # The placeholder always follows the schema. The field is filled with
        # the new default only if it is empty or still holds another schema's
        # default; a user-typed URL is never overwritten.
        self._show_url_hints()
        current = self.url_input.text()
        if not current or current in DEFAULT_SNOMED_URLS.values():
            self.url_input.setText(DEFAULT_SNOMED_URLS[schema])
            # setText does not fire textChanged when the text is unchanged
            self.url_changed(self.url_input.text())

    def check(self) -> list[Problem]:
        url = PARAMS.api.snomed_url.strip()
        if PARAMS.api.snomed_api_schema == "rf2":
            if not url:
                return [(self.url_box, "Select the RF2 Snapshot directory.")]
            if not os.path.isdir(os.path.expanduser(url)):
                return [(self.url_box, f"{url} is not a directory.")]
        elif not url.startswith(("http://", "https://")):
            message = "The endpoint URL must start with http:// or https://."
            return [(self.url_box, message)]
        return []

    def reset(self) -> None:
        self.connection.reset()

    def summary(self) -> str:
        schema = SOURCE_NAMES[PARAMS.api.snomed_api_schema]
        return f"{schema}: {PARAMS.api.snomed_url}"
