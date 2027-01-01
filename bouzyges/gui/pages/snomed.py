"""Step: where SNOMED CT comes from."""

import os

from PyQt6 import QtCore, QtWidgets

from bouzyges.parameters import PARAMS, repeated_message, repeated_sctids
from bouzyges.parameters.defaults import (
    DEFAULT_ENTRY_DOMAINS,
    DEFAULT_SNOMED_URLS,
)
from bouzyges.parameters.endpoints import ENDPOINTS
from bouzyges.utils.constants import AVAILABLE_SNOMED_SCHEMAS
from bouzyges.utils.types import Url

from ..connection import (
    ConnectionTest,
    look_up_entry_domains,
    ping_snomed,
    snomed_timeout,
)
from ..entry_domains import EntryDomains
from ..widgets import EndpointField, hint, url_problem
from .base import Problem, StepPage


SOURCE_NAMES = {
    schema: "RF2 files" if schema == "rf2" else f"{name} API"
    for schema, name in AVAILABLE_SNOMED_SCHEMAS.items()
}


SETUP_URL = "https://ohdsi.github.io/Bouzyges/guide/snomed/"


class SnomedPage(StepPage):
    resets = ("snomed",)
    title = "SNOMED CT source"
    intro = (
        "Bouzyges supports accessing SNOMED CT content from a supported "
        "terminology server. Alternatively, you provide RF2 release files "
        "directly."
    )

    def __init__(self) -> None:
        super().__init__()
        self.intro_label.setText(
            f'{self.intro}<br><a href="{SETUP_URL}">'
            "How do I set up SNOMED CT source</a>"
        )
        # Qt guesses by the first line only, which has no tags
        self.intro_label.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.intro_label.setOpenExternalLinks(True)

        self.schema_options = QtWidgets.QComboBox()
        self.schema_options.addItems(SOURCE_NAMES.values())
        self.add_field("Source", self.schema_options)

        self.url_field = EndpointField(choose=self._choose_snapshot)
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
        self.on(self.entry_domains.edited, self.entry_domains_changed)

    def _choose_snapshot(self) -> str:
        return QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select the RF2 Snapshot directory"
        )

    def _load(self) -> None:
        self.schema_options.setCurrentIndex(
            list(AVAILABLE_SNOMED_SCHEMAS).index(PARAMS.snomed.api_schema)
        )
        self._show_url_hints()
        self.url_input.setText(PARAMS.snomed.url)
        self.entry_domains.set_values(PARAMS.snomed.entry_domain_sctid)

    def entry_domains_changed(self) -> None:
        PARAMS.snomed.entry_domain_sctid = self.entry_domains.values()
        self.logger.debug(
            f"Entry domains changed to: {PARAMS.snomed.entry_domain_sctid}"
        )

    def _show_url_hints(self) -> None:
        """Label the field: the "rf2" schema takes a directory."""
        schema = PARAMS.snomed.api_schema
        self.url_field.set_endpoint(ENDPOINTS.get(schema))
        if schema == "rf2":
            label = "RF2 Snapshot directory"
            self.url_input.setPlaceholderText(
                "/path/to/SnomedCT_..._.../Snapshot"
            )
        else:
            label = "Endpoint"
        self.url_label.setText(label)
        self.url_row.button.setVisible(schema == "rf2")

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
        # The placeholder always follows the schema. The field is filled with
        # the new default only if it is empty or still holds another schema's
        # default; a user-typed URL is never overwritten.
        self._show_url_hints()
        current = self.url_input.text()
        if not current or current in DEFAULT_SNOMED_URLS.values():
            # Filled in here, not typed by the user
            PARAMS.snomed.use_default_url()
            self._loading = True
            self.url_input.setText(PARAMS.snomed.url)
            self._loading = False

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
        url = PARAMS.snomed.url.strip()
        if PARAMS.snomed.api_schema == "rf2":
            if not url:
                return [(self.url_box, "Select the RF2 Snapshot directory.")]
            if not os.path.isdir(os.path.expanduser(url)):
                return [(self.url_box, f"{url} is not a directory.")]
        elif message := url_problem(url):
            return [(self.url_box, message)]
        return []

    def show_problems(self, problems: list[Problem]) -> None:
        super().show_problems(problems)
        self.url_field.refresh()

    def reset(self) -> None:
        self.connection.reset()
        self.entry_domains.reset()

    def summary(self) -> str:
        schema = SOURCE_NAMES[PARAMS.snomed.api_schema]
        where = PARAMS.snomed.url
        endpoint = ENDPOINTS.get(PARAMS.snomed.api_schema)
        if endpoint and endpoint.override():
            where = endpoint.describe(where)
        summary = f"{schema}: {where}"
        if sorted(PARAMS.snomed.entry_domain_sctid) != DEFAULT_ENTRY_DOMAINS:
            listed = ", ".join(map(str, PARAMS.snomed.entry_domain_sctid))
            summary += f", from {listed}"
        return summary
