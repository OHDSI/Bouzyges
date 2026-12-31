from __future__ import annotations

import pandas as pd
from frozendict import frozendict

from bouzyges.models import SemanticPortrait
from bouzyges.parameters import IOParameters
from bouzyges.utils.constants import CSV_SEPARATORS
from bouzyges.utils.exceptions import BouzygesError, InputError
from bouzyges.utils.logger import LOGGER

# Codes named in an error, so that it stays readable
NAMED_CODES = 10


class FileReader:
    """\
A class to read and parse files.
"""

    input_doctext = """\
<span>
    Input file must be a CSV file with at least the following columns:
    <ul>
        <li><code>vocab</code>: the vocabulary or code-system of the source term</li>
        <li><code>code</code>: the code of the source term, unique in its vocabulary</li>
        <li><code>term</code>: the term to be analyzed</li>
    </ul>
    The rest of the columns are optional; their values will be considered to be
    additional context for the term.
</span>
"""

    def __init__(self, read_parameters: IOParameters) -> None:
        self.logger = LOGGER.getChild(self.__class__.__name__)
        self.read_parameters = read_parameters
        self.content: pd.DataFrame | None = None

    def read(self) -> None:
        """\
Read the file
"""

        try:
            df = pd.read_csv(
                self.read_parameters.file,
                dtype=str,
                sep=CSV_SEPARATORS[self.read_parameters.sep],
                quotechar=self.read_parameters.quotechar,
            )
        except Exception as e:
            self.logger.error(
                f"Could not read {self.read_parameters.file}: {e}", exc_info=e
            )
            raise

        self.logger.info(
            f"Read {len(df)} rows from {self.read_parameters.file}"
        )
        self.content = df

    def parse(self) -> list[SemanticPortrait]:
        """\
Parse the file into a list of SemanticPortrait objects
"""
        if self.content is None:
            raise BouzygesError("No content to parse")
        self.verify()

        return list(self.content.apply(self._portrait_from_row, axis=1))

    def verify(self) -> None:
        """\
Raise InputError if different rows share a vocabulary and a code. Exact
duplicates are one row.
"""
        if self.content is None:
            raise BouzygesError("No content to verify")

        key = ["vocab", "code"]
        # Missing columns are reported by whoever needs them
        if not set(key) <= set(self.content.columns):
            return
        rows = self.content.drop_duplicates()
        shared = rows.loc[rows.duplicated(key), key].drop_duplicates()
        if shared.empty:
            return

        named = ", ".join(
            f"vocab '{vocab}' code '{code}'"
            for vocab, code in shared.head(NAMED_CODES)
            .fillna("")
            .itertuples(index=False)
        )
        if (more := len(shared) - NAMED_CODES) > 0:
            named += f" and {more} more"
        raise InputError(
            "Each code must be unique in its vocabulary, but different rows of "
            f"{self.read_parameters.file} share: {named}"
        )

    @staticmethod
    def _portrait_from_row(row: pd.Series) -> SemanticPortrait:
        metadata = frozendict(vocab=str(row["vocab"]), code=str(row["code"]))
        term = str(row["term"])
        context = [
            str(v)
            for k, v in row.to_dict().items()
            if k not in ["vocab", "code", "term"] and pd.notna(v)
        ]
        return SemanticPortrait(
            term,
            context,
            metadata,
        )
