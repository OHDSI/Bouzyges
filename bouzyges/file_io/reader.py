from __future__ import annotations

import warnings
from typing import IO

import pandas as pd
from frozendict import frozendict

from bouzyges.models import SemanticPortrait
from bouzyges.parameters import InputParameters
from bouzyges.utils.constants import CSV_SEPARATORS
from bouzyges.utils.exceptions import BouzygesError, InputError
from bouzyges.utils.logger import LOGGER

# Codes or rows named in an error, so that it stays readable
NAMED_CODES = 10


def read_table(source: str | IO[bytes], **options) -> pd.DataFrame:
    """\
Read CSV as text. Codes are taken as written, so that an empty one is not
mistaken for the code "nan", nor a code such as "NA" for an empty one.
Vocabularies are taken the same way.
"""
    with warnings.catch_warnings():
        # The converter takes the place of the type, which is meant here
        warnings.filterwarnings(
            "ignore", "Both a converter and dtype", pd.errors.ParserWarning
        )
        return pd.read_csv(
            source,
            dtype=str,
            converters={"vocab": str, "code": str},
            **options,
        )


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

    def __init__(self, read_parameters: InputParameters) -> None:
        self.logger = LOGGER.getChild(self.__class__.__name__)
        self.read_parameters = read_parameters
        self.content: pd.DataFrame | None = None

    def read(self) -> None:
        """\
Read the file
"""

        try:
            df = read_table(
                self.read_parameters.file,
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
Raise InputError if a row has no vocabulary or no code, or if different
rows share both. Exact duplicates are one row.
"""
        if self.content is None:
            raise BouzygesError("No content to verify")

        key = ["vocab", "code"]
        for column in key:
            if column in self.content.columns:
                self._verify_given(self.content[column])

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

    def _verify_given(self, values: pd.Series) -> None:
        # Numbered from the first row after the header; blank lines are not rows
        empty = [
            str(number)
            for number, value in enumerate(values, start=1)
            if pd.isna(value) or not str(value).strip()
        ]
        if not empty:
            return
        named = ", ".join(empty[:NAMED_CODES])
        if (more := len(empty) - NAMED_CODES) > 0:
            named += f" and {more} more"
        raise InputError(
            f"Every row needs a {values.name}, but in "
            f"{self.read_parameters.file} the {values.name} is empty in data "
            f"row(s) {named}"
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
