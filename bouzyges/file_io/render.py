"""\
The text of the files that finished predicates are written as, in every output
format. Plain data in, text out: nothing is read, asked or written here.
"""

from __future__ import annotations

import dataclasses
import json
import logging
from collections.abc import Sequence

import pandas as pd

from bouzyges.history import Ref, Value
from bouzyges.models import scg_expression
from bouzyges.parameters import IOParameters
from bouzyges.utils.constants import CSV_SEPARATORS
from bouzyges.utils.logger import LOGGER
from bouzyges.utils.types import OutFormat

FORMATS: tuple[OutFormat, ...] = ("SCG", "CRS", "JSON")


@dataclasses.dataclass(frozen=True)
class Finished:
    """A predicate with an outcome: a result, or the error it failed with."""

    term: str
    vocab: str | None = None
    code: str | None = None
    anchors: Sequence[Ref] = ()
    """Proximal ancestors of the result"""
    values: Sequence[Value] = ()
    """Attributes of the result"""
    error: str | None = None
    """Why there is no result; None if there is one"""

    @property
    def metadata(self) -> dict[str, str]:
        pairs = (("vocab", self.vocab), ("code", self.code))
        return {k: v for k, v in pairs if v is not None}

    @property
    def ancestors(self) -> dict[int, str]:
        """Names of the proximal ancestors by SCTID."""
        return {a.sctid: a.term or "Unknown" for a in self.anchors}

    @property
    def attributes(self) -> dict[int, int]:
        return {v.attribute: v.value for v in self.values}

    @property
    def scg(self) -> str:
        return scg_expression(self.ancestors, self.attributes)


@dataclasses.dataclass
class Rendered:
    main: str | None
    """Text of the output file, None if there is nothing to put in it"""
    failures: str | None = None
    """Text of the table of failed terms, which the CSV formats keep apart"""


def render(
    terms: Sequence[Finished],
    format: OutFormat,
    parameters: IOParameters,
    started: str = "",
    logger: logging.Logger = LOGGER,
) -> Rendered:
    """\
Render `terms` in `format`. `parameters` are the CSV options, and `started` is
the date the run was first started, as YYYY-MM-DD.
"""
    results = [term for term in terms if term.error is None]
    failures = [term for term in terms if term.error is not None]
    match format:
        case "JSON":
            return Rendered(_json(results, failures))
        case "SCG":
            main = _scg(results)
        case "CRS":
            main = _crs(results, started, logger.getChild("CRS"))
        case _:
            raise NotImplementedError(format)
    # Errors may hold separators, whatever the quoting
    return Rendered(
        _table(main, parameters),
        _table(_failed(failures), parameters, escapechar="\\"),
    )


def _table(
    rows: pd.DataFrame, parameters: IOParameters, escapechar: str | None = None
) -> str | None:
    if rows.columns.empty:
        return None
    return rows.to_csv(
        index=False,
        na_rep="",
        sep=CSV_SEPARATORS[parameters.sep],
        quotechar=parameters.quotechar,
        quoting=parameters.quoting,
        escapechar=escapechar,
    )


def _error(term: Finished) -> str:
    return " ".join(term.error.split())


def _failed(failures: Sequence[Finished]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "vocab": term.vocab,
                "code": term.code,
                "term": term.term,
                "error": _error(term),
            }
            for term in failures
        ]
    )


def _scg(results: Sequence[Finished]) -> pd.DataFrame:
    """\
A table of SNOMED CT Post-Coordinated Expressions.

Does not normalize nor verify the expressions, nor considers grouping rules;
some tools like CSIRO Ontoserver can do that. Unfortunately, normalization rules
are not formally defined.
"""
    dicts = []
    for result in results:
        map_ = result.ancestors
        row = {}
        row["vocab"] = result.vocab
        row["code"] = result.code
        row["term"] = result.term
        row.update(result.attributes)
        row["scg"] = result.scg
        dicts.append(row)
        row["ancestors_json"] = json.dumps(
            [{"conceptId": k, "pt": map_[k]} for k in sorted(map_)]
        )
        row["ancestors_scg"] = "<<< " + " + ".join(
            f"{k} |{map_[k]}|" for k in sorted(map_)
        )
    # Objects: identifiers stay integers where other rows have none
    return pd.DataFrame(dicts, dtype=object)


def _crs(
    results: Sequence[Finished], started: str, logger: logging.Logger
) -> pd.DataFrame:
    """\
A table in format of of OMOP CDM concept_relationship table.

Warning: This is a very naive implementation and does not consider the state and
structure of SNOMED vocabulary in OMOP CDM. This will not respect actual
standard status of the concepts, version incompatibility, etc. Post-processing
WILL be required.

This will also not check for duplicates in `code` and `vocab` columns, nor any
other constraints.
"""
    dicts = []
    for result in results:
        if not result.anchors:
            logger.warning(f"No ancestors found for {result.term}")
            continue

        metadata = result.metadata
        if not ("code" in metadata and "vocab" in metadata):
            logger.warning(f"Crucial metadata missing for {result.term}!")
            continue

        for ancestor in sorted(result.ancestors):
            row = {
                "concept_code_1": metadata["code"],
                "vocabulary_id_1": metadata["vocab"],
                "concept_code_2": ancestor,
                "vocabulary_id_2": "SNOMED",
                "relationship_id": "Is a",
                "valid_start_date": started,
                "valid_end_date": "2099-12-31",
                "invalid_reason": None,
            }
            dicts.append(row)
    return pd.DataFrame(dicts)


def _json(results: Sequence[Finished], failures: Sequence[Finished]) -> str:
    """\
A JSON document.

JSON schema:
    {
        "items": [
            {
                "term": "Pyogenic abscess of liver",
                "attributes": [
                    {
                        "attribute": {
                            "id": 363698007,
                            "pt": "Finding site"
                        },
                        "value": {
                            "id": 10200004,
                            "pt": "Liver structure"
                        }
                    },
                    ...
                ],
                "proximal_ancestors": [
                    {
                        "conceptId": 64572001,
                        "pt": "Disease"
                    },
                    ...
                ],
                "scg": "<<<64572001:363698007=10200004",
                "metadata": { ... }
            },
            ...
        ],
        "failed": [
            {
                "term": "Gout",
                "metadata": { ... },
                "error": "PrompterError: Failed to get a response ..."
            }
        ]
    }

"failed" is there only if a term has failed.
"""
    content: dict = {"items": []}
    for result in results:
        content["items"].append(
            {
                "term": result.term,
                "attributes": [
                    {
                        "attribute": {
                            "id": v.attribute,
                            "pt": v.attribute_term or str(v.attribute),
                        },
                        "value": {
                            "id": v.value,
                            "pt": v.value_term or str(v.value),
                        },
                    }
                    for v in result.values
                ],
                "proximal_ancestors": [
                    {"conceptId": k, "pt": v}
                    for k, v in result.ancestors.items()
                ],
                "scg": result.scg,
                "metadata": result.metadata,
            }
        )
    if failures:
        content["failed"] = [
            {
                "term": term.term,
                "metadata": term.metadata,
                "error": _error(term),
            }
            for term in failures
        ]
    return json.dumps(content, indent=2)
