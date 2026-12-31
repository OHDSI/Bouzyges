from __future__ import annotations

import datetime
import json
import logging
import os
from typing import (
    Callable,
    Iterable,
    Coroutine,
)

import pandas as pd
from bouzyges.models import FailedTerm, SemanticPortrait, WrappedResult
from bouzyges.parameters import IOParameters
from bouzyges.snomed import SnomedAPI
from bouzyges.utils.constants import CSV_SEPARATORS
from bouzyges.utils.exceptions import BouzygesError
from bouzyges.utils.logger import LOGGER
from bouzyges.utils.types import (
    SCTID,
    Json,
    OutFormat,
)


class FileWriter:
    """\
A class to write resulting files.
"""

    def __init__(
        self,
        path: str,
        write_parameters: IOParameters,
        append: bool,
        format: OutFormat = "SCG",
        logger: logging.Logger = LOGGER,
    ) -> None:
        self.logger = logger.getChild(self.__class__.__name__)
        self.path = path
        self.content: pd.DataFrame | Json | None = None
        self.write_parameters = write_parameters
        self.append = append
        self.format = format

        self.write_chosen: Callable[
            [Iterable[WrappedResult], SnomedAPI], Coroutine
        ]
        match format:
            case "SCG":
                self.write_chosen = self.to_snomed_compositional_grammar
            case "CRS":
                self.write_chosen = self.to_concept_relationship_stage
            case "JSON":
                self.write_chosen = self.to_json
            case "history_only":
                self.write_chosen = self._write_nothing
            case _:
                raise NotImplementedError

    @staticmethod
    def get_formats() -> list[OutFormat]:
        return ["SCG", "CRS", "JSON"]

    async def _write_nothing(
        self, results: Iterable[WrappedResult], snomed: SnomedAPI
    ) -> None:
        """The results are only in the history, to be exported later."""

    @property
    def failures_path(self) -> str:
        """\
Where failed terms go: into the JSON output itself, or else into a table next
to the output, as neither CSV format has room for them.
"""
        if self.format == "JSON":
            return self.path
        stem, extension = os.path.splitext(self.path)
        return f"{stem}.failed{extension}"

    def write_failures(self, failures: Iterable[FailedTerm]) -> None:
        """\
Record the terms that have no result, appending like results are.
"""
        if self.format == "history_only":
            return
        rows = [
            {
                "term": failure.portrait.source_term,
                "metadata": dict(failure.portrait.metadata),
                "error": " ".join(failure.error.split()),
            }
            for failure in failures
        ]
        if self.format == "JSON":
            content = self._read_json()
            content.setdefault("failed", []).extend(rows)
            self._save_json(content)
            return

        self.content = pd.DataFrame(
            [
                {
                    "vocab": row["metadata"].get("vocab"),
                    "code": row["metadata"].get("code"),
                    "term": row["term"],
                    "error": row["error"],
                }
                for row in rows
            ]
        )
        # Errors may hold separators, whatever the quoting
        self._write_csv(self.failures_path, escapechar="\\")

    def remove_failure(self, portrait: SemanticPortrait) -> None:
        """\
Drop the oldest record of `portrait` as a failed term, before the outcome of
another attempt takes its place.
"""
        if self.format == "history_only":
            return
        if self.format == "JSON":
            content = self._read_json()
            failed = content.get("failed", [])
            row = {
                "term": portrait.source_term,
                "metadata": dict(portrait.metadata),
            }
            for index, entry in enumerate(failed):
                if {k: entry[k] for k in row} == row:
                    del failed[index]
                    if not failed:
                        del content["failed"]
                    self._save_json(content)
                    return
            return

        path = self.failures_path
        if not os.path.exists(path):
            return
        options = self._csv_options(escapechar="\\")
        rows = self._read_rows(path, options)
        matches = rows.index[
            (rows["vocab"] == str(portrait.metadata.get("vocab", "")))
            & (rows["code"] == str(portrait.metadata.get("code", "")))
            & (rows["term"] == portrait.source_term)
        ]
        if matches.empty:
            return
        rows = rows.drop(matches[0])
        if rows.empty:
            os.remove(path)
            return
        self._replace_rows(path, rows, options)

    def remove_result(
        self, portrait: SemanticPortrait, previous_scg: str | None
    ) -> None:
        """\
Drop what was written about `portrait` as a result since rejected, before the
outcome of another attempt takes its place.
"""
        if self.format == "history_only" or not os.path.exists(self.path):
            return
        if self.format == "JSON":
            content = self._read_json()
            row = {
                "term": portrait.source_term,
                "metadata": dict(portrait.metadata),
            }
            content["items"] = [
                entry
                for entry in content["items"]
                if {k: entry[k] for k in row} != row
            ]
            self._save_json(content)
            return

        options = self._csv_options(escapechar=None)
        rows = self._read_rows(self.path, options)
        if self.format == "CRS":
            # Without them it was not written
            matches = (
                rows["vocabulary_id_1"] == str(portrait.metadata.get("vocab"))
            ) & (rows["concept_code_1"] == str(portrait.metadata.get("code")))
        else:
            # The table has no codes to tell equal terms apart
            matches = (rows["term"] == portrait.source_term) & (
                rows["scg"] == str(previous_scg)
            )
        self._replace_rows(self.path, rows[~matches], options)

    @staticmethod
    def _read_rows(path: str, options: dict) -> pd.DataFrame:
        return pd.read_csv(path, dtype=str, keep_default_na=False, **options)

    @staticmethod
    def _replace_rows(path: str, rows: pd.DataFrame, options: dict) -> None:
        rows.to_csv(f"{path}.tmp", index=False, **options)
        os.replace(f"{path}.tmp", path)

    def _csv_options(self, escapechar: str | None) -> dict:
        return {
            "sep": CSV_SEPARATORS[self.write_parameters.sep],
            "quotechar": self.write_parameters.quotechar,
            "quoting": self.write_parameters.quoting,
            "escapechar": escapechar,
        }

    def _write_csv(
        self, path: str | None = None, escapechar: str | None = None
    ) -> None:
        if self.content is None:
            raise BouzygesError("No content to write")

        if not isinstance(self.content, pd.DataFrame):
            raise BouzygesError("Content is not a DataFrame")

        self.logger.debug("Content ready")

        path = path or self.path

        content = self.content
        if content.columns.empty:
            self.logger.info(f"No rows to write to {path}")
            return

        self.logger.info(f"Writing to {path}")
        options = self._csv_options(escapechar)

        # Header only when the file is new or empty, decided at write time
        header = not (
            self.append and os.path.exists(path) and os.path.getsize(path) > 0
        )

        try:
            target, mode = path, "a" if self.append else "w"
            if not header:
                # Rows have to follow the columns that the file already has
                content = content.rename(columns=str)
                columns = self._read_header(path, options)
                if set(content.columns) <= set(columns):
                    content = content.reindex(columns=columns)
                else:
                    # A new column: write the file anew, then swap it in
                    existing = pd.read_csv(
                        path, dtype=str, keep_default_na=False, **options
                    )
                    content = pd.concat([existing, content])
                    target, mode, header = f"{path}.tmp", "w", True
            content.to_csv(
                target,
                index=False,
                header=header,
                na_rep="",
                mode=mode,
                **options,
            )
            if target != path:
                os.replace(target, path)
        except Exception as e:
            self.logger.error(f"Could not write to {path}: {e}", exc_info=e)
            raise

        self.logger.info(f"Written to {path}")

    @staticmethod
    def _read_header(path: str, options: dict) -> list[str]:
        return list(pd.read_csv(path, nrows=0, **options).columns)

    async def to_snomed_compositional_grammar(
        self, results: Iterable[WrappedResult], snomed: SnomedAPI
    ) -> None:
        """\
Write the results of term evaluation as a table of SNOMED CT Post-Coordinated
Expressions.

Does not normalize nor verify the expressions, nor considers grouping rules;
some tools like CSIRO Ontoserver can do that. Unfortunately, normalization rules
are not formally defined.
"""
        self.logger.debug("Writing to SCG format")

        # TODO: use the SNOMED server for annotations
        _ = snomed

        dicts = []
        for result in results:
            portrait, map_ = result.portrait, result.name_map
            row = {}
            row["term"] = portrait.source_term
            row.update(portrait.attributes)
            row["scg"] = portrait.to_scg()
            dicts.append(row)
            row["ancestors_json"] = json.dumps(
                [
                    {"conceptId": k, "pt": map_.get(k, "Unknown")}
                    for k in portrait.ancestor_anchors
                ]
            )
            row["ancestors_scg"] = "<<< " + " + ".join(
                f"{k} |{map_.get(k, 'Unknown')}|"
                for k in portrait.ancestor_anchors
            )
        # Objects: identifiers stay integers where other rows have none
        self.content = pd.DataFrame(dicts, dtype=object)
        self._write_csv()

    async def to_concept_relationship_stage(
        self, results: Iterable[WrappedResult], snomed: SnomedAPI
    ) -> None:
        """\
Write the results of term evaluation as a table in format of of OMOP CDM
concept_relationship table.

Warning: This is a very naive implementation and does not consider the state and
structure of SNOMED vocabulary in OMOP CDM. This will not respect actual
standard status of the concepts, version incompatibility, etc. Post-processing
WILL be required.

This will also not check for duplicates in `code` and `vocab` columns, nor any
other constraints.
"""
        self.logger.debug("Writing to CONCEPT_RELATIONSHIP_STAGE format")

        # TODO: use the SNOMED server for annotations
        _ = snomed

        dicts = []
        today = datetime.date.today().strftime("%Y-%m-%d")
        for result in results:
            portrait = result.portrait
            if not portrait.ancestor_anchors:
                self.logger.warning(
                    f"No ancestors found for {portrait.source_term}"
                )
                continue

            metadata = portrait.metadata
            if not ("code" in metadata and "vocab" in metadata):
                self.logger.warning(
                    f"Crucial metadata missing for {portrait.source_term}!"
                )
                continue

            for ancestor in portrait.ancestor_anchors:
                row = {
                    "concept_code_1": metadata["code"],
                    "vocabulary_id_1": metadata["vocab"],
                    "concept_code_2": ancestor,
                    "vocabulary_id_2": "SNOMED",
                    "relationship_id": "Is a",
                    "valid_start_date": today,
                    "valid_end_date": "2099-12-31",
                    "invalid_reason": None,
                }
                dicts.append(row)
        self.content = pd.DataFrame(dicts)
        self._write_csv()

    async def to_json(
        self, results: Iterable[WrappedResult], snomed: SnomedAPI
    ) -> None:
        """\
Write the results of term evaluation as a JSON file.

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

"failed" is written by `write_failures`, and only if a term has failed.
"""
        self.logger.debug("Writing to JSON format")
        dicts = []
        annotations: dict[SCTID, str] = {}

        for result in results:
            portrait, anchors = result.portrait, result.name_map

            # Annotate attributes
            concepts = {
                *portrait.attributes.keys(),
                *portrait.attributes.values(),
            }
            new_concepts = concepts - set(annotations)
            new_annotations = await snomed.get_concepts(new_concepts)
            annotations.update({k: v.pt for k, v in new_annotations.items()})

            attributes = []
            for k_id, v_id in portrait.attributes.items():
                attributes.append(
                    {
                        "attribute": {"id": k_id, "pt": annotations[k_id]},
                        "value": {"id": v_id, "pt": annotations[v_id]},
                    }
                )

            row = {
                "term": portrait.source_term,
                "attributes": attributes,
                "proximal_ancestors": [
                    {"conceptId": k, "pt": v} for k, v in anchors.items()
                ],
                "scg": portrait.to_scg(),
                "metadata": dict(portrait.metadata),
            }
            dicts.append(row)

        content = self._read_json()
        content["items"].extend(dicts)
        self._save_json(content)

    def _read_json(self) -> dict:
        """\
What the output already holds, if it is to be appended to.
"""
        content: dict = {"items": []}
        if self.append and os.path.exists(self.path):
            with open(self.path, "r") as f:
                content = json.load(f)
        self.logger.debug(
            f"Existing content of length {len(content['items'])} loaded"
        )
        return content

    def _save_json(self, content: dict) -> None:
        self.content = content
        self.logger.debug(f"Total content length: {len(content['items'])}")

        # Written aside and swapped in: a crash must not lose what is there
        temporary = f"{self.path}.tmp"
        try:
            with open(temporary, "w") as f:
                json.dump(self.content, f, indent=2)
            os.replace(temporary, self.path)
        except Exception as e:
            self.logger.error(
                f"Could not write to {self.path}: {e}", exc_info=e
            )
            raise

        self.logger.info(f"Written to {self.path}")
