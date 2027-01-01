"""The text of the output files, and putting them on disk."""

import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from bouzyges.file_io import (
    FORMATS,
    Finished,
    Rendered,
    remove_stale,
    render,
    save,
)
from bouzyges.history import Ref, Value
from bouzyges.parameters import IOParameters

ATTR, VALUE, ANCHOR, OTHER = 363698007, 10200004, 64572001, 116676008
PAIR = Value(ATTR, VALUE, "Finding site", "Liver structure")


def io_params(sep=",", quoting=0) -> IOParameters:
    return IOParameters(file="unused", sep=sep, quoting=quoting)


def result(
    term="Liver abscess",
    anchors=(Ref(ANCHOR, "Disease"),),
    values=(PAIR,),
    vocab="SRC",
    code="C1",
) -> Finished:
    return Finished(term, vocab, code, anchors, values)


def failure(term="Gout") -> Finished:
    return Finished(term, "SRC", "C9", error="Error:\tfirst,\nsecond")


def rows(text: str, sep=",", **options) -> list[list[str]]:
    return list(csv.reader(io.StringIO(text), delimiter=sep, **options))


class TestFormats(unittest.TestCase):
    def test_formats_listed(self):
        self.assertEqual(FORMATS, ("SCG", "CRS", "JSON"))

    def test_unknown_format_is_refused(self):
        with self.assertRaises(NotImplementedError):
            render([], "XML", io_params())  # type: ignore[arg-type]


class TestJson(unittest.TestCase):
    def content(self, *terms) -> dict:
        rendered = render(terms, "JSON", io_params())
        self.assertIsNone(rendered.failures)
        return json.loads(rendered.main)

    def test_item_shape(self):
        content = self.content(result())
        self.assertEqual(
            content,
            {
                "items": [
                    {
                        "term": "Liver abscess",
                        "attributes": [
                            {
                                "attribute": {
                                    "id": ATTR,
                                    "pt": "Finding site",
                                },
                                "value": {
                                    "id": VALUE,
                                    "pt": "Liver structure",
                                },
                            }
                        ],
                        "proximal_ancestors": [
                            {"conceptId": ANCHOR, "pt": "Disease"}
                        ],
                        "scg": f"<<<{ANCHOR}:{ATTR}={VALUE}",
                        "metadata": {"vocab": "SRC", "code": "C1"},
                    }
                ]
            },
        )

    def test_failures_are_kept_apart_from_results(self):
        content = self.content(failure(), result(values=()), failure("Cough"))
        self.assertEqual(len(content["items"]), 1)
        self.assertEqual(content["items"][0]["scg"], f"<<<{ANCHOR}")
        self.assertEqual(
            [(f["term"], f["error"]) for f in content["failed"]],
            [
                ("Gout", "Error: first, second"),
                ("Cough", "Error: first, second"),
            ],
        )


class TestScg(unittest.TestCase):
    def test_row_content(self):
        text = render([result()], "SCG", io_params()).main
        header, row = rows(text)
        record = dict(zip(header, row))
        self.assertEqual(header[:3], ["vocab", "code", "term"])
        self.assertEqual(row[:3], ["SRC", "C1", "Liver abscess"])
        self.assertEqual(record[str(ATTR)], str(VALUE))
        self.assertEqual(record["scg"], f"<<<{ANCHOR}:{ATTR}={VALUE}")
        self.assertEqual(
            json.loads(record["ancestors_json"]),
            [{"conceptId": ANCHOR, "pt": "Disease"}],
        )
        self.assertEqual(record["ancestors_scg"], f"<<< {ANCHOR} |Disease|")

    def test_unnamed_ancestor_is_unknown(self):
        text = render(
            [result(anchors=(Ref(ANCHOR),))], "SCG", io_params("Tab")
        ).main
        header, row = rows(text, "\t")
        self.assertIn("|Unknown|", dict(zip(header, row))["ancestors_scg"])

    def test_rows_align_when_attributes_differ(self):
        other = Value(OTHER, VALUE)
        terms = [
            result("a"),
            result("b", values=(other,)),
            result("c", values=()),
            result("d", values=(other, PAIR)),
        ]
        header, *table = rows(render(terms, "SCG", io_params()).main)
        self.assertEqual({len(row) for row in table}, {len(header)})
        records = [dict(zip(header, row)) for row in table]
        self.assertEqual(
            [(r["term"], r[str(ATTR)], r[str(OTHER)]) for r in records],
            [
                ("a", str(VALUE), ""),
                ("b", "", str(VALUE)),
                ("c", "", ""),
                ("d", str(VALUE), str(VALUE)),
            ],
        )

    def test_failures_go_to_a_table_of_their_own(self):
        for quoting in (0, 3):
            with self.subTest(quoting=quoting):
                rendered = render(
                    [failure()], "SCG", io_params(quoting=quoting)
                )
                self.assertIsNone(rendered.main)
                self.assertEqual(
                    rows(rendered.failures, quoting=quoting, escapechar="\\"),
                    [
                        ["vocab", "code", "term", "error"],
                        ["SRC", "C9", "Gout", "Error: first, second"],
                    ],
                )


class TestConceptRelationship(unittest.TestCase):
    def test_one_row_per_ancestor(self):
        term = result(anchors=(Ref(ANCHOR), Ref(OTHER)))
        text = render([term], "CRS", io_params(), "2001-02-03").main
        header, *table = rows(text)
        records = [dict(zip(header, r)) for r in table]
        self.assertEqual(
            [r["concept_code_2"] for r in records],
            [str(ANCHOR), str(OTHER)],
        )
        for record in records:
            self.assertEqual(record["concept_code_1"], "C1")
            self.assertEqual(record["vocabulary_id_1"], "SRC")
            self.assertEqual(record["vocabulary_id_2"], "SNOMED")
            self.assertEqual(record["relationship_id"], "Is a")
            self.assertEqual(record["valid_start_date"], "2001-02-03")
            self.assertEqual(record["valid_end_date"], "2099-12-31")
            self.assertEqual(record["invalid_reason"], "")

    def test_results_without_ancestors_or_metadata_are_skipped(self):
        terms = [
            result("no anchors", anchors=()),
            result("no vocab", vocab=None),
            result("no code", code=None),
            result("good", code="C9"),
        ]
        with self.assertLogs("Bouzyges.CRS", "WARNING") as logs:
            text = render(terms, "CRS", io_params()).main
        header, *table = rows(text)
        self.assertEqual(
            [r[header.index("concept_code_1")] for r in table], ["C9"]
        )
        self.assertEqual(len(logs.records), 3)


class TestFiles(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.path = self.directory / "out.csv"
        self.failed = self.directory / "out.failed.csv"

    def test_failures_are_saved_next_to_the_output(self):
        save(Rendered("a\n", "b\n"), str(self.path))
        self.assertEqual(
            (self.path.read_text(), self.failed.read_text()), ("a\n", "b\n")
        )

    def test_files_with_nothing_to_hold_are_removed(self):
        self.path.write_text("old")
        self.failed.write_text("old")
        remove_stale(Rendered(None), str(self.path), table=True)
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_interrupted_write_keeps_the_previous_file(self):
        self.path.write_text("old")
        with mock.patch("os.replace", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                save(Rendered("new"), str(self.path))
        self.assertEqual(self.path.read_text(), "old")


if __name__ == "__main__":
    unittest.main()
