import csv
import datetime
import json
import os
import tempfile
import unittest
from unittest import mock

from frozendict import frozendict

from bouzyges.file_io import FileWriter
from bouzyges.models import FailedTerm, SemanticPortrait, WrappedResult
from bouzyges.parameters import IOParameters
from tests.fakes import HierarchyBackend, make_concept
from bouzyges.utils.exceptions import BouzygesError
from bouzyges.utils.types import SCTID

ATTR, VALUE, ANCHOR = SCTID(363698007), SCTID(10200004), SCTID(64572001)


def io_params(sep=",") -> IOParameters:
    return IOParameters(file="unused", sep=sep, quotechar='"', quoting=0)


def make_result(
    term="Liver abscess",
    anchors=(ANCHOR,),
    attributes=((ATTR, VALUE),),
    metadata=None,
    names=None,
) -> WrappedResult:
    portrait = SemanticPortrait(
        term, metadata=frozendict(metadata or {"code": "C1", "vocab": "SRC"})
    )
    portrait.ancestor_anchors = set(anchors)
    portrait.attributes = dict(attributes)
    return WrappedResult(
        portrait, names if names is not None else {ANCHOR: "Disease"}
    )


def make_snomed() -> HierarchyBackend:
    return HierarchyBackend(
        [make_concept(ATTR), make_concept(VALUE), make_concept(ANCHOR)]
    )


class WriterCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = os.path.join(tmp.name, "out")
        self.snomed = make_snomed()
        self.addAsyncCleanup(self.snomed.async_client.aclose)

    def writer(self, fmt, append=False, sep=",") -> FileWriter:
        return FileWriter(self.path, io_params(sep), append=append, format=fmt)

    def read_json(self):
        with open(self.path) as f:
            return json.load(f)

    def read_rows(self, delimiter=","):
        with open(self.path, newline="") as f:
            return list(csv.reader(f, delimiter=delimiter))


class TestFormats(unittest.TestCase):
    def test_formats_listed(self):
        self.assertEqual(FileWriter.get_formats(), ["SCG", "CRS", "JSON"])

    def test_unknown_format_is_refused(self):
        with self.assertRaises(NotImplementedError):
            FileWriter("x", io_params(), append=False, format="XML")  # type: ignore[arg-type]

    def test_writing_nothing_is_an_error(self):
        writer = FileWriter("x", io_params(), append=False)
        with self.assertRaises(BouzygesError):
            writer._write_csv()


class TestJsonOutput(WriterCase):
    async def test_item_shape(self):
        await self.writer("JSON").write_chosen([make_result()], self.snomed)
        (item,) = self.read_json()["items"]
        self.assertEqual(item["term"], "Liver abscess")
        self.assertEqual(
            item["attributes"],
            [
                {
                    "attribute": {"id": ATTR, "pt": f"pt{ATTR}"},
                    "value": {"id": VALUE, "pt": f"pt{VALUE}"},
                }
            ],
        )
        self.assertEqual(
            item["proximal_ancestors"], [{"conceptId": ANCHOR, "pt": "Disease"}]
        )
        self.assertEqual(item["scg"], f"<<<{ANCHOR}:{ATTR}={VALUE}")
        self.assertEqual(item["metadata"], {"code": "C1", "vocab": "SRC"})

    async def test_many_results_in_order(self):
        results = [make_result("first"), make_result("second", attributes=())]
        await self.writer("JSON").write_chosen(results, self.snomed)
        items = self.read_json()["items"]
        self.assertEqual([i["term"] for i in items], ["first", "second"])
        self.assertEqual(items[1]["attributes"], [])
        self.assertEqual(items[1]["scg"], f"<<<{ANCHOR}")

    async def test_annotations_are_fetched_once_per_concept(self):
        results = [make_result("a"), make_result("b")]
        await self.writer("JSON").write_chosen(results, self.snomed)
        self.assertEqual(sorted(self.snomed.fetched), sorted([ATTR, VALUE]))

    async def test_append_extends_existing_items(self):
        await self.writer("JSON").write_chosen(
            [make_result("first")], self.snomed
        )
        await self.writer("JSON", append=True).write_chosen(
            [make_result("second")], self.snomed
        )
        self.assertEqual(
            [i["term"] for i in self.read_json()["items"]], ["first", "second"]
        )

    async def test_append_to_missing_file_creates_it(self):
        await self.writer("JSON", append=True).write_chosen(
            [make_result("only")], self.snomed
        )
        self.assertEqual(
            [i["term"] for i in self.read_json()["items"]], ["only"]
        )

    async def test_no_append_overwrites(self):
        await self.writer("JSON").write_chosen(
            [make_result("first")], self.snomed
        )
        await self.writer("JSON").write_chosen(
            [make_result("second")], self.snomed
        )
        self.assertEqual(
            [i["term"] for i in self.read_json()["items"]], ["second"]
        )


class TestAtomicJson(WriterCase):
    async def test_interrupted_write_keeps_the_previous_results(self):
        await self.writer("JSON").write_chosen([make_result()], self.snomed)
        with mock.patch("json.dump", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                await self.writer("JSON").write_chosen(
                    [make_result()], self.snomed
                )
        self.assertEqual(len(self.read_json()["items"]), 1)


class TestScgOutput(WriterCase):
    async def test_row_content(self):
        await self.writer("SCG").write_chosen([make_result()], self.snomed)
        header, row = self.read_rows()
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

    async def test_unnamed_ancestor_is_unknown(self):
        await self.writer("SCG").write_chosen(
            [make_result(names={})], self.snomed
        )
        header, row = self.read_rows()
        self.assertIn("|Unknown|", dict(zip(header, row))["ancestors_scg"])

    async def test_separator_follows_parameters(self):
        await self.writer("SCG", sep="Tab").write_chosen(
            [make_result()], self.snomed
        )
        header, _ = self.read_rows("\t")
        self.assertIn("scg", header)

    # Workers append one result at a time, and every append writes a header
    # row again, so a file collected that way is not a valid table
    async def test_appending_does_not_repeat_the_header(self):
        for term in ("a", "b"):
            await self.writer("SCG", append=True).write_chosen(
                [make_result(term)], self.snomed
            )
        rows = self.read_rows()
        self.assertEqual([r[2] for r in rows], ["term", "a", "b"])

    async def test_appended_rows_align_when_attributes_differ(self):
        other = SCTID(116676008)
        results = [
            make_result("a"),
            make_result("b", attributes=((other, VALUE),)),
            make_result("c", attributes=()),
            make_result("d", attributes=((other, VALUE), (ATTR, VALUE))),
        ]
        for result in results:
            await self.writer("SCG", append=True).write_chosen(
                [result], self.snomed
            )
        header, *rows = self.read_rows()
        self.assertEqual({len(row) for row in rows}, {len(header)})
        records = [dict(zip(header, row)) for row in rows]
        self.assertEqual(
            [(r["term"], r[str(ATTR)], r[str(other)]) for r in records],
            [
                ("a", str(VALUE), ""),
                ("b", "", str(VALUE)),
                ("c", "", ""),
                ("d", str(VALUE), str(VALUE)),
            ],
        )
        for record, result in zip(records, results):
            self.assertEqual(record["scg"], result.portrait.to_scg())


class TestConceptRelationshipOutput(WriterCase):
    async def test_one_row_per_ancestor(self):
        other = SCTID(123456)
        result = make_result(anchors=(ANCHOR, other))
        before = datetime.date.today().strftime("%Y-%m-%d")
        await self.writer("CRS").write_chosen([result], self.snomed)
        after = datetime.date.today().strftime("%Y-%m-%d")
        header, *rows = self.read_rows()
        records = [dict(zip(header, r)) for r in rows]
        self.assertEqual(
            sorted(r["concept_code_2"] for r in records),
            sorted([str(ANCHOR), str(other)]),
        )
        for record in records:
            self.assertEqual(record["concept_code_1"], "C1")
            self.assertEqual(record["vocabulary_id_1"], "SRC")
            self.assertEqual(record["vocabulary_id_2"], "SNOMED")
            self.assertEqual(record["relationship_id"], "Is a")
            self.assertIn(record["valid_start_date"], {before, after})
            self.assertEqual(record["valid_end_date"], "2099-12-31")
            self.assertEqual(record["invalid_reason"], "")

    async def test_results_without_ancestors_or_metadata_are_skipped(self):
        results = [
            make_result("no anchors", anchors=()),
            make_result("no vocab", metadata={"code": "C2"}),
            make_result("no code", metadata={"vocab": "SRC"}),
            make_result("good", metadata={"code": "C9", "vocab": "SRC"}),
        ]
        with self.assertLogs("Bouzyges.FileWriter", "WARNING") as logs:
            await self.writer("CRS").write_chosen(results, self.snomed)
        header, *rows = self.read_rows()
        self.assertEqual(
            [r[header.index("concept_code_1")] for r in rows], ["C9"]
        )
        self.assertEqual(len(logs.records), 3)


class TestFailures(WriterCase):
    def failure(self, term="Gout") -> FailedTerm:
        portrait = SemanticPortrait(
            term, metadata=frozendict({"code": "C9", "vocab": "SRC"})
        )
        return FailedTerm(portrait, "Error:\tfirst,\nsecond")

    async def test_json_keeps_failures_apart_from_results(self):
        writer = self.writer("JSON", append=True)
        writer.write_failures([self.failure()])
        await writer.write_chosen([make_result()], self.snomed)
        writer.write_failures([self.failure("Cough")])
        content = self.read_json()
        self.assertEqual(len(content["items"]), 1)
        self.assertEqual(
            [f["term"] for f in content["failed"]], ["Gout", "Cough"]
        )

    async def test_csv_failures_go_to_a_table_of_their_own(self):
        for quoting in (0, 3):
            with self.subTest(quoting=quoting):
                params = IOParameters(file="unused", sep=",", quoting=quoting)
                path = f"{self.path}{quoting}.csv"
                writer = FileWriter(path, params, append=True)
                writer.write_failures([self.failure()])
                writer.write_failures([self.failure()])
                self.assertEqual(
                    writer.failures_path, f"{self.path}{quoting}.failed.csv"
                )
                self.assertFalse(os.path.exists(path))
                with open(writer.failures_path, newline="") as f:
                    rows = list(csv.reader(f, quoting=quoting, escapechar="\\"))
                self.assertEqual(rows[0], ["vocab", "code", "term", "error"])
                self.assertEqual(
                    rows[1:],
                    [["SRC", "C9", "Gout", "Error: first, second"]] * 2,
                )


class TestRemoveResult(WriterCase):
    async def test_scg_drops_the_row_of_the_code_only(self):
        # Equal but for the code
        results = [
            make_result(metadata={"code": code, "vocab": "SRC"})
            for code in ("C1", "C2")
        ]
        await self.writer("SCG", append=True).write_chosen(results, self.snomed)

        # Again, as after a crash between removal and write
        for _ in range(2):
            self.writer("SCG", append=True).remove_result(results[0].portrait)
            self.assertEqual(
                [row[1] for row in self.read_rows()], ["code", "C2"]
            )


if __name__ == "__main__":
    unittest.main()
