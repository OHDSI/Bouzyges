import io
import unittest

import pandas as pd
from frozendict import frozendict

from bouzyges.file_io import FileReader
from bouzyges.file_io.reader import read_table
from bouzyges.parameters import InputParameters
from bouzyges.utils.exceptions import InputError


class TestFileReader(unittest.TestCase):
    def setUp(self) -> None:
        self.row = pd.Series(
            {
                "vocab": "ICD-42",
                "code": 123456,
                "term": "Test term",
                "foo": "Test context",
                "bar": "Another context",
            }
        )
        return super().setUp()

    def test_empty_cells_are_no_context(self):
        self.row["foo"] = float("nan")  # What pandas reads an empty cell as
        portrait = FileReader._portrait_from_row(self.row)
        self.assertEqual(list(portrait.context), ["Another context"])

    def test_parse(self):
        portrait = FileReader._portrait_from_row(self.row)
        self.assertEqual(portrait.source_term, "Test term")
        self.assertIsNot(portrait.context, None)
        self.assertEqual(
            set(portrait.context),  # type: ignore
            {"Test context", "Another context"},
        )
        self.assertEqual(
            portrait.metadata, frozendict(vocab="ICD-42", code="123456")
        )


class TestUniqueCodes(unittest.TestCase):
    def parse(self, *rows: str, header="vocab,code,term,note,other"):
        reader = FileReader(InputParameters(file="terms.csv"))
        text = "\n".join([header, *rows])
        reader.content = read_table(io.BytesIO(text.encode()))
        return reader.parse()

    def assert_refused(self, *rows: str) -> str:
        with self.assertRaises(InputError) as refusal:
            self.parse(*rows)
        return str(refusal.exception)

    def test_rows_differing_in_any_column_are_refused(self):
        for second in (
            "A,1,Cough,x,",
            "A,1,Gout,y,",
            "A,1,Gout,x,y",
            # The same value, as context of another column
            "A,1,Gout,,x",
        ):
            with self.subTest(second=second):
                message = self.assert_refused("A,1,Gout,x,", second)
                self.assertIn("vocab 'A' code '1'", message)
                self.assertIn("terms.csv", message)

    def test_each_offending_code_is_named_once(self):
        message = self.assert_refused(
            "A,1,a,,",
            "A,1,b,,",
            "A,1,c,,",
            "A,2,d,,",
            "B,3,e,,",
            "B,3,f,,",
        )
        self.assertEqual(message.count("code '1'"), 1)
        self.assertIn("vocab 'B' code '3'", message)
        self.assertNotIn("code '2'", message)

    def test_long_list_of_codes_is_cut(self):
        rows = [f"A,{i},{term},," for i in range(12) for term in "ab"]
        self.assertIn("and 2 more", self.assert_refused(*rows))

    def test_empty_code_is_refused(self):
        for row in ("A,,a,,", "A,  ,a,,", 'A,"",a,,', "A"):
            with self.subTest(row=row):
                message = self.assert_refused("A,1,b,,", row)
                self.assertIn("code is empty in data row(s) 2", message)

    def test_codes_that_read_as_missing_values_are_kept(self):
        codes = ["NA", "nan", "null", "None", "007"]
        portraits = self.parse(*(f"A,{code},a,," for code in codes))
        self.assertEqual([p.metadata["code"] for p in portraits], codes)

    def test_empty_vocab_is_refused(self):
        for row in (",2,a,,", "  ,2,a,,", '"",2,a,,'):
            with self.subTest(row=row):
                message = self.assert_refused("A,1,b,,", row)
                self.assertIn("vocab is empty in data row(s) 2", message)

    def test_missing_vocab_cell_is_refused(self):
        with self.assertRaises(InputError) as refusal:
            self.parse("1,a,A", "2,b", header="code,term,vocab")
        self.assertIn("vocab is empty in data row(s) 2", str(refusal.exception))

    def test_vocabularies_that_read_as_missing_values_are_kept(self):
        vocabs = ["NA", "nan", "null", "None"]
        portraits = self.parse(*(f"{vocab},1,a,," for vocab in vocabs))
        self.assertEqual([p.metadata["vocab"] for p in portraits], vocabs)

    def test_exact_duplicates_and_other_vocabularies_are_accepted(self):
        portraits = self.parse(
            "A,1,Gout,x,", "A,1,Gout,x,", "B,1,Gout,x,", "A,2,Gout,x,"
        )
        self.assertEqual(len(portraits), 4)
        self.assertEqual(len({p.job_id for p in portraits}), 3)
