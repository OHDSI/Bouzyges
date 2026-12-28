import unittest

import pandas as pd
from frozendict import frozendict

from bouzyges.file_io import FileReader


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
