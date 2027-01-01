"""The directory of a run, and the file named in it."""

import datetime
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pydantic

from bouzyges.file_io import create_run_directory
from bouzyges.parameters import OutputParameters


class RunDirectoryTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.parent = Path(directory.name)

    def test_named_by_two_words_and_the_date(self):
        path = Path(create_run_directory(str(self.parent)))
        self.assertTrue(path.is_dir())
        self.assertEqual(path.parent, self.parent)
        today = datetime.date.today().strftime("%Y%m%d")
        self.assertRegex(path.name, rf"^[a-z]+-[a-z-]+-{today}$")

    def test_taken_name_is_rolled_again(self):
        with mock.patch(
            "bouzyges.file_io.run_directory.generate_slug",
            side_effect=["old-owl", "old-owl", "new-newt"],
        ):
            first = create_run_directory(str(self.parent))
            second = create_run_directory(str(self.parent))
        self.assertTrue(re.search(r"old-owl-\d{8}$", first))
        self.assertTrue(re.search(r"new-newt-\d{8}$", second))

    def test_missing_parents_are_made(self):
        path = create_run_directory(str(self.parent / "absent" / "deeper"))
        self.assertTrue(os.path.isdir(path))


class OutputNameTest(unittest.TestCase):
    def test_bare_name_only(self):
        self.assertEqual(OutputParameters(file="a.csv").file, "a.csv")
        for name in ("/tmp/a.csv", "out/a.csv", "out\\a.csv", "..", " "):
            with (
                self.subTest(name),
                self.assertRaises(pydantic.ValidationError),
            ):
                OutputParameters(file=name)


if __name__ == "__main__":
    unittest.main()
