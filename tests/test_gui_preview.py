"""The preview of the input file."""

import unittest

from gui_support import WindowTest

try:
    from bouzyges.gui.pages.inputs import PREVIEW_BYTES, PREVIEW_ROWS
except ImportError:  # pragma: no cover
    PREVIEW_BYTES = PREVIEW_ROWS = 0


class PreviewTest(WindowTest):
    def setUp(self):
        super().setUp()
        self.window = self.open_window()

    def test_preview_of_a_short_file(self):
        self.input.write_text(
            "vocab\tcode\tterm\nv\t1\tasthma\n", encoding="utf-8"
        )
        self.window.refresh()
        page = self.window.inputs
        self.assertEqual(page.table.item(0, 2).text(), "asthma")
        self.assertEqual(page.contents.text(), "1 terms in the file.")

    def test_preview_stops_at_the_row_limit(self):
        self.input.write_text(
            "vocab\tcode\tterm\n" + "v\t1\tasthma\n" * 500, encoding="utf-8"
        )
        self.window.refresh()
        page = self.window.inputs
        self.assertEqual(page.table.rowCount(), PREVIEW_ROWS)
        self.assertIn("first 50 rows", page.contents.text())
        self.assertEqual(page.summary(), str(self.input))

    def test_preview_stops_at_the_byte_limit(self):
        # Quoted values of two lines each, so that the cut splits one
        row = 'v\t1\t"' + "x" * 4000 + "\n" + "y" * 4000 + '"\n'
        self.input.write_text(
            "vocab\tcode\tterm\n" + row * 40, encoding="utf-8"
        )
        self.window.refresh()
        page = self.window.inputs
        self.assertEqual(page.problems(), [])
        self.assertEqual(page.table.rowCount(), PREVIEW_BYTES // len(row))


if __name__ == "__main__":
    unittest.main()
