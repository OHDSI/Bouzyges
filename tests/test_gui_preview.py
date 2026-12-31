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

    def test_missing_columns_are_warned_about(self):
        self.input.write_text("vocab,code,term\n", encoding="utf-8")
        self.window.refresh()
        page = self.window.inputs
        self.assertTrue(page.column_warning.isVisibleTo(page))
        self.assertIn("vocab, code, term", page.column_warning.text())

    def test_required_columns_are_bold(self):
        self.input.write_text("code\tnote\tterm\tvocab\n", encoding="utf-8")
        self.window.refresh()
        table = self.window.inputs.table
        self.assertEqual(
            [table.horizontalHeaderItem(x).font().bold() for x in range(4)],
            [True, False, True, True],
        )
        self.assertFalse(
            self.window.inputs.column_warning.isVisibleTo(self.window.inputs)
        )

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

    def test_repeated_code_beyond_the_preview_is_a_problem(self):
        rows = "".join(f"v\t{i}\tasthma\n" for i in range(PREVIEW_ROWS + 5))
        self.input.write_text(
            f"vocab\tcode\tterm\n{rows}v\t0\tgout\n", encoding="utf-8"
        )
        self.window.refresh()
        page = self.window.inputs
        [problem] = page.problems()
        self.assertIn("vocab 'v' code '0'", problem)
        self.assertTrue(page.preview_box.isVisibleTo(page))
        self.assertFalse(self.window.review.run_button.isEnabled())

        self.input.write_text(f"vocab\tcode\tterm\n{rows}", encoding="utf-8")
        self.window.refresh()
        self.assertEqual(page.problems(), [])


if __name__ == "__main__":
    unittest.main()
