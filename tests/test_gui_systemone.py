"""The System One step of the window."""

import os
import unittest

from gui_support import WindowTest

from bouzyges.parameters import PARAMS


class SystemOneStepTest(WindowTest):
    def setUp(self):
        super().setUp()
        os.environ["OPENAI_API_KEY"] = "key"
        self.window = self.open_window()
        self.page = self.window.systemone

    def test_off_by_default_and_needs_no_key(self):
        self.assertFalse(PARAMS.s1.enabled)
        self.assertFalse(self.page.settings.isVisibleTo(self.page))
        self.assertEqual(self.page.problems(), [])

    def test_settings_are_written(self):
        self.page.enabled.setChecked(True)
        self.assertTrue(self.page.settings.isVisibleTo(self.page))
        self.assertEqual(self.page.problems(), ["S1_API_KEY is not set."])
        self.assertFalse(self.window.review.run_button.isEnabled())

        os.environ["S1_API_KEY"] = "key"
        self.page.endpoint.setText("http://s1.test/v1/systemone")
        self.page.model_input.setText("typesafe/jev-1.14")
        self.page.thresholds["noul_accept"].setValue(0.9)
        self.assertEqual(PARAMS.s1.endpoint, "http://s1.test/v1/systemone")
        self.assertEqual(PARAMS.s1.model, "typesafe/jev-1.14")
        self.assertEqual(PARAMS.s1.noul_accept, 0.9)
        self.assertEqual(self.page.problems(), [])
        self.assertIn("jev-1.14", self.page.summary())

    def test_thresholds_out_of_order_block_the_run(self):
        os.environ["S1_API_KEY"] = "key"
        self.page.enabled.setChecked(True)
        self.page.thresholds["noul_accept"].setValue(0.1)
        self.assertEqual(len(self.page.problems()), 1)


if __name__ == "__main__":
    unittest.main()
