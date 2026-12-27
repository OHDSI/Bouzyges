"""The repository of the Editorial Guide, as set in the window."""

import unittest

from gui_support import WindowTest

from bouzyges.parameters import PARAMS
from bouzyges.parameters.defaults import DEFAULT_GUIDE_REPOSITORY


class GuideRepositoryTest(WindowTest):
    def setUp(self):
        super().setUp()
        self.window = self.open_window()
        self.repository = self.window.guide.repo_input

    def test_malformed_guide_repository(self):
        self.repository.setText("not a repository")
        self.assertFalse(self.window.is_marked_valid(self.window.guide))

    def test_address_of_the_guide_repository(self):
        self.repository.setText("https://github.com/me/guide.git")
        self.assertEqual(PARAMS.api.editorial_guide_repo, "me/guide")
        self.repository.setText("")
        self.assertEqual(
            PARAMS.api.editorial_guide_repo, DEFAULT_GUIDE_REPOSITORY
        )


if __name__ == "__main__":
    unittest.main()
