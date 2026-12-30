"""The ASCII animation of the start screen."""

import unittest
from unittest import mock

from gui_support import QtWidgets, WindowTest

from bouzyges.utils.logger import LOGGER

try:
    from PyQt6 import QtCore

    from bouzyges.gui import BouzygesWindow
    from bouzyges.gui.animation import FOREGROUND, load_frames
except ImportError:  # pragma: no cover
    QtCore = None


class AnimationTest(WindowTest):
    def setUp(self):
        super().setUp()
        self.window = BouzygesWindow(loop=None, welcome=True)
        self.addCleanup(self.window.deleteLater)
        self.addCleanup(LOGGER.removeHandler, self.window.log_display)
        self.welcome = self.window.welcome
        self.art = self.welcome.animation
        self.window.show()
        self.addCleanup(self.window.close)
        self.app.processEvents()

    def test_frames_are_of_one_shape(self):
        frames = load_frames()
        self.assertEqual(len(frames), 128)
        for frame in frames:
            self.assertEqual({len(line) for line in frame}, {72})
            self.assertEqual(len(frame), 17)

    def test_frames_follow_each_other_and_start_over(self):
        self.art.frame = len(self.art.frames) - 2
        self.art.advance()
        self.assertEqual(self.art.frame, len(self.art.frames) - 1)
        self.art.advance()
        self.assertEqual(self.art.frame, 0)

    def test_plays_only_while_in_sight(self):
        self.assertTrue(self.art.timer.isActive())
        self.welcome.new_button.click()
        self.assertFalse(self.art.timer.isActive())
        yes = QtWidgets.QMessageBox.StandardButton.Yes
        with mock.patch.object(
            QtWidgets.QMessageBox, "question", return_value=yes
        ):
            self.window.start_button.click()
        self.assertTrue(self.art.timer.isActive())
        self.window.hide()
        self.assertFalse(self.art.timer.isActive())

    def test_art_is_made_smaller_rather_than_cut(self):
        natural = self.art.natural_size()
        system = self.art.system_font.pointSizeF()
        self.assertEqual(self.art.fitting_font(natural).pointSizeF(), system)
        for size in (
            QtCore.QSize(natural.width() * 2, natural.height() * 2),
            QtCore.QSize(natural.width() * 3 // 4, natural.height()),
            QtCore.QSize(natural.width(), natural.height() * 3 // 4),
        ):
            with self.subTest(size=size):
                font = self.art.fitting_font(size)
                self.assertLessEqual(font.pointSizeF(), system)
                needed = self.art.art_size(font)
                self.assertLessEqual(needed.width(), size.width())
                self.assertLessEqual(needed.height(), size.height())

    def test_grey_on_black(self):
        image = self.art.grab().toImage()
        self.assertEqual(image.pixelColor(0, 0).name(), "#000000")
        brightest = max(
            image.pixelColor(x, y).lightness()
            for x in range(image.width())
            for y in range(image.height())
        )
        self.assertGreater(brightest, 0)
        self.assertLessEqual(brightest, FOREGROUND.lightness())

    def test_cards_are_in_sight_at_every_size(self):
        for size in ((980, 800), (1, 1)):
            with self.subTest(size=size):
                self.window.resize(*size)
                self.app.processEvents()
                self.assertEqual(self.welcome.verticalScrollBar().maximum(), 0)
                self.assertEqual(
                    self.welcome.horizontalScrollBar().maximum(), 0
                )


if __name__ == "__main__":
    unittest.main()
