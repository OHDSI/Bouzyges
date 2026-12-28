"""The ox of the start screen, ploughing terms into concept identifiers."""

from importlib import resources

from PyQt6 import QtCore, QtGui, QtWidgets

FRAMES_FILE = "frames_snomed.txt"
DELAY_MS = 180
# The colours of a Linux console, whatever the theme
FOREGROUND = QtGui.QColor("#aaaaaa")
BACKGROUND = QtGui.QColor("#000000")
PADDING = 8
# The art is not made smaller than this to fit
MIN_POINT_SIZE = 6.0


def load_frames() -> list[list[str]]:
    """The frames, each a list of equally long lines of ASCII."""
    path = resources.files("bouzyges") / "gui" / FRAMES_FILE
    text = path.read_text(encoding="ascii")
    return [f.split("\n") for f in text.removesuffix("\n").split("\n%%\n")]


class AsciiAnimation(QtWidgets.QWidget):
    """\
Plays the frames while it can be seen, in the fixed font of the system. The
font is made smaller if the art would not fit otherwise: it is never wrapped
or cut.
"""

    def __init__(self) -> None:
        super().__init__()
        self.frames = load_frames()
        self.frame = 0
        self.rows = len(self.frames[0])
        self.columns = len(self.frames[0][0])
        fixed = QtGui.QFontDatabase.SystemFont.FixedFont
        self.system_font = QtGui.QFontDatabase.systemFont(fixed)
        # The size may have been given in pixels
        self.system_font.setPointSizeF(
            QtGui.QFontInfo(self.system_font).pointSizeF()
        )
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(DELAY_MS)
        self.timer.timeout.connect(self.advance)
        # It asks for little and takes what is free, up to its natural size:
        # a scroll area would else scroll before making the art any smaller
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Expanding,
        )
        self.setMaximumSize(self.natural_size())

    def natural_size(self) -> QtCore.QSize:
        """What a frame takes up in the font of the system."""
        return self.art_size(self.system_font)

    def art_size(self, font: QtGui.QFont) -> QtCore.QSize:
        """What a frame takes up in this font."""
        metrics = QtGui.QFontMetricsF(font)
        return QtCore.QSizeF(
            self.columns * metrics.horizontalAdvance("M") + 2 * PADDING,
            self.rows * metrics.height() + 2 * PADDING,
        ).toSize() + QtCore.QSize(1, 1)

    def fitting_font(self, size: QtCore.QSize) -> QtGui.QFont:
        """The system font, made as much smaller as `size` asks for."""
        font = QtGui.QFont(self.system_font)
        points = font.pointSizeF()
        while points > MIN_POINT_SIZE:
            needed = self.art_size(font)
            if needed.width() <= size.width():
                if needed.height() <= size.height():
                    break
            points = max(points - 0.5, MIN_POINT_SIZE)
            font.setPointSizeF(points)
        return font

    def sizeHint(self) -> QtCore.QSize:
        smallest = QtGui.QFont(self.system_font)
        smallest.setPointSizeF(
            min(MIN_POINT_SIZE, self.system_font.pointSizeF())
        )
        return self.art_size(smallest)

    def minimumSizeHint(self) -> QtCore.QSize:
        return self.sizeHint()

    def advance(self) -> None:
        self.frame = (self.frame + 1) % len(self.frames)
        self.update()

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        super().showEvent(event)
        self.timer.start()

    def hideEvent(self, event: QtGui.QHideEvent) -> None:
        self.timer.stop()
        super().hideEvent(event)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), BACKGROUND)
        font = self.fitting_font(self.size())
        painter.setFont(font)
        painter.setPen(FOREGROUND)
        metrics = QtGui.QFontMetricsF(font)
        cell = metrics.horizontalAdvance("M")
        left = (self.width() - cell * self.columns) / 2
        top = (self.height() - metrics.height() * self.rows) / 2
        # Cell by cell: a font with ligatures would fuse the strokes of the art
        for row, line in enumerate(self.frames[self.frame]):
            baseline = top + metrics.ascent() + row * metrics.height()
            for column, character in enumerate(line):
                if character != " ":
                    point = QtCore.QPointF(left + column * cell, baseline)
                    painter.drawText(point, character)
        painter.end()
