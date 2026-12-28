"""The start screen: set up a new run, or resume an earlier one."""

from importlib import resources

from PyQt6 import QtCore, QtGui, QtWidgets

from .widgets import heading, hint

COLUMN_WIDTH = 560
ICON_SIZE = 72


def _logo() -> QtGui.QPixmap:
    """The icon as a rounded tile: it has a white background of its own."""
    source = QtGui.QPixmap(str(resources.files("bouzyges") / "icon.png"))
    logo = QtGui.QPixmap(ICON_SIZE, ICON_SIZE)
    logo.fill(QtCore.Qt.GlobalColor.transparent)
    painter = QtGui.QPainter(logo)
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    painter.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform)
    outline = QtGui.QPainterPath()
    outline.addRoundedRect(0, 0, ICON_SIZE, ICON_SIZE, 12, 12)
    painter.setClipPath(outline)
    painter.drawPixmap(logo.rect(), source)
    painter.end()
    return logo


class _Choice(QtWidgets.QFrame):
    """One way to go on: what it is, what it does, and the button for it."""

    def __init__(self, title: str, explanation: str, action: str) -> None:
        super().__init__()
        # The frame of the style is all but invisible in some dark themes
        self.setObjectName("choice")
        self.setStyleSheet(
            "#choice { background: palette(base); border-radius: 8px;"
            " border: 1px solid palette(mid); }"
        )
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(8)
        layout.addWidget(heading(title, 1.15))
        self.explanation = hint(explanation)
        layout.addWidget(self.explanation)
        self.button = QtWidgets.QPushButton(action)
        row = QtWidgets.QHBoxLayout()
        row.addStretch()
        row.addWidget(self.button)
        layout.addLayout(row)


class WelcomeScreen(QtWidgets.QScrollArea):
    """Scrolls rather than clips, with a large font or in a small window."""

    new_requested = QtCore.pyqtSignal()
    resume_requested = QtCore.pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.setWidgetResizable(True)
        self.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)

        icon = QtWidgets.QLabel()
        icon.setPixmap(_logo())
        titles = QtWidgets.QVBoxLayout()
        titles.setSpacing(4)
        titles.addStretch()
        titles.addWidget(heading("Bouzyges", 1.8))
        titles.addWidget(
            hint("Find the SNOMED CT ancestors of your terms with an LLM.")
        )
        titles.addStretch()
        masthead = QtWidgets.QHBoxLayout()
        masthead.setSpacing(16)
        masthead.addWidget(icon)
        masthead.addLayout(titles, 1)

        new = _Choice(
            "New run",
            "Choose the SNOMED CT source, model, input and output step by "
            "step, then run.",
            "Set up a new run",
        )
        self.new_button = new.button
        self.new_button.clicked.connect(lambda: self.new_requested.emit())
        resume = _Choice(
            "Resume a run",
            "Continue a run that failed or was stopped, with the settings it "
            "had. Pick its directory: the one that holds history.jsonl.",
            "Choose directory...",
        )
        self.resume_button = resume.button
        self.resume_button.clicked.connect(lambda: self.resume_requested.emit())

        column = QtWidgets.QWidget()
        column.setMaximumWidth(COLUMN_WIDTH)
        layout = QtWidgets.QVBoxLayout(column)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)
        layout.addLayout(masthead)
        layout.addSpacing(10)
        layout.addWidget(new)
        layout.addWidget(resume)

        # Centred by stretches: an alignment would cut wrapped text short
        row = QtWidgets.QHBoxLayout()
        row.addStretch(1)
        row.addWidget(column, 100)
        row.addStretch(1)
        page = QtWidgets.QWidget()
        outer = QtWidgets.QVBoxLayout(page)
        outer.addStretch(1)
        outer.addLayout(row)
        outer.addStretch(2)
        self.setWidget(page)
