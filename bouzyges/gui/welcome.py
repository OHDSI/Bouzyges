"""The home screen: set up a run, from a file or by hand, or open one."""

from PyQt6 import QtCore, QtGui, QtWidgets

from .animation import AsciiAnimation
from .widgets import heading, hint, set_icon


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
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(6)
        name = heading(title, 1.15)
        # Wraps in a small window, for the cards to stay side by side
        name.setWordWrap(True)
        layout.addWidget(name)
        layout.addWidget(hint(explanation))
        layout.addStretch()
        self.button = QtWidgets.QPushButton(action)
        row = QtWidgets.QHBoxLayout()
        row.addStretch()
        row.addWidget(self.button)
        layout.addLayout(row)


class WelcomeScreen(QtWidgets.QScrollArea):
    """Scrolls rather than clips, with a large font or in a small window."""

    new_requested = QtCore.pyqtSignal()
    open_requested = QtCore.pyqtSignal()
    load_requested = QtCore.pyqtSignal()
    releases_requested = QtCore.pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.setWidgetResizable(True)
        self.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)

        self.animation = AsciiAnimation()

        new = _Choice(
            "New run",
            "Choose the source, models, input and output, then run.",
            "Set up a new run",
        )
        self.new_button = new.button
        set_icon(self.new_button, QtGui.QIcon.ThemeIcon.DocumentNew)
        self.new_button.clicked.connect(lambda: self.new_requested.emit())
        load = _Choice(
            "Load configuration",
            "Set up a run from an existing configuration file.",
            "Choose file",
        )
        self.load_button = load.button
        set_icon(self.load_button, QtGui.QIcon.ThemeIcon.DocumentOpen)
        self.load_button.clicked.connect(lambda: self.load_requested.emit())
        earlier = _Choice(
            "Open a run",
            "Review or resume an earlier run: pick its history.jsonl.",
            "Choose file",
        )
        self.open_button = earlier.button
        set_icon(self.open_button, QtGui.QIcon.ThemeIcon.FolderOpen)
        self.open_button.clicked.connect(lambda: self.open_requested.emit())

        releases = _Choice(
            "SNOMED CT releases",
            "Download or delete the releases that runs read.",
            "Manage releases",
        )
        self.releases_button = releases.button
        set_icon(self.releases_button, QtGui.QIcon.ThemeIcon.DocumentSave)
        self.releases_button.clicked.connect(
            lambda: self.releases_requested.emit()
        )

        # Side by side, to leave the height to the ox
        choices = QtWidgets.QHBoxLayout()
        choices.setSpacing(8)
        for choice in (new, load, earlier, releases):
            choices.addWidget(choice, 1)

        column = QtWidgets.QWidget()
        # Wider than the ox, for the four choices to fit side by side
        column.setMaximumWidth(self.animation.natural_size().width() * 2)
        layout = QtWidgets.QVBoxLayout(column)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        # What the ox does not take centres the rest
        layout.addStretch(1)
        ox = QtWidgets.QHBoxLayout()
        ox.addStretch(1)
        ox.addWidget(self.animation, 1000)
        ox.addStretch(1)
        layout.addLayout(ox, 1000)
        layout.addSpacing(6)
        layout.addLayout(choices)
        layout.addStretch(1)

        # Centred by stretches: an alignment would cut wrapped text short
        row = QtWidgets.QHBoxLayout()
        row.addStretch(1)
        row.addWidget(column, 100)
        row.addStretch(1)
        page = QtWidgets.QWidget()
        page.setLayout(row)
        self.setWidget(page)

    def minimumSizeHint(self) -> QtCore.QSize:
        """The window gets no narrower than the cards, in whatever font."""
        size = super().minimumSizeHint()
        size.setWidth(
            max(size.width(), self.widget().minimumSizeHint().width())
        )
        return size
